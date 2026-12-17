#!/usr/bin/env python3
"""Evaluate native Gemma tool calling on the ecom-lora-v2.1 dataset.

The harness renders the same system prompt, tool declarations, and history used
by training, executes model-generated `<|tool_call>` blocks against the store
database, feeds back `<|tool_response>` context, and scores tool selection,
arguments, responses, and the final answer.

It never trains and never modifies the dataset or store database.

By default the harness repairs close punctuation variants of the native Gemma
tool-call envelope (for example `call{name{...}}`) before parsing. Use
`--strict-tool-syntax` to reject all non-native syntax for diagnostic runs.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterator

from studio.prompting import ENABLE_THINKING, build_conversation_prompt
from studio.tooling import execute_tool, parse_tool_calls

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "pretrained" / "gemma-4-e4b-it-4bit"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "datasets" / "ecom-lora-v2.1"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports"

SPLIT_FILES = {
    "train": "train.jsonl",
    "validation": "validation.jsonl",
    "test": "test.jsonl",
    "heldout": "entity_held_out_test.jsonl",
    "entity_held_out_test": "entity_held_out_test.jsonl",
}


@dataclass
class TargetTurn:
    row: dict
    turn_index: int
    context: list
    target: list
    expected_calls: list
    expected_responses: list
    expected_content: str

    @property
    def source_id(self) -> str:
        return str(self.row.get("id", ""))

    @property
    def workflow_id(self) -> str:
        return str(self.row.get("workflow_id", ""))

    @property
    def intent(self) -> str:
        metadata = self.row.get("metadata")
        if isinstance(metadata, dict):
            return str(metadata.get("intent", ""))
        return ""

    @property
    def user_message(self) -> str:
        for message in reversed(self.context):
            if message.get("role") == "user":
                return str(message.get("content", ""))
        return ""


def _split_filename(split: str) -> str:
    name = split.strip().lower().replace("-", "_")
    if name not in SPLIT_FILES:
        raise ValueError(
            f"unknown split {split!r}; choose from {sorted(SPLIT_FILES)}"
        )
    return SPLIT_FILES[name]


def load_rows(
    data_dir: str | Path,
    split: str,
    *,
    ids: list[str] | None = None,
    limit_rows: int = 0,
) -> list[dict]:
    path = Path(data_dir) / _split_filename(split)
    if not path.exists():
        raise FileNotFoundError(f"no dataset at {path}")
    wanted = {str(item) for item in ids} if ids else None
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if wanted is not None and str(row.get("id", "")) not in wanted:
                continue
            rows.append(row)
            if limit_rows and len(rows) >= limit_rows:
                break
    if wanted is not None:
        found = {str(row.get("id", "")) for row in rows}
        missing = sorted(wanted - found)
        if missing:
            raise ValueError(f"ids not found in {path}: {missing}")
    return rows


def _calls_from_messages(messages: list[dict]) -> list[dict]:
    calls = []
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            calls.append(
                {
                    "name": function.get("name", ""),
                    "arguments": function.get("arguments") or {},
                }
            )
    return calls


def _responses_from_messages(messages: list[dict]) -> list[dict]:
    responses = []
    for message in messages:
        for response in message.get("tool_responses") or []:
            responses.append(
                {
                    "name": response.get("name", ""),
                    "response": response.get("response"),
                }
            )
    return responses


def _content_from_messages(messages: list[dict]) -> str:
    return "\n".join(
        str(message.get("content", ""))
        for message in messages
        if message.get("role") == "assistant" and message.get("content")
    )


def iter_turns(row: dict) -> Iterator[TargetTurn]:
    messages = row.get("messages") or []
    index = 0
    turn_index = 0
    while index < len(messages):
        if messages[index].get("role") != "assistant":
            index += 1
            continue
        end = index
        while end < len(messages) and messages[end].get("role") == "assistant":
            end += 1
        target = messages[index:end]
        yield TargetTurn(
            row=row,
            turn_index=turn_index,
            context=copy.deepcopy(messages[:index]),
            target=copy.deepcopy(target),
            expected_calls=_calls_from_messages(target),
            expected_responses=_responses_from_messages(target),
            expected_content=_content_from_messages(target),
        )
        turn_index += 1
        index = end


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _token_id(tokenizer, token: str) -> int:
    value = tokenizer.convert_tokens_to_ids(token)
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"tokenizer has no {token} token")
    return value


def _controls(tokenizer) -> dict:
    return {
        "turn_start": _token_id(tokenizer, "<|turn>"),
        "turn_end": _token_id(tokenizer, "<turn|>"),
        "tool_call_start": _token_id(tokenizer, "<|tool_call>"),
        "tool_call_end": _token_id(tokenizer, "<tool_call|>"),
        "tool_response_start": _token_id(tokenizer, "<|tool_response>"),
        "tool_response_end": _token_id(tokenizer, "<tool_response|>"),
        "eos": tokenizer.eos_token_id,
    }


def _forward(model, ids: list[int], cache):
    import mlx.core as mx

    inputs = mx.array([ids])
    logits = model(inputs, cache=cache) if cache is not None else model(inputs)
    mx.eval(logits)
    return logits


def generate_until(
    model,
    tokenizer,
    prompt_ids: list[int],
    max_new_tokens: int,
    controls: dict,
) -> dict:
    # Greedy generation that stops at a turn end or at the end of a tool-call
    # group. After `<tool_call|>` it looks one token ahead: another
    # `<|tool_call>` starts a parallel call, anything else ends the group.
    import mlx.core as mx

    cache = model.make_cache() if hasattr(model, "make_cache") else None
    sequence = list(prompt_ids)
    logits = _forward(model, sequence, cache)
    generated: list[int] = []
    awaiting_after_call = False
    stop_reasons = {
        controls["turn_start"]: "turn_start",
        controls["turn_end"]: "turn_end",
        controls["tool_response_start"]: "tool_response_start",
        controls["eos"]: "eos",
    }

    for _ in range(max_new_tokens):
        token = int(mx.argmax(logits[0, -1]))

        if token in stop_reasons:
            if awaiting_after_call:
                return {"tokens": generated, "reason": "tool_calls_ready"}
            return {"tokens": generated, "reason": stop_reasons[token]}

        if awaiting_after_call:
            if token == controls["tool_call_start"]:
                generated.append(token)
                sequence.append(token)
                awaiting_after_call = False
                logits = _forward(
                    model, [token] if cache is not None else sequence, cache
                )
                continue
            return {"tokens": generated, "reason": "tool_calls_ready"}

        generated.append(token)
        sequence.append(token)
        if token == controls["tool_call_end"]:
            awaiting_after_call = True
        logits = _forward(
            model, [token] if cache is not None else sequence, cache
        )

    return {"tokens": generated, "reason": "max_tokens"}


def _preflight(turns: list[TargetTurn]) -> dict:
    matches = 0
    mismatches = []
    for turn in turns:
        expected = [
            (response["name"], response["response"])
            for response in turn.expected_responses
        ]
        try:
            executed = [
                execute_tool(call["name"], call["arguments"])
                for call in turn.expected_calls
            ]
        except Exception as exc:
            mismatches.append(
                {
                    "id": turn.source_id,
                    "turn": turn.turn_index,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        if executed == expected:
            matches += 1
        else:
            mismatches.append(
                {
                    "id": turn.source_id,
                    "turn": turn.turn_index,
                    "error": "executed expected calls do not match dataset responses",
                }
            )
    return {
        "turns": len(turns),
        "expected_execution_matches": matches,
        "mismatches": mismatches,
    }


def _expected_groups(turn: TargetTurn) -> list[list[dict]]:
    groups = []
    for message in turn.target:
        calls = message.get("tool_calls") or []
        if not calls:
            continue
        groups.append([
            {
                "name": (call.get("function") or {}).get("name", ""),
                "arguments": (call.get("function") or {}).get("arguments") or {},
            }
            for call in calls
        ])
    return groups


def _score(
    turn: TargetTurn,
    generated_calls: list[dict],
    generated_responses: list[dict],
    generated_content: str,
    generated_groups: list[dict],
) -> dict:
    expected_calls = [
        (call["name"], call["arguments"]) for call in turn.expected_calls
    ]
    generated_calls_flat = [
        (call["name"], call["arguments"]) for call in generated_calls
    ]
    expected_responses = [
        (response["name"], response["response"])
        for response in turn.expected_responses
    ]
    generated_responses_flat = [
        (response["name"], response["response"])
        for response in generated_responses
    ]
    expected_groups = _expected_groups(turn)
    generated_groups_flat = [group["calls"] for group in generated_groups]
    normalized_expected = _normalize(turn.expected_content)
    normalized_generated = _normalize(generated_content)
    return {
        "has_expected_tools": bool(expected_calls),
        "tool_count_exact": len(generated_calls_flat) == len(expected_calls),
        "tool_calls_exact": generated_calls_flat == expected_calls,
        "tool_names_exact": [name for name, _ in generated_calls_flat]
        == [name for name, _ in expected_calls],
        "tool_responses_exact": generated_responses_flat
        == expected_responses,
        "tool_group_count_exact": len(generated_groups_flat)
        == len(expected_groups),
        "tool_groups_exact": generated_groups_flat == expected_groups,
        "content_exact": generated_content.strip()
        == turn.expected_content.strip(),
        "content_normalized": normalized_generated == normalized_expected,
        "content_ratio": round(
            SequenceMatcher(
                None, normalized_generated, normalized_expected
            ).ratio(),
            4,
        ),
    }


def evaluate_turn(
    model,
    tokenizer,
    turn: TargetTurn,
    controls: dict,
    *,
    max_new_tokens: int,
    max_tool_groups: int,
    repair_tool_syntax: bool = True,
) -> dict:
    started = time.perf_counter()
    errors: list[str] = []
    generated_calls: list[dict] = []
    generated_responses: list[dict] = []
    generated_content = ""
    tool_groups: list[dict] = []
    stop_reason = ""
    generated_tokens = 0
    prompt_tokens = 0
    assistant_messages = copy.deepcopy(turn.context)
    first_generation = True
    tools = turn.row.get("tools") or []

    for _ in range(max_tool_groups + 1):
        prompt = build_conversation_prompt(
            tokenizer,
            assistant_messages,
            tools,
            add_generation_prompt=first_generation,
        )
        prompt_ids = list(tokenizer.encode(prompt))
        if not prompt_tokens:
            prompt_tokens = len(prompt_ids)
        generation = generate_until(
            model,
            tokenizer,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            controls=controls,
        )
        tokens = generation["tokens"]
        generated_tokens += len(tokens)
        stop_reason = generation["reason"]

        if controls["tool_call_start"] not in tokens:
            if stop_reason == "tool_calls_ready":
                errors.append("tool_calls_ready_without_tool_tokens")
                break
            generated_content = tokenizer.decode(
                tokens, skip_special_tokens=False
            ).strip()
            if stop_reason == "max_tokens":
                errors.append("max_tokens_without_stop")
            elif stop_reason not in ("turn_end", "eos"):
                errors.append(f"unexpected_stop: {stop_reason}")
            break

        if len(tool_groups) >= max_tool_groups:
            errors.append("max_tool_groups_exceeded")
            break
        if stop_reason not in ("tool_calls_ready", "max_tokens"):
            errors.append(f"unexpected_tool_stop: {stop_reason}")
            break
        if stop_reason == "max_tokens":
            errors.append("tool_call_generation_hit_max_tokens")
            break

        try:
            first_start = tokens.index(controls["tool_call_start"])
            before = tokenizer.decode(
                tokens[:first_start], skip_special_tokens=False
            ).strip()
            if before:
                errors.append("content_before_tool_call")
            calls_text = tokenizer.decode(tokens, skip_special_tokens=False)
            calls = parse_tool_calls(
                calls_text,
                repair_syntax=repair_tool_syntax,
            )
        except Exception as exc:
            errors.append(f"tool_call_parse_error: {exc}")
            break

        starts = tokens.count(controls["tool_call_start"])
        ends = tokens.count(controls["tool_call_end"])
        if starts != ends or starts != len(calls):
            errors.append(
                "tool_call_block_count_mismatch: "
                f"starts={starts} ends={ends} parsed={len(calls)}"
            )
            break

        responses = []
        execution_failed = False
        for call in calls:
            try:
                name, response = execute_tool(call["name"], call["arguments"])
            except Exception as exc:
                errors.append(
                    f"tool_execution_error: {call['name']}: "
                    f"{type(exc).__name__}: {exc}"
                )
                execution_failed = True
                break
            responses.append({"name": name, "response": response})
        if execution_failed:
            break

        generated_calls.extend(calls)
        generated_responses.extend(responses)
        assistant_messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": call["name"],
                            "arguments": call["arguments"],
                        }
                    }
                    for call in calls
                ],
                "tool_responses": [
                    {"name": response["name"], "response": response["response"]}
                    for response in responses
                ],
            }
        )
        tool_groups.append(
            {
                "calls": calls,
                "responses": responses,
                "reason": stop_reason,
            }
        )
        first_generation = False
    else:
        errors.append("max_tool_groups_exceeded")

    return {
        "id": turn.source_id,
        "workflow_id": turn.workflow_id,
        "intent": turn.intent,
        "turn_index": turn.turn_index,
        "user_message": turn.user_message,
        "expected_calls": turn.expected_calls,
        "expected_responses": turn.expected_responses,
        "expected_content": turn.expected_content,
        "generated_calls": generated_calls,
        "generated_responses": generated_responses,
        "generated_content": generated_content,
        "tool_groups": tool_groups,
        "stop_reason": stop_reason,
        "errors": errors,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "expected_groups": _expected_groups(turn),
        "scores": _score(
            turn,
            generated_calls,
            generated_responses,
            generated_content,
            tool_groups,
        ),
    }


def _aggregate(results: list[dict]) -> dict:
    if not results:
        return {}
    expected_tool_results = [
        result for result in results if result["expected_calls"]
    ]
    no_tool_results = [
        result for result in results if not result["expected_calls"]
    ]
    count = len(results)
    return {
        "turns": count,
        "turns_with_expected_tools": len(expected_tool_results),
        "turns_without_expected_tools": len(no_tool_results),
        "tool_calls_exact": sum(
            1
            for result in expected_tool_results
            if result["scores"]["tool_calls_exact"]
        ),
        "tool_names_exact": sum(
            1
            for result in expected_tool_results
            if result["scores"]["tool_names_exact"]
        ),
        "tool_count_exact": sum(
            1
            for result in expected_tool_results
            if result["scores"]["tool_count_exact"]
        ),
        "tool_responses_exact": sum(
            1
            for result in expected_tool_results
            if result["scores"]["tool_responses_exact"]
        ),
        "tool_groups_exact": sum(
            1
            for result in expected_tool_results
            if result["scores"]["tool_groups_exact"]
        ),
        "tool_group_count_exact": sum(
            1
            for result in expected_tool_results
            if result["scores"]["tool_group_count_exact"]
        ),
        "no_tool_calls_correct": sum(
            1
            for result in no_tool_results
            if not result["generated_calls"]
        ),
        "content_exact": sum(
            1 for result in results if result["scores"]["content_exact"]
        ),
        "content_normalized": sum(
            1 for result in results if result["scores"]["content_normalized"]
        ),
        "turns_with_errors": sum(1 for result in results if result["errors"]),
        "mean_content_ratio": round(
            sum(result["scores"]["content_ratio"] for result in results)
            / count,
            4,
        ),
        "avg_prompt_tokens": round(
            sum(result["prompt_tokens"] for result in results) / count, 1
        ),
        "avg_generated_tokens": round(
            sum(result["generated_tokens"] for result in results) / count, 1
        ),
        "elapsed_seconds": round(
            sum(result["elapsed_seconds"] for result in results), 2
        ),
    }


def _selected_turns(
    rows: list[dict],
    *,
    require_tools: bool = False,
    limit_turns: int = 0,
) -> list[TargetTurn]:
    turns: list[TargetTurn] = []
    for row in rows:
        for turn in iter_turns(row):
            if require_tools and not turn.expected_calls:
                continue
            turns.append(turn)
            if limit_turns and len(turns) >= limit_turns:
                return turns
    return turns


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default=None,
        help="base model path (default: registry default when invoked through `studio`)",
    )
    parser.add_argument(
        "--adapter",
        default=None,
        help="optional adapter directory",
    )
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help="dataset directory (default: canonical ecom-lora-v2.1)",
    )
    parser.add_argument(
        "--split",
        default="validation",
        choices=sorted(SPLIT_FILES),
    )
    parser.add_argument(
        "--ids",
        nargs="*",
        default=None,
        help="evaluate only these dataset row ids",
    )
    parser.add_argument(
        "--limit-rows",
        type=int,
        default=0,
        help="maximum rows to load (0 = all)",
    )
    parser.add_argument(
        "--limit-turns",
        type=int,
        default=0,
        help="maximum assistant turns to evaluate (0 = all)",
    )
    parser.add_argument(
        "--require-tools",
        action="store_true",
        help="evaluate only turns whose expected answer calls a tool",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=384,
        help="maximum new tokens per generation segment",
    )
    parser.add_argument(
        "--max-tool-groups",
        type=int,
        default=4,
        help="maximum sequential tool-call groups per assistant turn",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="JSON report path (default: reports/tool-call-eval-<adapter>.json)",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="validate expected tool execution without loading the model",
    )
    parser.add_argument(
        "--strict-tool-syntax",
        action="store_true",
        help="reject close tool-call syntax variants instead of repairing them",
    )


def run(args, model_path: str | Path) -> int:
    import mlx.core as mx

    data_dir = Path(args.data_dir)
    rows = load_rows(
        data_dir,
        args.split,
        ids=getattr(args, "ids", None),
        limit_rows=getattr(args, "limit_rows", 0),
    )
    turns = _selected_turns(
        rows,
        require_tools=getattr(args, "require_tools", False),
        limit_turns=getattr(args, "limit_turns", 0),
    )
    if not turns:
        raise SystemExit("no assistant turns selected")
    preflight = _preflight(turns)
    print(
        f"rows       {len(rows):,}  turns {len(turns):,}  "
        f"preflight {preflight['expected_execution_matches']}/{len(turns)} "
        "expected tool responses match the dataset",
        flush=True,
    )
    if preflight["mismatches"]:
        print(
            f"preflight  {len(preflight['mismatches'])} mismatches: "
            f"{preflight['mismatches'][:3]}",
            flush=True,
        )
    if getattr(args, "preflight_only", False):
        print("preflight  ok (model not loaded)", flush=True)
        return 0

    from studio.models.loader import load_model

    print(f"loading    {model_path}", flush=True)
    if getattr(args, "adapter", None):
        print(f"adapter    {args.adapter}", flush=True)
    started = time.perf_counter()
    model, tokenizer = load_model(
        model_path,
        adapter_path=getattr(args, "adapter", None),
    )
    model.eval()
    controls = _controls(tokenizer)
    print(
        f"loaded     {time.perf_counter() - started:.1f}s",
        flush=True,
    )

    results = []
    for index, turn in enumerate(turns, start=1):
        print(
            f"[{index}/{len(turns)}] {turn.source_id} turn {turn.turn_index} "
            f"({turn.workflow_id})",
            flush=True,
        )
        try:
            result = evaluate_turn(
                model,
                tokenizer,
                turn,
                controls,
                max_new_tokens=getattr(args, "max_new_tokens", 384),
                max_tool_groups=getattr(args, "max_tool_groups", 4),
                repair_tool_syntax=not getattr(
                    args, "strict_tool_syntax", False
                ),
            )
        except Exception as exc:
            result = {
                "id": turn.source_id,
                "workflow_id": turn.workflow_id,
                "intent": turn.intent,
                "turn_index": turn.turn_index,
                "user_message": turn.user_message,
                "expected_calls": turn.expected_calls,
                "expected_responses": turn.expected_responses,
                "expected_content": turn.expected_content,
                "generated_calls": [],
                "generated_responses": [],
                "generated_content": "",
                "tool_groups": [],
                "stop_reason": "exception",
                "errors": [f"{type(exc).__name__}: {exc}"],
                "prompt_tokens": 0,
                "generated_tokens": 0,
                "elapsed_seconds": 0.0,
                "expected_groups": _expected_groups(turn),
                "scores": _score(turn, [], [], "", []),
            }
        results.append(result)
        print(
            f"  calls={len(result['generated_calls'])}/"
            f"{len(turn.expected_calls)} "
            f"content_norm={result['scores']['content_normalized']} "
            f"errors={result['errors']}",
            flush=True,
        )
        mx.clear_cache()

    metrics = _aggregate(results)
    label = Path(args.adapter).name if getattr(args, "adapter", None) else "base"
    report_path = (
        Path(args.report)
        if getattr(args, "report", None)
        else DEFAULT_REPORT_DIR / f"tool-call-eval-{label}.json"
    )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": str(model_path),
        "adapter": str(args.adapter) if getattr(args, "adapter", None) else None,
        "data_dir": str(data_dir),
        "split": args.split,
        "row_count": len(rows),
        "turn_count": len(turns),
        "preflight": preflight,
        "config": {
            "ids": getattr(args, "ids", None),
            "limit_rows": getattr(args, "limit_rows", 0),
            "limit_turns": getattr(args, "limit_turns", 0),
            "require_tools": getattr(args, "require_tools", False),
            "max_new_tokens": getattr(args, "max_new_tokens", 384),
            "max_tool_groups": getattr(args, "max_tool_groups", 4),
            "enable_thinking": ENABLE_THINKING,
            "repair_tool_syntax": not getattr(
                args, "strict_tool_syntax", False
            ),
        },
        "metrics": metrics,
        "turns": results,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("summary", flush=True)
    print(
        f"  tool-call exact {metrics.get('tool_calls_exact', 0)}/"
        f"{metrics.get('turns_with_expected_tools', 0)}  "
        f"names {metrics.get('tool_names_exact', 0)}  "
        f"count {metrics.get('tool_count_exact', 0)}  "
        f"responses {metrics.get('tool_responses_exact', 0)}  "
        f"groups {metrics.get('tool_groups_exact', 0)}",
        flush=True,
    )
    print(
        f"  content exact {metrics.get('content_exact', 0)}/{metrics.get('turns', 0)}  "
        f"normalized {metrics.get('content_normalized', 0)}  "
        f"no-tool correct {metrics.get('no_tool_calls_correct', 0)}/"
        f"{metrics.get('turns_without_expected_tools', 0)}",
        flush=True,
    )
    print(
        f"  turns with errors {metrics.get('turns_with_errors', 0)}  "
        f"elapsed {metrics.get('elapsed_seconds', 0)}s",
        flush=True,
    )
    print(f"report     {report_path}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m studio.evaluation.tool_calls",
        description="Evaluate native Gemma tool calling on ecom-lora-v2.1.",
    )
    add_arguments(parser)
    args = parser.parse_args(argv)
    model_path = Path(args.model) if args.model else DEFAULT_MODEL
    return run(args, model_path)


if __name__ == "__main__":
    raise SystemExit(main())
