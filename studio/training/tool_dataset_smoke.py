#!/usr/bin/env python3
"""Smoke-test loading and masking the canonical ecom-lora-v2.1 tool dataset.

This loads the tokenizer and data only. It does not load model weights or start
training.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from studio.prompting import build_conversation_prompt
from studio.training.datasets import ConversationExample, load_jsonl, validate
from studio.training.tokenize import (
    IGNORE_INDEX,
    SequenceTooLong,
    encode_conversation_example,
    encode_dataset_report,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = PROJECT_ROOT / "data" / "datasets" / "ecom-lora-v2.1"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "pretrained" / "gemma-4-e4b-it-4bit"
IGNORE = IGNORE_INDEX


def _ids(tokenizer, example: ConversationExample) -> list[int]:
    rendered = build_conversation_prompt(
        tokenizer,
        [dict(message) for message in example.messages],
        [dict(tool) for tool in example.tools],
        add_generation_prompt=False,
    )
    return list(tokenizer.encode(rendered))


def _label_mask(ids: list[int], encoded: dict) -> list[bool]:
    if len(encoded["input_ids"]) != len(ids) - 1:
        raise AssertionError("encoded inputs do not match the rendered sequence")
    if len(encoded["labels"]) != len(ids) - 1:
        raise AssertionError("labels length does not match inputs")
    supervised = [False] * len(ids)
    for index in range(1, len(ids)):
        supervised[index] = encoded["labels"][index - 1] != IGNORE
    return supervised


def _check_blocks(
    tokenizer,
    example: ConversationExample,
    encoded: dict,
    *,
    expect_tool_calls: bool = True,
) -> dict:
    ids = _ids(tokenizer, example)
    supervised = _label_mask(ids, encoded)
    call_start = tokenizer.convert_tokens_to_ids("<|tool_call>")
    call_end = tokenizer.convert_tokens_to_ids("<tool_call|>")
    response_start = tokenizer.convert_tokens_to_ids("<|tool_response>")
    response_end = tokenizer.convert_tokens_to_ids("<tool_response|>")

    call_blocks = 0
    response_blocks = 0
    index = 0
    while index < len(ids):
        if ids[index] == call_start:
            end = index + 1
            while end < len(ids) and ids[end] != call_end:
                end += 1
            if end >= len(ids):
                raise AssertionError("unterminated tool-call block")
            if not all(supervised[index : end + 1]):
                raise AssertionError("tool-call token was not supervised")
            call_blocks += 1
            index = end + 1
            continue
        if ids[index] == response_start:
            end = index + 1
            while end < len(ids) and ids[end] != response_end:
                end += 1
            if end >= len(ids):
                raise AssertionError("unterminated tool-response block")
            if any(supervised[index : end + 1]):
                raise AssertionError("tool-response token was supervised")
            response_blocks += 1
            index = end + 1
            continue
        index += 1

    if expect_tool_calls and call_blocks == 0:
        raise AssertionError("expected at least one tool-call block")
    if call_blocks != response_blocks:
        raise AssertionError(
            f"tool-call/tool-response block mismatch: {call_blocks} != {response_blocks}"
        )
    if not any(supervised):
        raise AssertionError("no supervised tokens")
    return {
        "call_blocks": call_blocks,
        "response_blocks": response_blocks,
        "supervised_tokens": sum(supervised),
        "ranges": _ranges(supervised),
    }


def _ranges(supervised: list[bool]) -> int:
    ranges = 0
    inside = False
    for value in supervised:
        if value and not inside:
            ranges += 1
            inside = True
        elif not value:
            inside = False
    return ranges


def _pick(rows: list[ConversationExample], workflow: str, intent: str | None = None):
    for row in rows:
        if row.workflow_id == workflow and (intent is None or row.intent == intent):
            return row
    raise AssertionError(f"no {workflow} example in the canonical train split")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    args = parser.parse_args()

    expected = {
        "train.jsonl": 5000,
        "validation.jsonl": 1000,
        "test.jsonl": 1000,
        "entity_held_out_test.jsonl": 500,
    }
    rows_by_file = {}
    all_rows = []
    for name, count in expected.items():
        rows = load_jsonl(args.data_dir / name)
        rows_by_file[name] = rows
        all_rows.extend(rows)
        if len(rows) != count:
            raise AssertionError(f"{name}: {len(rows)} != {count}")
        if not all(isinstance(row, ConversationExample) for row in rows):
            raise AssertionError(f"{name}: expected tool conversations")
        if any(len(row.tools) != 6 for row in rows):
            raise AssertionError(f"{name}: expected six tool declarations")
    if len(all_rows) != 7500:
        raise AssertionError(f"total rows {len(all_rows)} != 7500")

    problems = validate(all_rows)
    if problems:
        raise AssertionError(f"validator found {len(problems)} problems: {problems[:5]}")

    tokenizer = AutoTokenizer.from_pretrained(str(args.model))
    encoded, skipped = encode_dataset_report(
        tokenizer, all_rows, max_seq_len=args.max_seq_len
    )
    if skipped:
        raise AssertionError(f"unexpected skips at {args.max_seq_len}: {skipped[:3]}")
    if len(encoded) != 7500:
        raise AssertionError(f"encoded {len(encoded)} != 7500")

    # All 7,500 must fit at 8192; exactly the six documented flag rows exceed
    # the 4096-token initial budget.
    over_ids = {
        example.source_id
        for example, encoded_row in zip(all_rows, encoded)
        if encoded_row["full_length"] > 4096
    }
    recorded = {
        item["id"]
        for item in json.loads(
            (args.data_dir / "over_budget_examples.json").read_text(encoding="utf-8")
        )
    }
    if over_ids != recorded:
        raise AssertionError(
            f"over-budget IDs differ: computed {len(over_ids)}, recorded {len(recorded)}"
        )
    flagged_examples = {
        row.source_id: row for row in all_rows if row.source_id in over_ids
    }
    for row in flagged_examples.values():
        try:
            encode_conversation_example(tokenizer, row, max_seq_len=4096)
        except SequenceTooLong:
            pass
        else:
            raise AssertionError(f"flagged example passed 4096: {row.source_id}")

    # Mask spot-checks across tool-call, parallel-call, multi-turn, and
    # content-only shapes.
    train = rows_by_file["train.jsonl"]
    checks = {}
    for label, workflow, intent, expect_calls in [
        ("single_tool_call", "order_lookup_by_ref", None, True),
        ("parallel_calls", "two_record_comparison", "compare_orders", True),
        ("consecutive_assistant_tools", "history_then_order_detail", None, True),
        ("content_only_assistant", "clarify_or_no_tool", "missing_order_ref", False),
        ("three_turn_clarification", "followup_clarification_resolution", "order_status_three_turn", True),
    ]:
        example = _pick(train, workflow, intent)
        encoded_example = encode_conversation_example(tokenizer, example, max_seq_len=None)
        checks[label] = _check_blocks(
            tokenizer,
            example,
            encoded_example,
            expect_tool_calls=expect_calls,
        )
        if label == "consecutive_assistant_tools" and checks[label]["ranges"] < 2:
            raise AssertionError("expected multiple supervised ranges for sequential tool calls")
        if label == "three_turn_clarification" and checks[label]["ranges"] < 2:
            raise AssertionError("expected multiple supervised ranges for three-turn clarification")

    print(f"rows              {len(all_rows):,}")
    print(f"splits            {', '.join(f'{name}={len(rows):,}' for name, rows in rows_by_file.items())}")
    print(f"tool declarations {len(all_rows[0].tools)}")
    print(f"encoded           {len(encoded):,} / skipped {len(skipped)} at {args.max_seq_len}")
    print(f"over 4096         {len(over_ids)} (matches over_budget_examples.json)")
    print(f"mask checks       {checks}")
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
