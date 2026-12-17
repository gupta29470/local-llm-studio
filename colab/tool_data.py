"""Tokenization and tool-response masking for a PyTorch Gemma 4 trainer.

This mirrors the mask semantics of studio/training/tokenize.py, but returns
labels aligned with input_ids for Hugging Face's causal-LM loss (the HF model
shifts labels internally; MLX does not).
"""
from __future__ import annotations

import json
from pathlib import Path

IGNORE_INDEX = -100


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _single_token_id(tokenizer, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(
            f"{text!r} must tokenize to one token, got {ids}"
        )
    return ids[0]


class ToolConversationMasker:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.role_ids = {
            _single_token_id(tokenizer, role): role
            for role in ("system", "user", "model")
        }
        self.newline = _single_token_id(tokenizer, "\n")
        self.turn_start = tokenizer.convert_tokens_to_ids("<|turn>")
        self.turn_end = tokenizer.convert_tokens_to_ids("<turn|>")
        self.tool_response_start = tokenizer.convert_tokens_to_ids(
            "<|tool_response>"
        )
        self.tool_response_end = tokenizer.convert_tokens_to_ids(
            "<tool_response|>"
        )

    def supervised_mask(self, ids: list[int]) -> list[bool]:
        supervised = [False] * len(ids)
        pending_role = False
        model_turn_pending = False
        in_model_turn = False
        in_tool_response = False
        for index, token in enumerate(ids):
            if token == self.turn_start:
                pending_role = True
                model_turn_pending = False
                in_model_turn = False
                in_tool_response = False
                continue
            if pending_role:
                role = self.role_ids.get(token)
                if role is None:
                    raise ValueError(
                        "could not identify the role after a <|turn> token"
                    )
                model_turn_pending = role == "model"
                pending_role = False
                continue
            if token == self.newline and model_turn_pending:
                in_model_turn = True
                model_turn_pending = False
                continue
            if token == self.turn_end:
                if in_model_turn:
                    supervised[index] = True
                in_model_turn = False
                in_tool_response = False
                continue
            if token == self.tool_response_start:
                if in_model_turn:
                    in_tool_response = True
                continue
            if token == self.tool_response_end:
                in_tool_response = False
                continue
            if in_model_turn and not in_tool_response:
                supervised[index] = True
        return supervised


def render_conversation(tokenizer, messages: list[dict], tools: list[dict]) -> str:
    return tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )


def encode_conversation_hf(
    row: dict,
    tokenizer,
    masker: ToolConversationMasker | None = None,
    *,
    max_seq_len: int = 8192,
) -> dict:
    masker = masker or ToolConversationMasker(tokenizer)
    messages = row.get("messages") or []
    tools = row.get("tools") or []
    for message in messages:
        calls = message.get("tool_calls") or []
        responses = message.get("tool_responses") or []
        if calls and len(calls) != len(responses):
            raise ValueError("tool_calls and tool_responses lengths differ")
        if responses and not calls:
            raise ValueError("tool responses without tool calls")
    rendered = render_conversation(tokenizer, messages, tools)
    ids = list(tokenizer.encode(rendered))
    supervised = masker.supervised_mask(ids)
    if not any(supervised):
        raise ValueError("conversation has no assistant-generated tokens")
    labels = [
        token if supervised[index] else IGNORE_INDEX
        for index, token in enumerate(ids)
    ]
    if len(ids) > max_seq_len:
        raise ValueError(
            f"conversation needs {len(ids)} tokens, above max_seq_len {max_seq_len}"
        )
    return {
        "input_ids": ids,
        "labels": labels,
        "source_id": str(row.get("id", "")),
        "length": len(ids),
        "supervised_tokens": sum(supervised),
    }


def encode_rows(
    rows: list[dict],
    tokenizer,
    *,
    max_seq_len: int = 8192,
    progress_every: int = 500,
) -> tuple[list[dict], list[dict]]:
    masker = ToolConversationMasker(tokenizer)
    records = []
    skipped = []
    for index, row in enumerate(rows, start=1):
        try:
            record = encode_conversation_hf(
                row, tokenizer, masker, max_seq_len=max_seq_len
            )
        except Exception as exc:
            skipped.append(
                {
                    "id": str(row.get("id", "")),
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        records.append(record)
        if progress_every and index % progress_every == 0:
            print(
                f"encoded {index:,}/{len(rows):,} "
                f"(kept {len(records):,}, skipped {len(skipped):,})",
                flush=True,
            )
    return records, skipped
