"""Shared ecommerce tool definitions, execution, and Gemma tool-call parsing."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from studio.store.tools import (
    get_customer,
    get_order,
    get_product,
    list_orders,
    list_refunds,
    search_products,
)

_PROMPT_DIR = Path(__file__).resolve().parent / "prompts"

SYSTEM_PROMPT = (
    _PROMPT_DIR / "ecom_v21_system.txt"
).read_text(encoding="utf-8").strip()

TOOLS = json.loads(
    (_PROMPT_DIR / "ecom_v21_tools.json").read_text(encoding="utf-8")
)

TOOL_FUNCTIONS = {
    "search_products": search_products,
    "get_product": get_product,
    "get_order": get_order,
    "list_orders": list_orders,
    "get_customer": get_customer,
    "list_refunds": list_refunds,
}

ALLOWED_ARGS = {
    "search_products": {
        "query", "category", "os", "max_price", "in_stock", "limit",
        "sort_by", "sort_order", "min_rating", "min_stock",
    },
    "get_product": {"sku"},
    "get_order": {"order_ref"},
    "list_orders": {"customer_id", "status", "limit"},
    "get_customer": {"customer_id"},
    "list_refunds": {"customer_id", "since", "min_amount", "limit"},
}

REQUIRED_ARGS = {
    "search_products": set(),
    "get_product": {"sku"},
    "get_order": {"order_ref"},
    "list_orders": {"customer_id"},
    "get_customer": {"customer_id"},
    "list_refunds": set(),
}

TOOL_NAMES = tuple(TOOL_FUNCTIONS)


def prune_nulls(value: Any) -> Any:
    """Drop null-valued fields from a tool result, matching the dataset."""
    if isinstance(value, dict):
        return {
            key: prune_nulls(item)
            for key, item in value.items()
            if item is not None
        }
    if isinstance(value, list):
        return [prune_nulls(item) for item in value]
    return value


def execute_tool(name: str, arguments: dict) -> tuple[str, Any]:
    """Execute one model tool call against the read-only store database."""
    if name not in TOOL_FUNCTIONS:
        raise ValueError(f"unknown tool {name!r}")
    if not isinstance(arguments, dict):
        raise ValueError("tool arguments must be an object")
    unexpected = sorted(set(arguments) - ALLOWED_ARGS[name])
    if unexpected:
        raise ValueError(f"unexpected arguments for {name}: {unexpected}")
    missing = sorted(REQUIRED_ARGS[name] - set(arguments))
    if missing:
        raise ValueError(f"missing arguments for {name}: {missing}")
    result = TOOL_FUNCTIONS[name](**arguments)
    return name, {} if result is None else prune_nulls(result)


def normalize_parsed_calls(parsed: Any) -> list[dict]:
    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        raise ValueError("tool parser returned an unexpected value")
    calls = []
    for item in parsed:
        if not isinstance(item, dict):
            raise ValueError("tool parser returned a non-object call")
        name = item.get("name")
        arguments = item.get("arguments")
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise ValueError("tool parser returned an invalid call")
        calls.append({"name": name, "arguments": arguments})
    return calls


def repair_tool_call_syntax(text: str) -> str:
    """Repair close Gemma call-envelope variants before parsing.

    The adapter sometimes emits payloads such as ``call{list_orders{...}}``
    or ``call_get_order{...}`` instead of the native ``call:name{...}``.
    Only the envelope is repaired here; function names, arguments, and
    Gemma string delimiters are left untouched.
    """

    def repair_block(match: re.Match[str]) -> str:
        block = match.group(0)
        inner = match.group(1)
        if inner.startswith("call:"):
            return block

        braced = re.match(r"call\{(\w+)\{", inner)
        if braced:
            repaired = "call:" + braced.group(1) + "{" + inner[braced.end():]
            if repaired.endswith("}"):
                repaired = repaired[:-1]
            return "<|tool_call>" + repaired + "<tool_call|>"

        prefixed = re.match(r"call(?:_\?|_|\?)(\w+)\{", inner)
        if prefixed:
            return (
                "<|tool_call>call:"
                + prefixed.group(1)
                + "{"
                + inner[prefixed.end():]
                + "<tool_call|>"
            )
        return block

    return re.sub(
        r"<\|tool_call\>(.*?)<tool_call\|>",
        repair_block,
        text,
        flags=re.DOTALL,
    )


_GEMMA_QUOTED_RE = re.compile(
    r'<\|"\|>.*?<\|"\|>|"(?:[^"\\]|\\.)*"', re.DOTALL
)
_BARE_TOOL_VALUE_RE = re.compile(
    r"(?P<prefix>:\s*)(?P<value>[A-Za-z_][A-Za-z0-9_'.,/+-]*(?:\s+[A-Za-z0-9_'.,/+-]+)*)(?=\s*[,}])"
)


def _quote_bare_tool_values(text: str) -> str:
    """Quote Gemma-style bare values such as ``{category:laptops}``.

    The upstream Gemma parser quotes bare keys and understands ``<|"|>``
    strings, but plain unquoted string values reach json.loads as raw tokens.
    A repaired argument object is only a syntax fix: no value is changed.
    """
    protected: list[str] = []

    def protect(match: re.Match[str]) -> str:
        protected.append(match.group(0))
        return f"\x00{len(protected) - 1}\x00"

    text = _GEMMA_QUOTED_RE.sub(protect, text)

    def quote(match: re.Match[str]) -> str:
        value = match.group("value").strip()
        if value in ("true", "false", "null"):
            return match.group(0)
        return match.group("prefix") + json.dumps(value)

    blocks = re.sub(
        r"(<\|tool_call\>)(.*?)(<tool_call\|>)",
        lambda block: block.group(1)
        + _BARE_TOOL_VALUE_RE.sub(quote, block.group(2))
        + block.group(3),
        text,
        flags=re.DOTALL,
    )
    for index, value in enumerate(protected):
        blocks = blocks.replace(f"\x00{index}\x00", value)
    return blocks


def parse_tool_calls(text: str, *, repair_syntax: bool = True) -> list[dict]:
    """Parse Gemma tool calls, with a fallback for repaired call envelopes."""
    from mlx_lm.tool_parsers.gemma4 import parse_tool_call

    starts = text.count("<|tool_call>")
    parse_error: Exception | None = None
    try:
        calls = normalize_parsed_calls(parse_tool_call(text))
    except Exception as exc:
        parse_error = exc
        calls = None

    if calls is not None and len(calls) == starts:
        return calls

    if repair_syntax:
        repaired = repair_tool_call_syntax(text)
        if repaired != text:
            try:
                repaired_calls = normalize_parsed_calls(
                    parse_tool_call(repaired)
                )
            except Exception:
                repaired_calls = None
            if repaired_calls is not None:
                if calls is None or len(repaired_calls) > len(calls):
                    return repaired_calls

    # Gemma sometimes leaves bare string values unquoted:
    # call:search_products{category:laptops,in_stock:true,max_price:1300}
    # The upstream parser quotes bare keys but not bare values, so this is a
    # syntax repair only. Try it after the existing envelope repair.
    quoted = _quote_bare_tool_values(repair_syntax and repaired or text)
    if quoted != text:
        try:
            quoted_calls = normalize_parsed_calls(parse_tool_call(quoted))
        except Exception:
            quoted_calls = None
        if quoted_calls is not None and (
            calls is None or len(quoted_calls) > len(calls)
        ):
            return quoted_calls

    if calls is None:
        detail = f": {parse_error}" if parse_error else ""
        raise ValueError("No function provided." + detail) from parse_error
    return calls


def strip_thinking(text: str) -> str:
    """Remove Gemma thought channels from user-visible assistant content."""
    chunks = []
    for part in text.split("<channel|>"):
        if "<|channel>" in part:
            chunks.append(part.split("<|channel>")[0])
        else:
            chunks.append(part)
    return "".join(chunks).strip()


def _token_id(tokenizer, token: str) -> int:
    value = tokenizer.convert_tokens_to_ids(token)
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"tokenizer has no {token} token")
    return value


def tool_controls(tokenizer) -> dict:
    return {
        "turn_start": _token_id(tokenizer, "<|turn>"),
        "turn_end": _token_id(tokenizer, "<turn|>"),
        "tool_call_start": _token_id(tokenizer, "<|tool_call>"),
        "tool_call_end": _token_id(tokenizer, "<tool_call|>"),
        "tool_response_start": _token_id(tokenizer, "<|tool_response>"),
        "tool_response_end": _token_id(tokenizer, "<tool_response|>"),
        "channel_start": _token_id(tokenizer, "<|channel>"),
        "eos": tokenizer.eos_token_id,
    }
