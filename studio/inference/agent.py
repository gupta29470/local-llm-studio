"""Model-driven ecommerce tool-calling loop for the serving layer."""
from __future__ import annotations

import re
import time
import threading
from collections.abc import Callable
from typing import Any

import mlx.core as mx
from mlx_lm.models.cache import trim_prompt_cache

from studio.prompting import build_conversation_prompt
from studio.inference.prefix_cache import clone_cache
from studio.tooling import (
    SYSTEM_PROMPT,
    TOOLS,
    execute_tool,
    parse_tool_calls,
    strip_thinking,
    tool_controls,
)

MAX_TOOL_PROMPT_TOKENS = 6000
RAW_HISTORY_TURNS = 2
MAX_PINNED_FACT_CHARS = 2200
MAX_FACT_LINE_CHARS = 700
MAX_FACT_LINES = 24

PINNED_FACTS_HEADER = (
    "Earlier conversation facts captured from tool results (most recent "
    "first). Use them to resolve references such as 'that order' or 'the "
    "refund', and do not ask for IDs that are already shown here. Call the "
    "relevant tool again if the user asks for current stock or status or if a "
    "fact may be stale:\n"
)


class ToolAgentError(RuntimeError):
    """The tool-calling agent could not complete the turn."""


def _split_turns(messages: list[dict]) -> list[list[dict]]:
    turns: list[list[dict]] = []
    current: list[dict] = []
    for message in messages:
        if message.get("role") == "user" and current:
            turns.append(current)
            current = []
        current.append(message)
    if current:
        turns.append(current)
    return turns


def _money(value: Any) -> str:
    if value is None:
        return "unknown"
    try:
        return f"${float(value):.2f}"
    except (TypeError, ValueError):
        return str(value)


def _short_date(value: Any) -> str:
    if not value:
        return ""
    return str(value)[:10]


def _clip_fact(text: str) -> str:
    if len(text) <= MAX_FACT_LINE_CHARS:
        return text
    return text[: MAX_FACT_LINE_CHARS - 1].rstrip() + "…"


def _items_fact(items: list[dict]) -> str:
    parts: list[str] = []
    for item in items[:8]:
        sku = item.get("sku") or ""
        name = item.get("name") or ""
        qty = item.get("qty")
        unit = _money(item.get("unit_price"))
        parts.append(f"{sku} {name} x{qty} @ {unit}".strip())
    if len(items) > 8:
        parts.append(f"+{len(items) - 8} more item(s)")
    return "; ".join(parts)


def _tool_fact_lines(
    name: str,
    arguments: dict,
    response: Any,
) -> list[str]:
    """Turn one tool result into compact, deterministic memory facts."""
    if not response:
        return []
    if isinstance(response, dict) and response.get("error"):
        return []

    if name == "get_order" and isinstance(response, dict):
        order = response.get("order") or {}
        customer = response.get("customer") or {}
        payment = response.get("payment") or {}
        shipment = response.get("shipment") or {}
        ref = order.get("order_ref") or arguments.get("order_ref") or "unknown"
        parts = [f"Order {ref}"]
        if order.get("status"):
            parts.append(str(order["status"]))
        parts.append(f"total {_money(order.get('total'))}")
        if order.get("placed_at"):
            parts.append(f"placed {_short_date(order['placed_at'])}")
        if order.get("delivered_at"):
            parts.append(f"delivered {_short_date(order['delivered_at'])}")
        if customer:
            parts.append(
                f"customer {customer.get('name', '')} (ID {customer.get('id', '?')})"
            )
        if payment:
            payment_bits = []
            if payment.get("status"):
                payment_bits.append(str(payment["status"]))
            if payment.get("method"):
                payment_bits.append(str(payment["method"]))
            if payment_bits:
                parts.append("payment " + " via ".join(payment_bits))
        if shipment:
            ship_parts = []
            if shipment.get("status"):
                ship_parts.append(str(shipment["status"]))
            if shipment.get("carrier"):
                ship_parts.append(str(shipment["carrier"]))
            if shipment.get("tracking"):
                ship_parts.append(str(shipment["tracking"]))
            if ship_parts:
                parts.append("shipment " + ", ".join(ship_parts))
        lines = [_clip_fact("; ".join(parts))]
        items = _items_fact(response.get("items") or [])
        if items:
            lines.append(_clip_fact(f"Items in {ref}: {items}"))
        return lines

    if name == "list_orders" and isinstance(response, dict):
        customer = response.get("customer") or {}
        orders = response.get("orders") or []
        if not orders:
            return []
        who = (
            f"customer {customer.get('id')} ({customer.get('name')})"
            if customer
            else "customer"
        )
        parts = []
        for order in orders[:10]:
            part = (
                f"{order.get('order_ref')} {order.get('status')} "
                f"{_money(order.get('total'))}"
            )
            if order.get("placed_at"):
                part += f" placed {_short_date(order['placed_at'])}"
            parts.append(part)
        if len(orders) > 10:
            parts.append(f"+{len(orders) - 10} more order(s)")
        return [
            _clip_fact(f"{who}: {len(orders)} order(s)"),
            _clip_fact("Orders: " + "; ".join(parts)),
        ]

    if name == "get_product" and isinstance(response, dict):
        line = (
            f"Product {response.get('sku')} {response.get('name')}: "
            f"brand {response.get('brand')}, price {_money(response.get('price'))}, "
            f"stock {response.get('stock')}, rating {response.get('rating')}"
        )
        if response.get("category"):
            line += f", category {response['category']}"
        if response.get("availabilityStatus"):
            line += f", {response['availabilityStatus']}"
        if response.get("discountPercentage"):
            line += f", discount {response['discountPercentage']}%"
        if response.get("warrantyInformation"):
            line += f", warranty {response['warrantyInformation']}"
        lines = [_clip_fact(line)]
        if response.get("description"):
            lines.append(_clip_fact(f"Description: {response['description']}"))
        extra = []
        if response.get("shippingInformation"):
            extra.append(f"shipping {response['shippingInformation']}")
        if response.get("returnPolicy"):
            extra.append(f"return policy {response['returnPolicy']}")
        if response.get("minimumOrderQuantity") is not None:
            extra.append(
                f"minimum order {response['minimumOrderQuantity']}"
            )
        if response.get("weight") is not None:
            extra.append(f"weight {response['weight']}")
        dimensions = response.get("dimensions")
        if isinstance(dimensions, dict) and dimensions:
            extra.append(
                "dimensions "
                + ", ".join(f"{key} {value}" for key, value in dimensions.items())
            )
        if response.get("tags"):
            extra.append("tags " + ", ".join(str(tag) for tag in response["tags"]))
        if extra:
            lines.append(_clip_fact("; ".join(extra)))
        reviews = response.get("reviews") or []
        if reviews:
            lines.append(_clip_fact(
                f"Reviews ({len(reviews)}): "
                + "; ".join(
                    f"{review.get('rating')}/5 {review.get('comment', '')} — "
                    f"{review.get('reviewerName', '')}"
                    for review in reviews
                )
            ))
        return lines

    if name == "search_products":
        meta = response if isinstance(response, dict) else {}
        items = (
            response
            if isinstance(response, list)
            else (response.get("products") or response.get("results") or [])
            if isinstance(response, dict)
            else []
        )
        label_parts = []
        if arguments.get("query"):
            label_parts.append(f'query "{arguments["query"]}"')
        if arguments.get("category"):
            label_parts.append(str(arguments["category"]))
        if arguments.get("os"):
            label_parts.append(f"os {arguments['os']}")
        if arguments.get("max_price") is not None:
            label_parts.append(
                f"max price {_money(arguments['max_price'])}"
            )
        if arguments.get("in_stock"):
            label_parts.append("in stock")
        if arguments.get("min_rating") is not None:
            label_parts.append(f"rating >= {arguments['min_rating']}")
        if arguments.get("min_stock") is not None:
            label_parts.append(f"stock >= {arguments['min_stock']}")
        if arguments.get("sort_by"):
            label_parts.append(
                f"sorted by {arguments['sort_by']} "
                f"{arguments.get('sort_order') or ('asc' if arguments['sort_by'] == 'price' else 'desc')}"
            )
        label = ", ".join(label_parts) or "catalogue"
        if not items:
            total = meta.get("total_matches", 0)
            return [_clip_fact(f"Search results ({label}): 0 of {total} matches; no matching products.")]
        parts = []
        for item in items[:8]:
            parts.append(
                f"{item.get('sku')} {item.get('name')} "
                f"{_money(item.get('price'))} stock {item.get('stock')} "
                f"rating {item.get('rating')}"
                + (
                    f" {item['availability_status']}"
                    if item.get("availability_status")
                    else ""
                )
            )
        line = f"Search results ({label}): " + "; ".join(parts)
        if meta:
            shown = meta.get("returned", len(items))
            total = meta.get("total_matches", len(items))
            line += f" [showing {shown} of {total}; truncated={bool(meta.get('truncated'))}]"
        return [_clip_fact(line)]

    if name == "get_customer" and isinstance(response, dict):
        customer = response.get("customer") or {}
        line = (
            f"Customer {customer.get('id')} {customer.get('name')}: "
            f"{customer.get('city')}, {customer.get('loyalty_tier')} tier, "
            f"customer since {_short_date(customer.get('created_at'))}, "
            f"{response.get('order_count')} orders, "
            f"lifetime spend {_money(response.get('lifetime_spend'))}"
        )
        if customer.get("email"):
            line += f", email {customer['email']}"
        return [_clip_fact(line)]

    if name == "list_refunds":
        rows = response if isinstance(response, list) else []
        if not rows:
            return []
        customer_id = rows[0].get("customer_id")
        lines = [f"Refunds for customer {customer_id} ({len(rows)} record(s)):"]
        for row in rows[:8]:
            line = (
                f"{row.get('order_ref')} {_money(row.get('amount'))} "
                f"{row.get('status')}"
            )
            if row.get("reason"):
                line += f", reason {row['reason']}"
            if row.get("requested_at"):
                line += f", requested {_short_date(row['requested_at'])}"
            lines.append(line)
        return [_clip_fact(line) for line in lines]

    return []


def _extract_pinned_facts(turns: list[list[dict]]) -> str:
    """Capture compact facts from prior tool results, newest first."""
    selected: list[str] = []
    seen: set[str] = set()
    total_chars = 0
    for turn in reversed(turns):
        for message in reversed(turn):
            if message.get("role") != "assistant":
                continue
            calls = message.get("tool_calls") or []
            responses = message.get("tool_responses") or []
            pairs = list(zip(calls, responses))
            for call, tool_response in reversed(pairs):
                function = call.get("function") or {}
                name = (
                    function.get("name")
                    or call.get("name")
                    or tool_response.get("name")
                    or ""
                )
                arguments = (
                    function.get("arguments")
                    or call.get("arguments")
                    or {}
                )
                if not isinstance(arguments, dict):
                    arguments = {}
                response = tool_response.get("response")
                for line in _tool_fact_lines(name, arguments, response):
                    line = _clip_fact(line)
                    if line in seen:
                        continue
                    if len(selected) >= MAX_FACT_LINES:
                        continue
                    if total_chars + len(line) + 1 > MAX_PINNED_FACT_CHARS:
                        continue
                    seen.add(line)
                    selected.append(line)
                    total_chars += len(line) + 1
    return "\n".join(selected)


def _format_answer_details(tool_groups: list[dict]) -> str:
    """Render exact current-turn tool fields as a deterministic detail block.

    This keeps the tool-selection prompt canonical while still making the
    final reply complete. Injecting a long narration checklist into the system
    prompt disturbed the adapter's native tool-call output.
    """
    lines: list[str] = []
    seen: set[str] = set()
    for group in tool_groups:
        calls = group.get("calls") or []
        responses = group.get("responses") or []
        for call, response in zip(calls, responses):
            name = call.get("name") or response.get("name") or ""
            arguments = call.get("arguments") or {}
            if not isinstance(arguments, dict):
                arguments = {}
            data = response.get("response")
            for line in _tool_fact_lines(name, arguments, data):
                if line in seen:
                    continue
                seen.add(line)
                lines.append(line)
    if not lines:
        return ""
    return "**Details from the store**\n" + "\n".join(
        f"- {line}" for line in lines
    )


def _compact_prior_turns(history: list[dict]) -> list[dict]:
    # Raw tool responses from old turns are the quickest way to blow up a
    # long chat. Keep the recent turns intact so the model can see the data it
    # just fetched, then keep only user/final-answer pairs for older turns.
    turns = _split_turns(history)
    if len(turns) <= 1:
        return history
    current = turns[-1]
    prior = turns[:-1]
    raw_start = max(0, len(prior) - RAW_HISTORY_TURNS)
    raw_prior = prior[raw_start:]
    compact: list[dict] = []
    for turn in prior[:raw_start]:
        if not turn or turn[0].get("role") != "user":
            continue
        final_content = ""
        for message in reversed(turn[1:]):
            if (
                message.get("role") == "assistant"
                and (message.get("content") or "").strip()
            ):
                final_content = message["content"]
                break
        if not final_content:
            continue
        compact.append({
            "role": "user",
            "content": turn[0].get("content") or "",
        })
        compact.append({"role": "assistant", "content": final_content})
    for turn in raw_prior:
        compact.extend(turn)
    compact.extend(current)
    return compact


def _fit_history(
    conversation: list[dict],
    tokenizer,
    *,
    add_generation_prompt: bool,
    max_tokens: int,
) -> tuple[str, list[int], int]:
    prompt = build_conversation_prompt(
        tokenizer,
        conversation,
        TOOLS,
        add_generation_prompt=add_generation_prompt,
    )
    prompt_ids = list(tokenizer.encode(prompt))
    dropped = 0
    while len(prompt_ids) > max_tokens:
        user_indices = [
            index
            for index, message in enumerate(conversation)
            if message.get("role") == "user"
        ]
        if len(user_indices) <= 1:
            break
        start, end = user_indices[0], user_indices[1]
        del conversation[start:end]
        dropped += end - start
        prompt = build_conversation_prompt(
            tokenizer,
            conversation,
            TOOLS,
            add_generation_prompt=add_generation_prompt,
        )
        prompt_ids = list(tokenizer.encode(prompt))
    return prompt, prompt_ids, dropped


def _agent_system_prompt(pinned_facts: str = "") -> str:
    prompt = SYSTEM_PROMPT
    if pinned_facts:
        prompt += "\n\n" + PINNED_FACTS_HEADER + pinned_facts
    return prompt


def _prepare_history(messages: list[dict]) -> tuple[list[dict], str]:
    history: list[dict] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "system":
            continue
        if role not in ("user", "assistant"):
            continue
        item: dict[str, Any] = {
            "role": role,
            "content": str(message.get("content") or ""),
        }
        calls = message.get("tool_calls")
        responses = message.get("tool_responses")
        if calls:
            item["tool_calls"] = calls
        if responses:
            item["tool_responses"] = responses
        history.append(item)
    if not history or history[-1].get("role") != "user":
        raise ToolAgentError("tool conversation must end with a user message")
    turns = _split_turns(history)
    # Only the most recent completed turn may pin facts. Earlier turns stay
    # in the real transcript while the token budget allows; they must not be
    # re-injected forever as "earlier conversation facts" after the topic or
    # customer has changed.
    prior_turns = turns[:-1]
    pinned_facts = (
        _extract_pinned_facts(prior_turns[-1:]) if prior_turns else ""
    )
    history = _compact_prior_turns(history)
    return (
        [
            {"role": "system", "content": _agent_system_prompt(pinned_facts)},
            *history,
        ],
        pinned_facts,
    )


def _context_customer_id(messages: list[dict]) -> int | None:
    """Find the active customer ID in prior tool results (newest first)."""
    for message in reversed(messages):
        responses = message.get("tool_responses") or []
        for tool_response in reversed(responses):
            response = tool_response.get("response")
            if isinstance(response, dict):
                customer = response.get("customer")
                if isinstance(customer, dict) and customer.get("id"):
                    return int(customer["id"])
                if response.get("customer_id"):
                    return int(response["customer_id"])
            if isinstance(response, list) and response:
                first = response[0]
                if isinstance(first, dict) and first.get("customer_id"):
                    return int(first["customer_id"])
    return None


def _safe_router_fallback(
    message: str,
    context_customer_id: int | None = None,
):
    """Best-effort one-tool fallback for explicit, unambiguous lookups.

    This is only a safety net when the model answers without calling any tool.
    It deliberately ignores broad or context-dependent prompts where rerouting
    could change the user's intent. ``list_refunds`` is repaired here so the
    router's default 30-day window does not hide older refunds.
    """
    try:
        from studio.store.router import Route, route_message_regex
    except Exception:
        return None

    route = route_message_regex(message)
    if re.search(r"\b(?:policy|policies|rules|explain)\b", message, re.I):
        return None
    self_reference = re.search(
        r"\b(?:my|i|me|mine|anything|any)\b", message, re.I
    )
    if route is None and context_customer_id is not None and self_reference:
        if re.search(r"\brefund(?:s|ed)?\b", message, re.I):
            route = Route(
                "list_refunds",
                {"customer_id": context_customer_id},
            )
        elif re.search(r"\b(?:orders?|ordered|order\s+history)\b", message, re.I):
            route = Route(
                "list_orders",
                {"customer_id": context_customer_id},
            )
    if route is None:
        return None
    arguments = dict(route.arguments)

    if route.tool in ("get_order", "get_product"):
        return route
    if route.tool in ("list_orders", "get_customer"):
        return route if arguments.get("customer_id") is not None else None
    if route.tool == "list_refunds":
        if arguments.get("customer_id") is None:
            if context_customer_id is None or not self_reference:
                return None
            arguments["customer_id"] = context_customer_id
        if re.search(r"\b(?:last|past)\s+\d+\s+days?\b", message, re.I):
            days = arguments.pop("days", None)
            if days is not None:
                try:
                    from studio.store.router import _refund_since

                    arguments["since"] = _refund_since(days, None)
                except Exception:
                    return None
        else:
            arguments.pop("days", None)
        return type(route)(route.tool, arguments)
    if route.tool == "search_products" and arguments.get("category"):
        return route
    return None


def _forward(engine, ids: list[int], cache) -> Any:
    logits = engine.forward(ids, cache)
    mx.eval(logits)
    return logits


def _tool_prompt_prefix(engine):
    """Cache the constant system+tools+user-role prefix for this engine."""
    lock = getattr(engine, "_tool_prefix_lock", None)
    if lock is None:
        lock = threading.Lock()
        setattr(engine, "_tool_prefix_lock", lock)
    with lock:
        ids = getattr(engine, "_tool_prefix_ids", None)
        cache = getattr(engine, "_tool_prefix_cache", None)
        if ids is not None and cache is not None:
            return ids, cache

        tokenizer = engine.tokenizer

        def probe(text: str) -> list[int]:
            prompt = build_conversation_prompt(
                tokenizer,
                [
                    {"role": "system", "content": _agent_system_prompt()},
                    {"role": "user", "content": text},
                ],
                TOOLS,
                add_generation_prompt=True,
            )
            return list(tokenizer.encode(prompt))

        first = probe("zebra-8f1")
        second = probe("quartz-9b2")
        common = 0
        for left, right in zip(first, second):
            if left != right:
                break
            common += 1
        ids = first[:common]
        cache = engine.new_cache()
        _forward(engine, ids, cache)
        setattr(engine, "_tool_prefix_ids", ids)
        setattr(engine, "_tool_prefix_cache", cache)
        return ids, cache


def warm_tool_prefix(engine) -> int:
    """Warm the constant prompt prefix at server startup."""
    ids, _ = _tool_prompt_prefix(engine)
    return len(ids)


def run_tool_turn(
    engine,
    messages: list[dict],
    *,
    max_new_tokens: int = 1024,
    prompt_token_limit: int | None = None,
    max_tool_groups: int = 4,
    repair_syntax: bool = True,
    router_fallback: bool = True,
    on_event: Callable[[dict], None] | None = None,
) -> dict:
    """Run one user turn through the fine-tuned model's tool-call loop.

    `messages` contains prior user/assistant messages (without the system
    prompt). The last couple of prior turns keep their raw tool transcripts;
    older turns are compacted to their final answers plus a small pinned-fact
    block. The oldest turns are dropped if the history still fills the prompt.
    Tool-call/response messages from the current turn are preserved. KV-cache
    reuse between tool groups avoids re-prefilling the same prefix. A safe
    router fallback handles explicit single-tool lookups if the model answers
    without calling any tool. Each generation is greedy: tool-call correctness
    matters more than sampling variety in this mode.
    """
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    if prompt_token_limit is None:
        prompt_token_limit = MAX_TOOL_PROMPT_TOKENS
    if prompt_token_limit < 1:
        raise ValueError("prompt_token_limit must be >= 1")

    tokenizer = engine.tokenizer
    controls = tool_controls(tokenizer)
    stop_reasons = {
        controls["turn_start"]: "turn_start",
        controls["turn_end"]: "turn_end",
        controls["tool_response_start"]: "tool_response_start",
        controls["eos"]: "eos",
    }

    conversation, pinned_facts = _prepare_history(messages)
    generated_messages: list[dict] = []
    tool_groups: list[dict] = []
    errors: list[str] = []
    step_times: list[float] = []
    total_generated = 0
    max_prompt_tokens = 0
    prefilled_tokens = 0
    cached_tokens = 0
    cache_hits = 0
    cache_misses = 0
    history_dropped = 0
    reuse_cache = None
    reuse_ids: list[int] = []
    first_token_latency: float | None = None
    content_streamed = False
    first_generation = True
    started = time.perf_counter()
    last_reason = "completed"
    fallback_route = None
    fallback_used = False
    if router_fallback and max_tool_groups > 0:
        context_customer_id = _context_customer_id(messages)
        last_user_message = next(
            (
                str(message.get("content") or "")
                for message in reversed(conversation)
                if message.get("role") == "user"
            ),
            "",
        )
        fallback_route = _safe_router_fallback(
            last_user_message,
            context_customer_id=context_customer_id,
        )

    def emit(event: dict) -> None:
        if on_event is None:
            return
        try:
            on_event(event)
        except Exception:
            # A UI disconnect must not stop the model loop.
            pass

    for _ in range(max_tool_groups + 2):
        prompt, prompt_ids, dropped = _fit_history(
            conversation,
            tokenizer,
            add_generation_prompt=first_generation,
            max_tokens=prompt_token_limit,
        )
        history_dropped += dropped
        if dropped:
            reuse_cache = None
            reuse_ids = []
        max_prompt_tokens = max(max_prompt_tokens, len(prompt_ids))
        if len(prompt_ids) > prompt_token_limit:
            raise ToolAgentError(
                f"conversation needs {len(prompt_ids)} prompt tokens; "
                f"the tool-mode limit is {prompt_token_limit}"
            )

        prefill_started = time.perf_counter()
        if (
            reuse_cache is not None
            and len(reuse_ids) < len(prompt_ids)
            and prompt_ids[:len(reuse_ids)] == reuse_ids
        ):
            cache = reuse_cache
            suffix = prompt_ids[len(reuse_ids):]
            logits = _forward(engine, suffix, cache)
            prefilled_tokens += len(suffix)
            cached_tokens += len(reuse_ids)
            cache_hits += 1
        else:
            try:
                prefix_ids, prefix_cache = _tool_prompt_prefix(engine)
            except Exception:
                prefix_ids, prefix_cache = [], None
            common = 0
            if prefix_cache is not None and prefix_ids:
                for cached_id, prompt_id in zip(prefix_ids, prompt_ids):
                    if cached_id != prompt_id:
                        break
                    common += 1
            if common and common < len(prompt_ids):
                cache = clone_cache(prefix_cache)
                if common < len(prefix_ids):
                    trim_prompt_cache(cache, len(prefix_ids) - common)
                suffix = prompt_ids[common:]
                logits = _forward(engine, suffix, cache)
                prefilled_tokens += len(suffix)
                cached_tokens += common
                cache_hits += 1
            else:
                cache = engine.new_cache()
                logits = _forward(engine, prompt_ids, cache)
                prefilled_tokens += len(prompt_ids)
                cache_misses += 1
            reuse_cache = None
            reuse_ids = []

        if first_token_latency is None:
            first_token_latency = time.perf_counter() - prefill_started

        tokens: list[int] = []
        awaiting_after_call = False
        mode: str | None = None
        shown = ""
        segment_content_streamed = False
        reason = "max_tokens"
        allow_router_fallback = (
            fallback_route is not None
            and not fallback_used
            and not tool_groups
        )

        for _step in range(max_new_tokens):
            token = int(mx.argmax(logits[0, -1]))

            if token in stop_reasons:
                reason = (
                    "tool_calls_ready"
                    if awaiting_after_call
                    else stop_reasons[token]
                )
                break

            if awaiting_after_call:
                if token == controls["tool_call_start"]:
                    tokens.append(token)
                    awaiting_after_call = False
                    logits = _forward(engine, [token], cache)
                    continue
                reason = "tool_calls_ready"
                break

            if mode is None:
                if token == controls["tool_call_start"]:
                    mode = "tool"
                elif token == controls["channel_start"]:
                    mode = "buffer"
                else:
                    mode = "content"

            tokens.append(token)
            if token == controls["tool_call_end"]:
                awaiting_after_call = True

            step_started = time.perf_counter()
            logits = _forward(engine, [token], cache)
            step_times.append(time.perf_counter() - step_started)

            if mode == "content":
                decoded = engine.decode(tokens)
                piece = decoded[len(shown):]
                shown = decoded
                if piece:
                    if not allow_router_fallback:
                        segment_content_streamed = True
                        emit({"type": "content", "text": piece})

        total_generated += len(tokens)
        last_reason = reason
        decoded = engine.decode(tokens)
        has_tool_call = controls["tool_call_start"] in tokens

        if has_tool_call:
            if len(tool_groups) >= max_tool_groups:
                raise ToolAgentError("model exceeded the tool-group limit")
            try:
                calls = parse_tool_calls(
                    decoded,
                    repair_syntax=repair_syntax,
                )
            except Exception as exc:
                raise ToolAgentError(
                    f"tool-call parse failed: {exc}; "
                    f"raw={decoded[:500]!r}"
                ) from exc
            starts = tokens.count(controls["tool_call_start"])
            ends = tokens.count(controls["tool_call_end"])
            if starts != ends or starts != len(calls):
                raise ToolAgentError(
                    "tool-call block count mismatch: "
                    f"starts={starts}, ends={ends}, parsed={len(calls)}"
                )

            responses = []
            for call in calls:
                try:
                    name, response = execute_tool(
                        call["name"], call["arguments"]
                    )
                except Exception as exc:
                    name = call["name"]
                    response = {
                        "error": f"{type(exc).__name__}: {exc}"
                    }
                    errors.append(
                        f"tool execution failed for {name}: "
                        f"{type(exc).__name__}: {exc}"
                    )
                responses.append({"name": name, "response": response})

            emit({
                "type": "tool",
                "calls": calls,
                "responses": responses,
            })

            message = {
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
            conversation.append(message)
            generated_messages.append(message)
            tool_groups.append({
                "calls": calls,
                "responses": responses,
                "reason": reason,
            })
            trim_prompt_cache(cache, len(tokens))
            reuse_cache = cache
            reuse_ids = prompt_ids
            first_generation = False
            continue

        if allow_router_fallback:
            call = {
                "name": fallback_route.tool,
                "arguments": dict(fallback_route.arguments),
            }
            try:
                name, response = execute_tool(
                    call["name"], call["arguments"]
                )
            except Exception as exc:
                name = call["name"]
                response = {"error": f"{type(exc).__name__}: {exc}"}
                errors.append(
                    f"tool execution failed for {name}: "
                    f"{type(exc).__name__}: {exc}"
                )
            responses = [{"name": name, "response": response}]
            emit({
                "type": "tool",
                "calls": [call],
                "responses": responses,
            })
            message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": call["name"],
                            "arguments": call["arguments"],
                        }
                    }
                ],
                "tool_responses": responses,
            }
            conversation.append(message)
            generated_messages.append(message)
            tool_groups.append({
                "calls": [call],
                "responses": responses,
                "reason": "router_fallback",
            })
            fallback_used = True
            fallback_route = None
            reuse_cache = None
            reuse_ids = []
            first_generation = False
            continue

        text = strip_thinking(decoded).strip()
        if not text:
            raise ToolAgentError("model returned an empty final answer")
        details = _format_answer_details(tool_groups)
        if details:
            text = text.rstrip() + "\n\n" + details

        if generated_messages and generated_messages[-1].get("tool_calls"):
            # The final content is the tail of the last tool-call message,
            # matching the training format.
            generated_messages[-1]["content"] = text
            conversation[-1]["content"] = text
        else:
            message = {"role": "assistant", "content": text}
            conversation.append(message)
            generated_messages.append(message)

        content_streamed = segment_content_streamed
        if details and content_streamed:
            emit({"type": "content", "text": "\n\n" + details})
        total_seconds = time.perf_counter() - started
        return {
            "text": text,
            "messages": generated_messages,
            "tool_groups": tool_groups,
            "errors": errors,
            "prompt_tokens": max_prompt_tokens,
            "prefilled_tokens": prefilled_tokens,
            "cached_tokens": cached_tokens,
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "history_dropped": history_dropped,
            "pinned_facts": bool(pinned_facts),
            "router_fallback": fallback_used,
            "details_added": bool(details),
            "generated_tokens": total_generated,
            "ttft": first_token_latency or 0.0,
            "step_times": step_times,
            "total_seconds": total_seconds,
            "tokens_per_second": (
                total_generated / total_seconds if total_seconds else 0.0
            ),
            "mean_step_ms": (
                sum(step_times) / len(step_times) * 1000
                if step_times
                else 0.0
            ),
            "content_streamed": content_streamed,
            "stop_reason": last_reason,
        }

    raise ToolAgentError("model exceeded the tool-turn limit")
