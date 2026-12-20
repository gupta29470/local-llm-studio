from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from studio.store.persona import NO_ROUTE_STORE, STORE_PERSONA
from studio.store.tools import (
    format_context,
    format_store_datetime,
    get_customer,
    get_order,
    get_product,
    list_orders,
    list_refunds,
    search_products,
)

ORDER_RE = re.compile(r"\b(ORD-\d{5})\b", re.IGNORECASE)
SKU_RE = re.compile(
    r"\b((?:[A-Z]{2,5}(?:-[A-Z0-9]{1,12}){1,4}-\d{1,4}|[A-Z]{3}-\d{4}))\b"
)
PRICE_RE = re.compile(
    r"(?:under|below|less than)\s*\$?\s*(\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)
RATING_FLOOR_RE = re.compile(
    r"rating\s+(?:of\s+)?(?:at least|>=?|over|above)\s*(\d(?:\.\d+)?)",
    re.IGNORECASE,
)

REFUND_RE = re.compile(r"\brefunds?\b", re.IGNORECASE)
DAYS_RE = re.compile(r"(?:last|past)\s+(\d+)\s+days?", re.IGNORECASE)
CUSTOMER_ID_RE = re.compile(
    r"(?:customer\s*(?:id\s*)?(?:is\s*)?|my\s+customer\s+id\s+is\s+)(\d{1,6})\b",
    re.IGNORECASE,
)
ORDER_LIST_RE = re.compile(
    r"\b(?:(?:list|show)\s+(?:my\s+)?orders?|my\s+orders?|order\s+history)\b",
    re.IGNORECASE,
)
CUSTOMER_PROFILE_RE = re.compile(
    r"\b(who\s+is|profile|account|tell\s+me\s+about)\b.*\bcustomer\b|\bcustomer\b.*\bprofile\b",
    re.IGNORECASE,
)
PHONE_HINTS = ("phone", "phones", "mobile", "mobiles", "android", "iphone", "ios")
LAPTOP_HINTS = ("laptop", "laptops")

TOOL_NARRATION: dict[str, str] = {
    "search_products": (
        "Start with a short intro, then list matching products with name, SKU, "
        "price, stock, rating, and availability. Do not add products that are "
        "not in the block.\n\n"
    ),
    "get_product": (
        "Use the full product record: name, SKU, brand, category, description, "
        "price, discount, stock, availability, rating, tags, warranty, shipping, "
        "return policy, minimum order quantity, dimensions, reviews, and image "
        "links when relevant.\n\n"
    ),
    "get_order": (
        "Summarize order status for the customer: who ordered, when, items, "
        "payment, and shipment if present.\n\n"
    ),
    "list_orders": (
        "Greet the customer by name when shown. Summarize how many orders, then "
        "list each order reference with status, total, and date. "
        "Offer to look up one order for line-item detail.\n\n"
    ),
    "get_customer": (
        "Introduce the customer by name, tier, and city. Include order count and "
        "lifetime spend from the block.\n\n"
    ),
    "list_refunds": (
        "Lead with the refund count from the block. If asked how many, give that "
        "number first. Then summarize each refund briefly (order ref, amount, status).\n\n"
    ),
}

@dataclass(frozen=True)
class Route:
    tool: str
    arguments: dict

CUSTOMER_NUM_RE = re.compile(r"\bcustomer\s+(\d{1,6})\b", re.IGNORECASE)

def parse_customer_id(message: str) -> int | None:
    match = CUSTOMER_ID_RE.search(message)
    if match:
        return int(match.group(1))
    match = CUSTOMER_NUM_RE.search(message)
    if match:
        return int(match.group(1))
    return None


def _gender_query(lower: str) -> str | None:
    if re.search(r"\b(?:men|mens|man|male|guys?)\b", lower):
        return "man"
    if re.search(r"\b(?:women|womens|woman|female|ladies|girls?)\b", lower):
        return "woman"
    return None


def _catalog_fallback_route(message: str) -> Route | None:
    """Route ordinary product browsing language when the model skips tools.

    This is intentionally narrow: it only fires for catalogue vocabulary,
    after all order/customer/SKU routes had a chance to match. The LLM still
    handles intent; this is a safety net for the common cases that previously
    ended in an empty tool call or a clarifying question.
    """
    lower = message.lower()
    if re.search(r"\b(?:policy|policies|rules|explain)\b", lower):
        return None
    gender = _gender_query(lower)

    if re.search(r"\b(?:t[\s-]?shirts?|tees?)\b", lower):
        return Route("search_products", {
            "query": "tshirt",
            "category": "mens-shirts" if gender != "woman" else "fashion",
            "limit": 5,
        })
    if re.search(r"\bshirts?\b", lower):
        return Route("search_products", {
            "query": "shirt",
            "category": "mens-shirts" if gender != "woman" else "fashion",
            "limit": 5,
        })
    if re.search(r"\bjeans?\b", lower):
        return Route("search_products", {"query": "jeans", "category": "fashion", "limit": 5})
    if re.search(r"\bdress(?:es)?\b", lower):
        return Route("search_products", {
            "query": "dress", "category": "womens-dresses", "limit": 5,
        })
    if re.search(r"\bwatch(?:es)?\b", lower):
        return Route("search_products", {"query": "watch", "category": "fashion", "limit": 5})
    if re.search(r"\bshoes?\b", lower):
        return Route("search_products", {"query": "shoe", "category": "footwear", "limit": 5})
    if re.search(r"\bbags?\b", lower):
        return Route("search_products", {"query": "bag", "category": "fashion", "limit": 5})
    if re.search(r"\bsunglasses\b", lower):
        return Route("search_products", {"query": "sunglasses", "category": "fashion", "limit": 5})

    if re.search(r"\b(?:clothing|clothes|apparel|fashion)\b", lower):
        arguments: dict = {"category": "fashion", "limit": 10}
        if gender:
            arguments["query"] = gender
        return Route("search_products", arguments)

    if gender:
        if re.fullmatch(r"\s*(?:men|mens|man|women|womens|woman)['’]?s?\.?\s*", lower):
            return Route("search_products", {
                "category": "fashion", "query": gender, "limit": 10,
            })
        if re.search(
            r"\b(?:what|show|list|any|have|need|want|looking|items|products|something)\b",
            lower,
        ):
            return Route("search_products", {
                "category": "fashion", "query": gender, "limit": 10,
            })
    return None

def _search_query_label(arguments: dict) -> str:
    parts = []
    if arguments.get("query"):
        parts.append(f'search "{arguments["query"]}"')
    if arguments.get("category"):
        parts.append(str(arguments["category"]))
    if arguments.get("os"):
        parts.append(f"os={arguments['os']}")
    if arguments.get("max_price") is not None:
        parts.append(f"max ${arguments['max_price']}")
    if arguments.get("in_stock"):
        parts.append("in stock")
    if arguments.get("min_rating") is not None:
        parts.append(f"rating >= {arguments['min_rating']}")
    if arguments.get("min_stock") is not None:
        parts.append(f"stock >= {arguments['min_stock']}")
    if arguments.get("sort_by"):
        parts.append(
            f"sorted by {arguments['sort_by']} "
            f"{arguments.get('sort_order') or ('asc' if arguments['sort_by'] == 'price' else 'desc')}"
        )
    return ", ".join(parts) if parts else "catalogue search"



def _apply_search_ranking(arguments: dict, text: str) -> dict:
    """Add the server-side sort/floor hints for explicit ranking language."""
    lower = text.lower()
    floor = RATING_FLOOR_RE.search(text)
    if floor:
        arguments["min_rating"] = float(floor.group(1))
    if re.search(r"\b(?:highest[- ]?rated|best[- ]?rated|top[- ]?rated|highest rating)\b", lower):
        arguments["sort_by"] = "rating"
        arguments["sort_order"] = "desc"
    elif re.search(r"\b(?:lowest[- ]?rated|worst[- ]?rated|lowest rating)\b", lower):
        arguments["sort_by"] = "rating"
        arguments["sort_order"] = "asc"
    elif re.search(r"\b(?:most expensive|highest price|priciest)\b", lower):
        arguments["sort_by"] = "price"
        arguments["sort_order"] = "desc"
    elif re.search(r"\b(?:cheapest|lowest price|least expensive)\b", lower):
        arguments["sort_by"] = "price"
        arguments["sort_order"] = "asc"
    if arguments.get("sort_by") or arguments.get("min_rating") is not None:
        arguments["limit"] = max(int(arguments.get("limit", 20)), 50)
    return arguments


def route_message_regex(message: str) -> Route | None:
    text = message.strip()
    if not text:
        return None

    order_match = ORDER_RE.search(text)
    if order_match:
        return Route(
            "get_order",
            {"order_ref": order_match.group(1).upper()},
        )

    sku_match = SKU_RE.search(text.upper())
    if sku_match and not order_match:
        return Route("get_product", {"sku": sku_match.group(1).upper()})

    customer_id = parse_customer_id(text)
    if customer_id is not None and ORDER_LIST_RE.search(text):
        return Route("list_orders", {"customer_id": customer_id})

    if customer_id is not None and CUSTOMER_PROFILE_RE.search(text):
        return Route("get_customer", {"customer_id": customer_id})

    if customer_id is not None and re.search(r"\bwho\s+is\b", text, re.IGNORECASE):
        return Route("get_customer", {"customer_id": customer_id})

    if REFUND_RE.search(text):
        day_match = DAYS_RE.search(text)
        arguments: dict = {}
        if day_match:
            arguments["days"] = max(1, int(day_match.group(1)))
        if customer_id is not None:
            arguments["customer_id"] = customer_id
        return Route("list_refunds", arguments)

    lower = text.lower()
    if any(hint in lower for hint in PHONE_HINTS):
        arguments = {
            "category": "mobiles",
            "in_stock": True,
            "limit": 5,
        }
        if "android" in lower:
            arguments["os"] = "android"
        elif "iphone" in lower or "ios" in lower:
            arguments["os"] = "ios"
        price_match = PRICE_RE.search(text)
        if price_match:
            arguments["max_price"] = float(price_match.group(1).replace(",", ""))
        return Route("search_products", _apply_search_ranking(arguments, text))

    if any(hint in lower for hint in LAPTOP_HINTS):
        arguments = {
            "category": "laptops",
            "in_stock": True,
            "limit": 5,
        }
        price_match = PRICE_RE.search(text)
        if price_match:
            arguments["max_price"] = float(price_match.group(1).replace(",", ""))
        return Route("search_products", _apply_search_ranking(arguments, text))

    catalog_route = _catalog_fallback_route(text)
    if catalog_route is not None:
        return Route(
            catalog_route.tool,
            _apply_search_ranking(dict(catalog_route.arguments), text),
        )

    return None


def route_message(message: str) -> Route | None:
    return route_message_regex(message)


def resolve_route(
    message: str,
    *,
    llm_plan: Callable[[str], Route | None] | None = None,
) -> tuple[Route | None, str]:
    planned = route_message_regex(message)
    if planned is not None:
        return planned, "regex"
    if llm_plan is not None:
        guessed = llm_plan(message)
        if guessed is not None:
            return guessed, "llm"
    return None, "none"


def _refund_since(days: int, db_path: str | Path | None) -> str:
    rows = list_refunds(limit=250, db_path=db_path)
    if not rows:
        return "1970-01-01T00:00:00"
    latest = max(row["requested_at"] for row in rows)
    cutoff = datetime.strptime(latest, "%Y-%m-%dT%H:%M:%S") - timedelta(days=days)
    return cutoff.strftime("%Y-%m-%dT%H:%M:%S")


def execute_route(
    planned: Route,
    *,
    db_path: str | Path | None = None,
) -> str:
    if planned.tool == "get_order":
        payload = get_order(
            planned.arguments["order_ref"],
            db_path=db_path,
        )
        return format_context("get_order", payload)

    if planned.tool == "get_product":
        payload = get_product(planned.arguments["sku"], db_path=db_path)
        return format_context("get_product", payload)

    if planned.tool == "get_customer":
        payload = get_customer(
            planned.arguments["customer_id"],
            db_path=db_path,
        )
        return format_context("get_customer", payload)

    if planned.tool == "list_orders":
        customer_id = planned.arguments["customer_id"]
        payload = list_orders(customer_id, db_path=db_path)
        if payload.get("customer") is None:
            payload["customer_id"] = customer_id
        return format_context("list_orders", payload)

    if planned.tool == "list_refunds":
        days = planned.arguments.get("days")
        since = planned.arguments.get("since")
        if since is None and days is not None:
            since = _refund_since(int(days), db_path)
        customer_id = planned.arguments.get("customer_id")
        min_amount = planned.arguments.get("min_amount")
        limit = int(planned.arguments.get("limit", 250))
        rows = list_refunds(
            since=since,
            customer_id=customer_id,
            min_amount=min_amount,
            limit=limit,
            db_path=db_path,
        )
        if since is not None:
            filter_line = (
                "filter: refunds on or after "
                f"{format_store_datetime(since)}"
            )
            if days is not None:
                filter_line += f" (last {days} days)"
        else:
            filter_line = "filter: all refunds"
        header_lines = [filter_line]
        if customer_id is not None:
            header_lines.append(f"customer_id: {customer_id}")
        if min_amount is not None:
            header_lines.append(f"min_amount: {min_amount}")
        header_lines.append(f"count: {len(rows)}")
        return format_context(
            "list_refunds",
            {"rows": rows, "header_lines": header_lines},
        )

    if planned.tool == "search_products":
        result = search_products(**planned.arguments, db_path=db_path)
        result["query_label"] = _search_query_label(planned.arguments)
        return format_context("search_products", result)

    raise ValueError(f"unknown tool {planned.tool!r}")


def _instructions_for(tool: str | None) -> str:
    if tool is None:
        return STORE_PERSONA + NO_ROUTE_STORE
    guide = TOOL_NARRATION.get(tool, "")
    return STORE_PERSONA + guide


def _route_products(
    planned: Route,
    *,
    db_path: str | Path | None = None,
) -> list[dict]:
    if planned.tool == "get_product":
        row = get_product(planned.arguments["sku"], db_path=db_path)
        return [row] if row else []
    if planned.tool == "search_products":
        rows = search_products(**planned.arguments, db_path=db_path)["products"]
        return [
            get_product(row["sku"], db_path=db_path) or row
            for row in rows
        ]
    return []


def compose_prompt(
    user_message: str,
    system_prompt: str = "",
    *,
    grounded: bool = False,
    db_path: str | Path | None = None,
    llm_plan: Callable[[str], Route | None] | None = None,
) -> tuple[str, str, dict]:
    meta: dict = {"grounded": bool(grounded)}
    if not grounded:
        return system_prompt, user_message, meta

    planned, route_via = resolve_route(user_message, llm_plan=llm_plan)
    meta["route_via"] = route_via

    if planned is None:
        meta["grounded"] = True
        meta["tool"] = None
        meta["reason"] = "no_matching_route"
        enriched = _instructions_for(None)
        if system_prompt:
            enriched += system_prompt.rstrip() + "\n\n"
        return enriched, user_message, meta

    try:
        context = execute_route(planned, db_path=db_path)
    except FileNotFoundError as exc:
        meta["grounded"] = True
        meta["tool"] = planned.tool
        meta["reason"] = "store_unavailable"
        meta["detail"] = str(exc)
        return system_prompt, user_message, meta

    enriched = _instructions_for(planned.tool) + context
    if system_prompt:
        enriched += system_prompt.rstrip() + "\n\n"

    try:
        products = _route_products(planned, db_path=db_path)
    except Exception:
        products = []

    meta.update({
        "grounded": True,
        "tool": planned.tool,
        "arguments": planned.arguments,
        "context_chars": len(context),
        "products": products,
    })
    return enriched, user_message, meta


def prepare_for_chat(
    request_prompt: str,
    request_system: str,
    *,
    grounded: bool,
    db_path: str | Path | None = None,
    llm_plan: Callable[[str], Route | None] | None = None,
) -> tuple[str, dict]:
    system, user, meta = compose_prompt(
        request_prompt,
        request_system,
        grounded=grounded,
        db_path=db_path,
        llm_plan=llm_plan,
    )
    return (system or "") + user, meta
