from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import TYPE_CHECKING

from studio.store.registry import PLANNER_SYSTEM, TOOL_SPECS

if TYPE_CHECKING:
    from studio.store.router import Route


def coerce_route(tool: str | None, arguments: dict | None) -> Route | None:
    from studio.store.router import Route

    if not tool:
        return None
    name = str(tool).strip()
    if name not in TOOL_SPECS:
        return None
    args = dict(arguments or {})

    if name == "search_products":
        out: dict = {"in_stock": True, "limit": 20}
        if args.get("query"):
            out["query"] = str(args["query"]).strip()
        if args.get("category"):
            out["category"] = str(args["category"]).lower()
        if args.get("os"):
            out["os"] = str(args["os"]).lower()
        if args.get("max_price") is not None:
            out["max_price"] = float(args["max_price"])
        if "in_stock" in args:
            out["in_stock"] = bool(args["in_stock"])
        if "limit" in args:
            out["limit"] = max(1, int(args["limit"]))
        if args.get("sort_by") in ("price", "rating"):
            out["sort_by"] = args["sort_by"]
        if args.get("sort_order") in ("asc", "desc"):
            out["sort_order"] = args["sort_order"]
        if args.get("min_rating") is not None:
            out["min_rating"] = float(args["min_rating"])
        if args.get("min_stock") is not None:
            out["min_stock"] = int(args["min_stock"])
        return Route(name, out)

    if name == "get_product":
        sku = str(args.get("sku", "")).strip().upper()
        if not sku:
            return None
        return Route(name, {"sku": sku})

    if name == "get_order":
        ref = str(args.get("order_ref", "")).strip().upper()
        if not ref:
            return None
        return Route(name, {"order_ref": ref})

    if name in ("list_orders", "get_customer"):
        if "customer_id" not in args:
            return None
        return Route(name, {"customer_id": int(args["customer_id"])})

    if name == "list_refunds":
        out: dict = {}
        if args.get("customer_id") is not None:
            out["customer_id"] = int(args["customer_id"])
        if args.get("since"):
            out["since"] = str(args["since"])
        if args.get("min_amount") is not None:
            out["min_amount"] = float(args["min_amount"])
        if args.get("limit") is not None:
            out["limit"] = max(1, int(args["limit"]))
        # Backwards compatibility for an old planner response.
        if args.get("days") is not None:
            out["days"] = max(1, int(args["days"]))
        return Route(name, out)

    return None


def parse_planner_json(text: str) -> Route | None:
    raw = text.strip()
    if not raw:
        return None
    match = re.search(r"\{[\s\S]*\}", raw)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if data.get("tool") is None:
        return None
    return coerce_route(data.get("tool"), data.get("arguments"))


def plan_with_llm(
    message: str,
    generate_text: Callable[[str, str], str],
) -> Route | None:
    text = generate_text(PLANNER_SYSTEM, message.strip())
    return parse_planner_json(text)
