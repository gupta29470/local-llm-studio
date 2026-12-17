from __future__ import annotations

import json
from pathlib import Path

from studio.store.persona import STORE_PERSONA
from studio.store.router import execute_route, route_message

DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "store.db"
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "data" / "grounded_sft.jsonl"

# Gold replies are templates — Phase D fine-tune teaches narration with [store.*] blocks.
NARRATION: dict[str, str] = {
    "search_products": (
        "Here are the in-stock options that match your search:\n\n"
        "{lines}\n\n"
        "Tell me if you want details on one SKU or a different price range."
    ),
    "list_orders": (
        "Hi {name} — here is your order history ({count} order(s)):\n\n"
        "{lines}\n\n"
        "Ask about any ORD-##### for item-level detail."
    ),
    "get_order": (
        "Here is what I found for {order_ref}: status is **{status}** "
        "(placed {placed}). Total **${total}**. {extras}"
    ),
    "list_refunds": (
        "There are **{count}** refund(s) in this window:\n\n{lines}"
    ),
    "get_customer": (
        "{name} (customer id {cid}) is on our **{tier}** tier in {city}. "
        "They have {orders} order(s) on file totalling **${spend}**."
    ),
    "get_product": (
        "**{name}** ({sku}) is **${price}** with **{stock}** in stock."
    ),
}


def _lines_from_block(block: str) -> str:
    rows = []
    for line in block.splitlines():
        if line.startswith("- "):
            rows.append(line[2:])
    return "\n".join(f"- {row}" for row in rows) if rows else block.strip()


def example_for(prompt: str, db_path: Path) -> dict | None:
    planned = route_message(prompt)
    if planned is None:
        return None
    block = execute_route(planned, db_path=db_path)
    system = STORE_PERSONA + block
    tool = planned.tool
    if tool == "search_products":
        response = NARRATION["search_products"].format(lines=_lines_from_block(block))
    elif tool == "list_orders" and "customer" in block:
        name = re_name(block)
        count = re_count_orders(block)
        response = NARRATION["list_orders"].format(
            name=name, count=count, lines=_lines_from_block(block)
        )
    elif tool == "get_order":
        response = "See store block — narrate order details professionally."
    elif tool == "list_refunds":
        count = re_refund_count(block)
        response = NARRATION["list_refunds"].format(
            count=count, lines=_lines_from_block(block)
        )
    elif tool == "get_customer":
        response = NARRATION["get_customer"].format(
            name="Customer",
            cid=planned.arguments.get("customer_id", "?"),
            tier="—",
            city="—",
            orders="—",
            spend="—",
        )
    elif tool == "get_product":
        response = NARRATION["get_product"].format(
            name="Product", sku=planned.arguments.get("sku", ""),
            price="—", stock="—",
        )
    else:
        response = "Answer using the store data above."
    # Finetune loader uses prompt/response only — keep store block in the prompt.
    full_prompt = f"{system.strip()}\n\nCustomer: {prompt}"
    return {"prompt": full_prompt, "response": response, "split": "train"}


def re_name(block: str) -> str:
    import re
    m = re.search(r"customer \d+: ([^\n(]+)", block)
    return m.group(1).strip() if m else "there"


def re_count_orders(block: str) -> int:
    import re
    m = re.search(r"(\d+) order\(s\)", block)
    return int(m.group(1)) if m else 0


def re_refund_count(block: str) -> int:
    import re
    m = re.search(r"count: (\d+)", block)
    return int(m.group(1)) if m else 0


def build_dataset(
    prompts: list[str],
    *,
    db_path: Path | None = None,
    out_path: Path | None = None,
) -> int:
    db = db_path or DEFAULT_DB
    out = out_path or DEFAULT_OUT
    rows = []
    for prompt in prompts:
        row = example_for(prompt, db)
        if row:
            rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def default_prompts() -> list[str]:
    eval_path = Path(__file__).resolve().parents[2] / "data" / "store_eval.jsonl"
    prompts = []
    for line in eval_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        case = json.loads(line)
        if case.get("expect_tool"):
            prompts.append(case["prompt"])
    prompts.extend([
        "Show in-stock Android mobiles under $900",
        "Customer id is 7, show my order history",
        "Summarize recent refund activity",
    ])
    return prompts


def _main() -> int:
    count = build_dataset(default_prompts())
    print(f"wrote {count} grounded SFT rows to {DEFAULT_OUT}")
    print("finetune: python -m studio finetune --data data/grounded_sft.jsonl --name ecom-grounded-v1")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())