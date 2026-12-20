from __future__ import annotations

TOOL_SPECS: dict[str, dict] = {
    "search_products": {
        "args": {
            "query": "optional product name/brand/tag text",
            "category": "beauty|fashion|footwear|mobiles|laptops|sports_outdoors|furniture|home_kitchen|grocery|automotive|jewelry",
            "os": "android|ios|optional",
            "max_price": "number optional",
            "in_stock": "bool default true",
            "limit": "int default 20",
            "sort_by": "price|rating optional",
            "sort_order": "asc|desc optional",
            "min_rating": "number optional",
            "min_stock": "int optional",
        },
    },
    "get_product": {"args": {"sku": "BEA-ESS-ESS-001 style"}},
    "get_order": {"args": {"order_ref": "ORD-#####"}},
    "list_orders": {"args": {"customer_id": "int"}},
    "get_customer": {"args": {"customer_id": "int"}},
    "list_refunds": {
        "args": {
            "since": "ISO 8601 timestamp optional",
            "min_amount": "number optional",
            "customer_id": "int optional",
            "limit": "int default 50",
        },
    },
}

PLANNER_SYSTEM = """You choose one store lookup tool for the customer message.
Reply with ONLY one JSON object, no markdown:
{"tool":"<name>","arguments":{...}}

Tools:
- search_products: query (optional name/brand/tag text), category (beauty, fashion, footwear, mobiles, laptops, sports_outdoors, furniture, home_kitchen, grocery, automotive, jewelry), os (android/ios), max_price, in_stock, limit, sort_by (price|rating), sort_order (asc|desc), min_rating, min_stock
- get_product: sku
- get_order: order_ref (ORD-#####)
- list_orders: customer_id
- get_customer: customer_id
- list_refunds: since (ISO timestamp optional), min_amount (optional), limit (optional), optional customer_id. Status is not a filter.
For search_products, use a short product noun in query, not the whole sentence. "men's tshirts" -> {"tool":"search_products","arguments":{"query":"tshirt","category":"mens-shirts"}}. "what do you have in clothing?" -> {"tool":"search_products","arguments":{"category":"fashion","limit":10}}. Everyday aliases such as clothing -> fashion, phones -> mobiles, and computers -> laptops are accepted. The top-level categories are beauty, fashion, footwear, mobiles, laptops, electronics, audio, gaming, appliances, sports_outdoors, furniture, home_kitchen, grocery, automotive, health, baby, toys_games, books_media, office, pet_supplies, garden, luggage, tools, and jewelry.
If nothing applies: {"tool":null}
"""
