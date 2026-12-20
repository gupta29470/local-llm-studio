from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "store.db"


def _connection(path: str | Path | None) -> sqlite3.Connection:
    from studio.store.build import connect

    target = Path(path) if path is not None else DEFAULT_DB
    if not target.exists():
        raise FileNotFoundError(
            f"no database at {target} — run: python -m studio.store.build"
        )
    return connect(target)


def format_store_datetime(iso: str | None) -> str:
    if iso is None or not str(iso).strip():
        return "—"
    text = str(iso).strip()
    try:
        moment = datetime.strptime(text, "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return text
    return moment.strftime("%d %b %Y at %H:%M")


# The store is deliberately small and the model is allowed to phrase a
# search in ordinary language ("men's tshirts", "clothing for men").  These
# helpers make the store tolerant of that phrasing instead of asking the
# caller to guess the exact substring stored in the API record.
_SEARCH_STOPWORDS = frozenset(
    """
    a an and any are as at available availability be by can could do does for
    from have has hello hi i in is it list looking me my need needs of on or
    our please product products search show some stock tell than that the
    their them then there these this those to under us want we what when
    where which who will with would you your
    """.split()
)

_TOKEN_ALIASES = {
    "mens": "man",
    "men": "man",
    "man": "man",
    "womens": "woman",
    "women": "woman",
    "woman": "woman",
    "tee": "tshirt",
    "tees": "tshirt",
    "tshirts": "tshirt",
    "clothes": "clothing",
    "apparel": "clothing",
    "garment": "clothing",
    "garments": "clothing",
    "jewellery": "jewelry",
}

_TOP_LEVEL_CATEGORIES = frozenset(
    {
        "beauty",
        "fashion",
        "footwear",
        "mobiles",
        "laptops",
        "sports_outdoors",
        "furniture",
        "home_kitchen",
        "grocery",
        "automotive",
        "jewelry",
        "electronics",
        "audio",
        "gaming",
        "appliances",
        "books_media",
        "toys_games",
        "baby",
        "health",
        "office",
        "pet_supplies",
        "garden",
        "luggage",
        "tools",
    }
)

_RAW_CATEGORIES = frozenset(
    {
        "beauty",
        "fragrances",
        "skin-care",
        "tops",
        "mens-shirts",
        "womens-dresses",
        "mens-shoes",
        "womens-shoes",
        "mens-watches",
        "womens-watches",
        "womens-bags",
        "womens-jewellery",
        "sunglasses",
        "sports-accessories",
        "kitchen-accessories",
        "home-decoration",
        "groceries",
        "furniture",
        "mobile-accessories",
        "smartphones",
        "tablets",
        "laptops",
        "motorcycle",
        "vehicle",
    }
)

# Keys are folded the same way as user text (lowercase, punctuation gone,
# possessive 's stripped, using spaces between words).
_CATEGORY_ALIASES = {
    "clothing": "fashion",
    "clothes": "fashion",
    "apparel": "fashion",
    "menswear": "mens-shirts",
    "womenswear": "fashion",
    "men clothing": "mens-shirts",
    "mens clothing": "mens-shirts",
    "clothing for men": "mens-shirts",
    "clothes for men": "mens-shirts",
    "men fashion": "mens-shirts",
    "mens fashion": "mens-shirts",
    "men shirts": "mens-shirts",
    "mens shirts": "mens-shirts",
    "shirts for men": "mens-shirts",
    "shirt for men": "mens-shirts",
    "men tshirts": "mens-shirts",
    "mens tshirts": "mens-shirts",
    "men tshirt": "mens-shirts",
    "mens tshirt": "mens-shirts",
    "t shirts for men": "mens-shirts",
    "tshirts for men": "mens-shirts",
    "tshirt for men": "mens-shirts",
    "shirts": "mens-shirts",
    "shirt": "mens-shirts",
    "tshirts": "mens-shirts",
    "tshirt": "mens-shirts",
    "t shirts": "mens-shirts",
    "t shirt": "mens-shirts",
    "men shoes": "mens-shoes",
    "mens shoes": "mens-shoes",
    "men watches": "mens-watches",
    "mens watches": "mens-watches",
    "women clothing": "fashion",
    "womens clothing": "fashion",
    "clothing for women": "fashion",
    "clothes for women": "fashion",
    "women dresses": "womens-dresses",
    "womens dresses": "womens-dresses",
    "dresses for women": "womens-dresses",
    "women shoes": "womens-shoes",
    "womens shoes": "womens-shoes",
    "women watches": "womens-watches",
    "womens watches": "womens-watches",
    "women bags": "womens-bags",
    "womens bags": "womens-bags",
    "handbags": "womens-bags",
    "handbag": "womens-bags",
    "phones": "mobiles",
    "phone": "mobiles",
    "mobile phones": "mobiles",
    "cell phones": "mobiles",
    "cellphone": "mobiles",
    "computers": "laptops",
    "computer": "laptops",
    "sports": "sports_outdoors",
    "sport": "sports_outdoors",
    "outdoors": "sports_outdoors",
    "home goods": "home_kitchen",
    "homeware": "home_kitchen",
    "home": "home_kitchen",
    "kitchen": "home_kitchen",
    "jewellery": "jewelry",
    "jewelry": "jewelry",
    "sunglass": "sunglasses",
    "electronics": "electronics",
    "audio": "audio",
    "gaming": "gaming",
    "appliances": "appliances",
    "home appliances": "appliances",
    "books": "books_media",
    "books media": "books_media",
    "media": "books_media",
    "toys": "toys_games",
    "toys games": "toys_games",
    "games": "toys_games",
    "baby": "baby",
    "baby care": "baby",
    "health": "health",
    "health wellness": "health",
    "wellness": "health",
    "office": "office",
    "office supplies": "office",
    "pet": "pet_supplies",
    "pet supplies": "pet_supplies",
    "garden": "garden",
    "garden outdoor": "garden",
    "outdoor living": "garden",
    "luggage": "luggage",
    "travel": "luggage",
    "tools": "tools",
    "hardware": "tools",
}


def _fold_search_text(value) -> str:
    """Fold punctuation, possessives and common spelling variants.

    This runs on both the query and the product text, so matching is
    symmetrical: ``men's t-shirts`` and ``mens tshirts`` become the same two
    normalised terms rather than three different literal substrings.
    """
    text = str(value or "").casefold().replace("’", "'")
    text = re.sub(r"\b([a-z]+)'s\b", r"\1s", text)
    text = text.replace("'", "")
    text = re.sub(r"\bt[\s-]?shirts?\b", "tshirt", text)
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _stem_search_token(token: str) -> str:
    token = _TOKEN_ALIASES.get(token, token)
    if not token or token.isdigit():
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith(("ches", "shes", "xes", "zes", "sses")):
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        return token[:-1]
    return token


def search_terms(value) -> list[str]:
    """Return the normalised, deduplicated words used for matching."""
    terms: list[str] = []
    for part in _fold_search_text(value).split():
        if part in _SEARCH_STOPWORDS:
            continue
        stem = _stem_search_token(part)
        if stem and stem not in terms:
            terms.append(stem)
    return terms


def _search_field_terms(value) -> list[str]:
    return [_stem_search_token(part) for part in _fold_search_text(value).split()]


def _term_hit(term: str, field_terms: list[str]) -> bool:
    return any(
        term == candidate
        # Allow a query word to be a single word inside a compound
        # ("phone" in "smartphone", "shirt" in "tshirt"), but never let a
        # tiny prose token like "an" match by being a substring of a longer
        # query word. This was the source of unrelated matches.
        or (len(term) >= 4 and term in candidate)
        for candidate in field_terms
    )


def _search_score(row, terms: list[str]) -> int:
    """All query terms must hit; name/brand/tag matches outrank prose."""
    fields = [
        (row["name"], 8),
        (row["brand"], 4),
        (row["sku"], 6),
        (row["_tags"], 4),
        (row["_description"], 2),
        (row["_raw_category"], 4),
    ]
    field_terms = [
        (value, weight, _search_field_terms(value))
        for value, weight in fields
    ]
    total = 0
    for term in terms:
        hit = False
        for _, weight, candidates in field_terms:
            if _term_hit(term, candidates):
                total += weight
                hit = True
                break
        if not hit:
            return 0
    name_terms = field_terms[0][2]
    if all(_term_hit(term, name_terms) for term in terms):
        total += 6
    return total


def canonical_category(value) -> str | None:
    """Resolve natural-language category names to store/API slugs."""
    if value is None:
        return None
    raw = str(value).strip().casefold().replace("’", "'")
    if not raw:
        raise ValueError("category must not be empty")
    # Accept the exact top-level slugs before folding (they contain "_").
    if raw in _TOP_LEVEL_CATEGORIES:
        return raw
    key = _fold_search_text(raw)
    if key in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[key]
    # Accept the DummyJSON category names and common formatting variants.
    candidate = re.sub(r"[\s_]+", "-", raw).strip("-")
    candidate = re.sub(r"-+", "-", candidate)
    if candidate in _RAW_CATEGORIES or candidate in _TOP_LEVEL_CATEGORIES:
        return candidate
    # A category filter that the store cannot recognise is better treated as
    # a normal text query than silently returning an empty catalogue.
    return None


def search_products(
    *,
    query: str | None = None,
    category: str | None = None,
    os: str | None = None,
    max_price: float | None = None,
    in_stock: bool | None = None,
    limit: int = 20,
    sort_by: str | None = None,
    sort_order: str | None = None,
    min_rating: float | None = None,
    min_stock: int | None = None,
    db_path: str | Path | None = None,
) -> dict:
    # Parameterised catalogue search. Category may be a top-level slug, a
    # DummyJSON category slug, or ordinary-language phrasing such as
    # "clothing" / "men's tshirts". Text matching is token-based rather than
    # one literal LIKE pattern, so punctuation and plurals do not break it.
    if limit < 1:
        raise ValueError("limit must be >= 1")
    sort_key = (sort_by or "").strip().lower() or None
    if sort_key not in (None, "price", "rating"):
        raise ValueError("sort_by must be 'price' or 'rating'")
    order = (sort_order or "").strip().lower() or None
    if order not in (None, "asc", "desc"):
        raise ValueError("sort_order must be 'asc' or 'desc'")
    if order is None and sort_key is not None:
        order = "asc" if sort_key == "price" else "desc"
    if min_rating is not None and not 0 <= float(min_rating) <= 5:
        raise ValueError("min_rating must be between 0 and 5")
    if min_stock is not None and int(min_stock) < 0:
        raise ValueError("min_stock must be >= 0")

    clauses = ["c.parent_id IS NOT NULL"]
    params: list = []

    query_text: str | None = None
    if query is not None:
        query_text = str(query).strip() or None

    if category is not None:
        raw_category = str(category).strip()
        if not raw_category:
            category = None
        else:
            category = canonical_category(raw_category)
            if category is None:
                # Do not silently return zero just because the caller used an
                # unknown category word; use it as search text instead.
                query_text = f"{query_text} {raw_category}".strip() if query_text else raw_category
            else:
                clauses.append(
                    "(c.slug = ? OR c.slug LIKE ? OR lower(coalesce("
                    "json_extract(p.data_json, '$.category'), '')) = ?)"
                )
                params.extend([category, f"{category}-%", category])

    if max_price is not None:
        if max_price <= 0:
            raise ValueError("max_price must be > 0")
        clauses.append("p.price <= ?")
        params.append(float(max_price))

    if in_stock is True:
        clauses.append("p.stock > 0")
    elif in_stock is False:
        clauses.append("p.stock = 0")

    if os is not None:
        os = os.strip().lower()
        if not os:
            raise ValueError("os must not be empty")
        clauses.append("json_extract(p.attributes, '$.os') = ?")
        params.append(os)

    if min_rating is not None:
        clauses.append("p.rating >= ?")
        params.append(float(min_rating))
    if min_stock is not None:
        clauses.append("p.stock >= ?")
        params.append(int(min_stock))

    where = " AND ".join(clauses)
    sql = (
        "SELECT p.id, p.sku, p.name, p.brand, p.price, p.stock, p.rating, "
        "p.attributes, c.slug AS category_slug, "
        "json_extract(p.data_json, '$.thumbnail') AS thumbnail, "
        "json_extract(p.data_json, '$.availabilityStatus') AS availability_status, "
        "coalesce(json_extract(p.data_json, '$.description'), '') AS _description, "
        "coalesce(json_extract(p.data_json, '$.tags'), '[]') AS _tags, "
        "coalesce(lower(json_extract(p.data_json, '$.category')), '') AS _raw_category "
        "FROM products p "
        "JOIN categories c ON c.id = p.category_id "
        f"WHERE {where} "
    )
    terms = search_terms(query_text) if query_text else []

    conn = _connection(db_path)
    try:
        rows = conn.execute(sql, params).fetchall()
        if terms:
            scored = []
            for row in rows:
                score = _search_score(row, terms)
                if score:
                    scored.append((score, row))
            scored.sort(key=lambda item: (
                -item[0], item[1]["price"], item[1]["name"] or ""
            ))
            rows = [row for _, row in scored]
        else:
            rows = sorted(rows, key=lambda row: (row["price"], row["name"] or ""))

        total_matches = len(rows)
        if sort_key == "price":
            rows = sorted(
                rows,
                key=lambda row: (row["price"], row["name"] or ""),
                reverse=(order == "desc"),
            )
        elif sort_key == "rating":
            rows = sorted(
                rows,
                key=lambda row: (row["rating"], row["name"] or ""),
                reverse=(order == "desc"),
            )

        results = []
        for row in rows[:int(limit)]:
            item = _product_row(row)
            for internal in ("_description", "_tags", "_raw_category"):
                item.pop(internal, None)
            results.append(item)
        return {
            "products": results,
            "total_matches": total_matches,
            "returned": len(results),
            "truncated": total_matches > len(results),
        }
    finally:
        conn.close()


def get_order(
    order_ref: str,
    *,
    db_path: str | Path | None = None,
) -> dict | None:
    # One order_ref -> order header, customer, line items, payment, shipment.
    ref = order_ref.strip()
    if not ref:
        raise ValueError("order_ref must not be empty")

    conn = _connection(db_path)
    try:
        order = conn.execute(
            "SELECT o.*, c.name AS customer_name, c.email AS customer_email, "
            "c.city AS customer_city, c.loyalty_tier AS customer_tier "
            "FROM orders o "
            "JOIN customers c ON c.id = o.customer_id "
            "WHERE o.order_ref = ?",
            (ref,),
        ).fetchone()
        if order is None:
            return None

        items = conn.execute(
            "SELECT i.qty, i.unit_price, p.sku, p.name, p.brand "
            "FROM order_items i "
            "JOIN products p ON p.id = i.product_id "
            "WHERE i.order_id = ? "
            "ORDER BY i.id",
            (order["id"],),
        ).fetchall()

        payment = conn.execute(
            "SELECT method, amount, status, paid_at FROM payments "
            "WHERE order_id = ?",
            (order["id"],),
        ).fetchone()

        shipment = conn.execute(
            "SELECT carrier, tracking, status, shipped_at, delivered_at "
            "FROM shipments WHERE order_id = ?",
            (order["id"],),
        ).fetchone()

        return {
            "order": {
                "order_ref": order["order_ref"],
                "status": order["status"],
                "subtotal": order["subtotal"],
                "shipping_fee": order["shipping_fee"],
                "total": order["total"],
                "placed_at": order["placed_at"],
                "delivered_at": order["delivered_at"],
            },
            "customer": {
                "id": order["customer_id"],
                "name": order["customer_name"],
                "email": order["customer_email"],
                "city": order["customer_city"],
                "loyalty_tier": order["customer_tier"],
            },
            "items": [
                {
                    "sku": row["sku"],
                    "name": row["name"],
                    "brand": row["brand"],
                    "qty": row["qty"],
                    "unit_price": row["unit_price"],
                    "line_total": round(row["qty"] * row["unit_price"], 2),
                }
                for row in items
            ],
            "payment": dict(payment) if payment else None,
            "shipment": dict(shipment) if shipment else None,
        }
    finally:
        conn.close()


def list_orders(
    customer_id: int,
    *,
    status: str | None = None,
    limit: int = 20,
    db_path: str | Path | None = None,
) -> dict:
    if customer_id < 1:
        raise ValueError("customer_id must be >= 1")
    if limit < 1:
        raise ValueError("limit must be >= 1")

    conn = _connection(db_path)
    try:
        customer = conn.execute(
            "SELECT id, name, email, city, loyalty_tier FROM customers WHERE id = ?",
            (int(customer_id),),
        ).fetchone()

        clauses = ["o.customer_id = ?"]
        params: list = [int(customer_id)]

        if status is not None:
            status = status.strip().lower()
            if not status:
                raise ValueError("status must not be empty")
            clauses.append("LOWER(o.status) = ?")
            params.append(status)

        where = " AND ".join(clauses)
        sql = (
            "SELECT o.order_ref, o.status, o.total, o.placed_at, o.delivered_at "
            f"FROM orders o WHERE {where} "
            "ORDER BY o.placed_at DESC "
            "LIMIT ?"
        )
        params.append(int(limit))
        orders = [dict(row) for row in conn.execute(sql, params).fetchall()]

        return {
            "customer": dict(customer) if customer else None,
            "orders": orders,
        }
    finally:
        conn.close()


def list_refunds(
    *,
    customer_id: int | None = None,
    since: str | None = None,
    min_amount: float | None = None,
    limit: int = 50,
    db_path: str | Path | None = None,
) -> list[dict]:
    # Refunds joined to orders; filter by customer and/or date window.
    if limit < 1:
        raise ValueError("limit must be >= 1")
    if customer_id is not None and customer_id < 1:
        raise ValueError("customer_id must be >= 1")
    if min_amount is not None and min_amount < 0:
        raise ValueError("min_amount must be >= 0")

    clauses = ["1 = 1"]
    params: list = []

    if customer_id is not None:
        clauses.append("o.customer_id = ?")
        params.append(int(customer_id))

    if since is not None:
        since = since.strip()
        if not since:
            raise ValueError("since must not be empty")
        clauses.append("r.requested_at >= ?")
        params.append(since)

    if min_amount is not None:
        clauses.append("r.amount >= ?")
        params.append(float(min_amount))

    where = " AND ".join(clauses)
    sql = (
        "SELECT r.id, r.order_id, o.order_ref, r.amount, r.reason, r.status, "
        "r.requested_at, r.resolved_at, o.customer_id, o.total AS order_total "
        "FROM refunds r "
        "JOIN orders o ON o.id = r.order_id "
        f"WHERE {where} "
        "ORDER BY r.requested_at DESC "
        "LIMIT ?"
    )
    params.append(int(limit))

    conn = _connection(db_path)
    try:
        return [dict(row) for row in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()


def get_customer(
    customer_id: int,
    *,
    db_path: str | Path | None = None,
) -> dict | None:
    if customer_id < 1:
        raise ValueError("customer_id must be >= 1")

    conn = _connection(db_path)
    try:
        customer = conn.execute(
            "SELECT id, name, email, city, loyalty_tier, created_at "
            "FROM customers WHERE id = ?",
            (int(customer_id),),
        ).fetchone()
        if customer is None:
            return None

        stats = conn.execute(
            "SELECT COUNT(*) AS order_count, "
            "COALESCE(SUM(total), 0) AS lifetime_spend "
            "FROM orders WHERE customer_id = ?",
            (int(customer_id),),
        ).fetchone()

        return {
            "customer": dict(customer),
            "order_count": int(stats["order_count"]),
            "lifetime_spend": round(float(stats["lifetime_spend"]), 2),
        }
    finally:
        conn.close()


def get_product(
    sku: str,
    *,
    db_path: str | Path | None = None,
) -> dict | None:
    code = sku.strip().upper()
    if not code:
        raise ValueError("sku must not be empty")

    conn = _connection(db_path)
    try:
        row = conn.execute(
            "SELECT p.id, p.sku, p.name, p.brand, p.price, p.stock, p.rating, "
            "p.attributes, p.created_at, c.slug AS category_slug, p.data_json "
            "FROM products p "
            "JOIN categories c ON c.id = p.category_id "
            "WHERE p.sku = ?",
            (code,),
        ).fetchone()
        return _product_row(row) if row else None
    finally:
        conn.close()


def format_context(tool: str, payload) -> str:
    # Turn tool output into a short block the model must ground on.
    if tool == "search_products":
        query_label = ""
        if isinstance(payload, dict):
            query_label = payload.get("query_label") or ""
            rows = payload.get("products")
            if rows is None:
                rows = payload.get("rows") or []
            total_matches = payload.get("total_matches", len(rows))
            returned = payload.get("returned", len(rows))
        else:
            rows = payload
            total_matches = len(rows)
            returned = len(rows)
        if not rows:
            return (
                "[store.search_products]\n"
                f"(no matching products; total_matches={total_matches})\n"
            )
        lines = ["[store.search_products]"]
        if query_label:
            lines.append(f"query: {query_label}")
        lines.extend([
            f"showing {returned} of {total_matches} matching product(s):",
            "",
        ])
        for row in rows:
            attrs = row.get("attributes") or {}
            os_note = f", {attrs['os']}" if attrs.get("os") else ""
            availability = ""
            if row.get("availability_status"):
                availability = f", {row['availability_status']}"
            lines.append(
                f"- {row['name']} ({row['sku']}): "
                f"${row['price']:.2f}, {row['stock']} in stock{os_note}, "
                f"rating {row['rating']:.2f}{availability}"
            )
        return "\n".join(lines) + "\n"

    if tool == "get_product":
        if payload is None:
            return "[store.get_product]\n(product not found)\n"
        row = payload
        attrs = row.get("attributes") or {}
        lines = [
            "[store.get_product]",
            f"{row['name']} ({row['sku']})",
            f"${row['price']:.2f}, {row['stock']} in stock, brand {row['brand']}, "
            f"rating {row['rating']:.2f}",
        ]
        if row.get("description"):
            lines.append(f"description: {row['description']}")
        if row.get("category"):
            lines.append(f"category: {row['category']}")
        elif row.get("category_slug"):
            lines.append(f"category: {row['category_slug']}")
        if row.get("discountPercentage"):
            lines.append(f"discount: {row['discountPercentage']}%")
        if row.get("availabilityStatus"):
            lines.append(f"availability: {row['availabilityStatus']}")
        if row.get("tags"):
            lines.append("tags: " + ", ".join(str(tag) for tag in row["tags"]))
        if row.get("warrantyInformation"):
            lines.append(f"warranty: {row['warrantyInformation']}")
        if row.get("shippingInformation"):
            lines.append(f"shipping: {row['shippingInformation']}")
        if row.get("returnPolicy"):
            lines.append(f"return policy: {row['returnPolicy']}")
        if row.get("minimumOrderQuantity") is not None:
            lines.append(f"minimum order quantity: {row['minimumOrderQuantity']}")
        if attrs.get("os"):
            lines.append(f"platform: {attrs['os']}")
        if row.get("weight") is not None:
            lines.append(f"weight: {row['weight']}")
        if row.get("dimensions"):
            dimensions = row["dimensions"]
            if isinstance(dimensions, dict):
                dimensions = ", ".join(
                    f"{key} {value}" for key, value in dimensions.items()
                )
            lines.append(f"dimensions: {dimensions}")
        if row.get("reviews"):
            lines.append(f"reviews ({len(row['reviews'])}):")
            for review in row["reviews"]:
                lines.append(
                    f"- {review.get('rating')}/5 "
                    f"{review.get('comment', '')} — "
                    f"{review.get('reviewerName', '')} "
                    f"({str(review.get('date', ''))[:10]})"
                )
        if row.get("thumbnail"):
            lines.append(f"thumbnail: {row['thumbnail']}")
        if row.get("images"):
            lines.append("images: " + ", ".join(str(url) for url in row["images"]))
        if row.get("meta"):
            meta = row["meta"]
            if isinstance(meta, dict):
                if meta.get("barcode"):
                    lines.append(f"barcode: {meta['barcode']}")
                if meta.get("createdAt"):
                    lines.append(f"source created: {meta['createdAt']}")
                if meta.get("updatedAt"):
                    lines.append(f"source updated: {meta['updatedAt']}")
                if meta.get("qrCode"):
                    lines.append(f"qr code: {meta['qrCode']}")
        return "\n".join(lines) + "\n"

    if tool == "get_customer":
        if payload is None:
            return "[store.get_customer]\n(customer not found)\n"
        customer = payload["customer"]
        lines = [
            "[store.get_customer]",
            f"{customer['name']} (customer id {customer['id']})",
            f"{customer['email']}, {customer['city']}, {customer['loyalty_tier']} tier",
            f"member since {format_store_datetime(customer['created_at'])}",
            f"orders on file: {payload['order_count']}, "
            f"lifetime spend ${payload['lifetime_spend']:.2f}",
        ]
        return "\n".join(lines) + "\n"

    if tool == "get_order":
        if payload is None:
            return "[store.get_order]\n(order not found)\n"
        order = payload["order"]
        lines = [
            "[store.get_order]",
            f"order {order['order_ref']}: {order['status']}, "
            f"total ${order['total']:.2f}, "
            f"placed {format_store_datetime(order['placed_at'])}",
            f"customer: {payload['customer']['name']} "
            f"({payload['customer']['city']}, {payload['customer']['loyalty_tier']})",
            "",
            "items:",
        ]
        for item in payload["items"]:
            lines.append(
                f"- {item['qty']} x {item['name']} "
                f"@ ${item['unit_price']:.2f}"
            )
        if payload.get("payment"):
            pay = payload["payment"]
            lines.append(
                f"\npayment: {pay['method']} {pay['status']} "
                f"${pay['amount']:.2f} "
                f"on {format_store_datetime(pay['paid_at'])}"
            )
        if payload.get("shipment"):
            ship = payload["shipment"]
            lines.append(
                f"shipment: {ship['carrier']} {ship['tracking']} "
                f"({ship['status']})"
            )
        return "\n".join(lines) + "\n"

    if tool == "list_orders":
        if not isinstance(payload, dict):
            raise TypeError("list_orders payload must be a dict")
        customer = payload.get("customer")
        rows = payload.get("orders") or []
        lines = ["[store.list_orders]"]
        if customer is None:
            lines.append(f"(no customer with id {payload.get('customer_id', '?')})")
            return "\n".join(lines) + "\n"
        lines.append(
            f"customer {customer['id']}: {customer['name']} "
            f"({customer['city']}, {customer['loyalty_tier']})"
        )
        lines.append(f"{len(rows)} order(s):")
        if not rows:
            lines.append("(none)")
        else:
            lines.append("")
            for row in rows:
                lines.append(
                    f"- {row['order_ref']}: {row['status']}, "
                    f"${row['total']:.2f}, "
                    f"placed {format_store_datetime(row['placed_at'])}"
                )
        return "\n".join(lines) + "\n"

    if tool == "list_refunds":
        header_lines: list[str] = []
        if isinstance(payload, dict):
            rows = payload.get("rows", [])
            header_lines = list(payload.get("header_lines") or [])
        else:
            rows = payload

        lines = ["[store.list_refunds]"]
        for note in header_lines:
            lines.append(note)
        if not rows:
            lines.append("(no matching refunds)")
            return "\n".join(lines) + "\n"
        lines.append(f"{len(rows)} refund(s) in this result set:")
        lines.append("")
        for row in rows:
            lines.append(
                f"- {row['order_ref']}: ${row['amount']:.2f} "
                f"{row['status']} ({row['reason']}) "
                f"requested {format_store_datetime(row['requested_at'])}"
            )
        return "\n".join(lines) + "\n"

    raise ValueError(f"unknown tool {tool!r}")


def _product_row(row: sqlite3.Row) -> dict:
    data = dict(row)
    raw_json = data.pop("data_json", None)
    if raw_json:
        try:
            raw = json.loads(raw_json)
        except json.JSONDecodeError:
            raw = {}
        if isinstance(raw, dict):
            # Return every stored API field at the top level, then overlay the
            # normalized store columns used by the tools.
            data = {**raw, **data}
            data["name"] = data.get("name") or raw.get("title")
            data["title"] = raw.get("title", data.get("name"))
    raw = data.get("attributes") or "{}"
    try:
        data["attributes"] = json.loads(raw)
    except json.JSONDecodeError:
        data["attributes"] = {}
    return data
