"""Import the archived pre-DummyJSON product catalog into the active store.

The archived catalog contributes products, its two-level category taxonomy
and its reviews. Its transaction history is deliberately not merged:
the active customers/orders/refunds already form a coherent dataset and the
archived order references overlap active ones.

Categories are merged into the active taxonomy by display name; genuinely
new archived categories are appended. There is no separate legacy namespace.
Archived products use IDs 1001-1400. Images are representative reuse from the
current DummyJSON catalog because the archived rows had no image fields.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEGACY_SNAPSHOT = ROOT / "data" / "sources" / "legacy-catalog.json"
LEGACY_PRODUCT_ID_BASE = 1000

# Map each legacy top-level group to the closest current top-level group for
# representative image reuse. The legacy product names themselves are never
# changed. Any group omitted here falls back to all current images.
LEGACY_IMAGE_GROUP = {
    "electronics": "mobiles",
    "mobiles": "mobiles",
    "laptops": "laptops",
    "audio": "mobiles",
    "gaming": "laptops",
    "appliances": "home_kitchen",
    "fashion": "fashion",
    "footwear": "footwear",
    "beauty": "beauty",
    "grocery": "grocery",
    "home_kitchen": "home_kitchen",
    "furniture": "furniture",
    "books_media": "home_kitchen",
    "sports_outdoors": "sports_outdoors",
    "toys_games": "sports_outdoors",
    "baby": "beauty",
    "health": "beauty",
    "automotive": "automotive",
    "office": "home_kitchen",
    "pet_supplies": "home_kitchen",
    "garden": "sports_outdoors",
    "jewelry": "jewelry",
    "luggage": "fashion",
    "tools": "home_kitchen",
}


def load_snapshot(path: str | Path = LEGACY_SNAPSHOT) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("categories", "products", "reviews"):
        if not isinstance(payload.get(key), list):
            raise ValueError(f"legacy snapshot has no {key} list")
    if len(payload["categories"]) != 216:
        raise ValueError("legacy snapshot should contain 216 categories")
    if len(payload["products"]) != 400:
        raise ValueError("legacy snapshot should contain 400 products")
    return payload


def _availability(stock: int) -> str:
    if stock <= 0:
        return "Out of Stock"
    if stock < 10:
        return "Low Stock"
    return "In Stock"


def _warranty(value) -> str | None:
    if value is None:
        return None
    try:
        months = float(value)
    except (TypeError, ValueError):
        return None
    if months <= 0:
        return "No warranty"
    if months == int(months):
        months = int(months)
    return f"{months} month{'s' if months != 1 else ''} warranty"


def _review_comment(review: dict) -> str:
    title = str(review.get("title") or "").strip()
    body = str(review.get("body") or "").strip()
    if title and body:
        return f"{title} — {body}"
    return title or body


def _current_image_pools(conn: sqlite3.Connection) -> tuple[dict[str, list[str]], list[str]]:
    """Collect representative images from current DummyJSON products."""
    rows = conn.execute(
        "SELECT p.data_json, top.slug AS top_slug "
        "FROM products p "
        "JOIN categories c ON c.id = p.category_id "
        "LEFT JOIN categories top ON top.id = c.parent_id "
    ).fetchall()
    grouped: dict[str, set[str]] = {}
    all_urls: set[str] = set()
    for row in rows:
        raw = json.loads(row["data_json"])
        urls = []
        if raw.get("thumbnail"):
            urls.append(str(raw["thumbnail"]))
        urls.extend(str(item) for item in (raw.get("images") or []) if item)
        top = row["top_slug"]
        if not top:
            continue
        cleaned = [url for url in urls if url]
        if not cleaned:
            continue
        all_urls.update(cleaned)
        grouped.setdefault(str(top), set()).update(cleaned)
    return {key: sorted(value) for key, value in grouped.items()}, sorted(all_urls)


def _legacy_top_level(category_id: int, categories: dict[int, dict]) -> dict:
    category = categories[category_id]
    current = category
    while current.get("parent_id") is not None:
        current = categories[current["parent_id"]]
    return current


def import_legacy(conn: sqlite3.Connection, *, snapshot_path: str | Path = LEGACY_SNAPSHOT) -> dict:
    """Append legacy categories, products and reviews to a built store.

    The caller owns the transaction/commit. The active transaction history
    is left untouched.
    """
    payload = load_snapshot(snapshot_path)
    conn.row_factory = sqlite3.Row
    categories = {int(item["id"]): item for item in payload["categories"]}
    old_products = payload["products"]
    old_reviews = payload["reviews"]

    existing = conn.execute(
        "SELECT COUNT(*) FROM products WHERE id BETWEEN 1001 AND 1400"
    ).fetchone()[0]
    if existing:
        raise RuntimeError(f"archived products already imported: {existing}")

    next_category_id = conn.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM categories").fetchone()[0]
    category_map: dict[int, int] = {}
    current_categories = list(conn.execute(
        "SELECT id, name, slug, parent_id FROM categories"
    ))
    top_by_name = {
        row["name"].strip().casefold(): row["id"]
        for row in current_categories if row["parent_id"] is None
    }
    leaf_by_name = {
        row["name"].strip().casefold(): row["id"]
        for row in current_categories if row["parent_id"] is not None
    }
    used_slugs = {row["slug"] for row in current_categories}

    def unique_slug(base: str) -> str:
        candidate = base
        counter = 2
        while candidate in used_slugs:
            candidate = f"{base}-{counter}"
            counter += 1
        used_slugs.add(candidate)
        return candidate

    def slug_part(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "-", text.casefold()).strip("-") or "category"

    # Parents first, then children; the archived tree is exactly two levels.
    for category in payload["categories"]:
        if category["parent_id"] is not None:
            continue
        old_id = int(category["id"])
        name_key = str(category["name"]).strip().casefold()
        if name_key in top_by_name:
            category_map[old_id] = top_by_name[name_key]
            continue
        new_id = next_category_id
        next_category_id += 1
        new_slug = unique_slug(str(category["slug"]))
        conn.execute(
            "INSERT INTO categories (id, name, slug, parent_id) VALUES (?,?,?,?)",
            (new_id, category["name"], new_slug, None),
        )
        category_map[old_id] = new_id
        top_by_name[name_key] = new_id

    for category in payload["categories"]:
        if category["parent_id"] is None:
            continue
        old_id = int(category["id"])
        name_key = str(category["name"]).strip().casefold()
        if name_key in leaf_by_name:
            category_map[old_id] = leaf_by_name[name_key]
            continue
        parent = category_map.get(category["parent_id"])
        if parent is None:
            raise ValueError(f"legacy category {category['name']} has no mapped parent")
        base_slug = str(category["slug"])
        if base_slug in used_slugs:
            parent_slug = conn.execute(
                "SELECT slug FROM categories WHERE id = ?", (parent,)
            ).fetchone()[0]
            simple = str(category["name"]).split(" / ")[-1]
            base_slug = f"{parent_slug}-{slug_part(simple)}"
        new_slug = unique_slug(base_slug)
        new_id = next_category_id
        next_category_id += 1
        conn.execute(
            "INSERT INTO categories (id, name, slug, parent_id) VALUES (?,?,?,?)",
            (new_id, category["name"], new_slug, parent),
        )
        category_map[old_id] = new_id
        leaf_by_name[name_key] = new_id

    category_info = {
        row["id"]: row for row in conn.execute(
            "SELECT id, name, slug FROM categories"
        )
    }

    pools, all_images = _current_image_pools(conn)
    if not all_images:
        raise RuntimeError("no current images available for legacy reuse")

    reviews_by_product: dict[int, list[dict]] = {}
    for review in old_reviews:
        reviews_by_product.setdefault(int(review["product_id"]), []).append(review)

    review_id = conn.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM reviews").fetchone()[0]
    review_rows = []
    product_rows = []

    for old in old_products:
        old_id = int(old["id"])
        new_id = LEGACY_PRODUCT_ID_BASE + old_id
        category_id = int(old["category_id"])
        new_category_id = category_map[category_id]
        category = categories[category_id]
        merged_category = category_info[new_category_id]
        top = _legacy_top_level(category_id, categories)
        attributes = {}
        try:
            parsed = json.loads(old.get("attributes") or "{}")
            if isinstance(parsed, dict):
                attributes = parsed
        except (TypeError, json.JSONDecodeError):
            pass

        top_slug = str(top.get("slug") or "")
        group = LEGACY_IMAGE_GROUP.get(top_slug)
        pool = pools.get(group or "", []) or all_images
        start = (old_id * 7) % len(pool)
        images = [pool[(start + offset) % len(pool)] for offset in range(min(4, len(pool)))]
        # Keep the list deterministic and free of duplicates if the pool is small.
        images = list(dict.fromkeys(images))
        thumbnail = images[0]
        path_parts = [part.strip() for part in str(category["name"]).split(" / ") if part.strip()]
        tags = sorted({part.lower() for part in path_parts} | {str(top_slug)})

        mapped_reviews = []
        for review in sorted(reviews_by_product.get(old_id, []), key=lambda item: int(item["id"])):
            comment = _review_comment(review)
            mapped = {
                "rating": int(review["rating"]),
                "comment": comment,
                "date": str(review["created_at"]),
                "reviewerName": str(review.get("reviewer_name") or ""),
                "reviewerEmail": str(review.get("reviewer_email") or ""),
            }
            mapped_reviews.append(mapped)
            review_rows.append((
                review_id,
                new_id,
                int(review["rating"]),
                comment,
                str(review["created_at"]),
                str(review.get("reviewer_name") or ""),
                str(review.get("reviewer_email") or ""),
            ))
            review_id += 1

        description = (
            f"{old['name']} is a product from {merged_category['name']}. "
            f"Brand: {old['brand']}."
        )
        data = {
            "id": new_id,
            "title": old["name"],
            "description": description,
            "category": merged_category["slug"],
            "category_name": merged_category["name"],
            "price": float(old["price"]),
            "discountPercentage": 0,
            "rating": float(old["rating"]),
            "stock": int(old["stock"]),
            "tags": tags,
            "brand": old["brand"],
            "sku": old["sku"],
            "weight": None,
            "dimensions": None,
            "warrantyInformation": _warranty(attributes.get("warranty_months")),
            "shippingInformation": None,
            "availabilityStatus": _availability(int(old["stock"])),
            "reviews": mapped_reviews,
            "returnPolicy": None,
            "minimumOrderQuantity": None,
            "meta": {
                "createdAt": old.get("created_at"),
                "updatedAt": old.get("created_at"),
            },
            "thumbnail": thumbnail,
            "images": images,
        }
        product_rows.append((
            new_id,
            str(old["sku"]).strip().upper(),
            str(old["name"]),
            new_category_id,
            str(old.get("brand") or "").strip() or "Unbranded",
            float(old["price"]),
            int(old["stock"]),
            float(old["rating"]),
            json.dumps(attributes, ensure_ascii=False, separators=(",", ":")),
            str(old["created_at"]),
            json.dumps(data, ensure_ascii=False, separators=(",", ":")),
        ))

    conn.executemany(
        "INSERT INTO products "
        "(id, sku, name, category_id, brand, price, stock, rating, "
        " attributes, created_at, data_json) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        product_rows,
    )
    if review_rows:
        conn.executemany("INSERT INTO reviews VALUES (?,?,?,?,?,?,?)", review_rows)

    return {
        "categories": len(category_map),
        "products": len(product_rows),
        "reviews": len(review_rows),
    }


def migrate(path: str | Path = ROOT / "data" / "store.db", *, snapshot_path: str | Path = LEGACY_SNAPSHOT) -> dict:
    """Import the archived catalog into an existing DB without a namespace."""
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        result = import_legacy(conn, snapshot_path=snapshot_path)
        conn.commit()
        return result
    finally:
        conn.close()


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Import archived legacy products/categories/reviews")
    parser.add_argument("--db", default=str(ROOT / "data" / "store.db"))
    parser.add_argument("--snapshot", default=str(LEGACY_SNAPSHOT))
    args = parser.parse_args(argv)
    result = migrate(args.db, snapshot_path=args.snapshot)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
