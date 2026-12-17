from __future__ import annotations

import json
import random
import re
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

NOW = datetime(2026, 11, 21, 12, 0, 0)
SEED = 7

PRODUCTS_SNAPSHOT = (
    Path(__file__).resolve().parents[2] / "data" / "sources" / "dummyjson-products.json"
)
CATEGORIES_SNAPSHOT = (
    Path(__file__).resolve().parents[2] / "data" / "sources" / "dummyjson-categories.json"
)
SCHEMA_PATH = Path(__file__).parent / "schema.sql"

EXPECTED_PRODUCTS = 194

# DummyJSON category -> the store's broad top-level category. The leaves keep
# the top-level slug prefix so `search_products(category=...)` continues to
# work. The original DummyJSON category is also stored in `data_json` and can
# be used as a search alias.
TOP_GROUPS = [
    ("beauty", "Beauty & Personal Care", ["beauty", "fragrances", "skin-care"]),
    ("fashion", "Fashion", [
        "tops", "mens-shirts", "womens-dresses", "mens-watches",
        "womens-watches", "sunglasses", "womens-bags",
    ]),
    ("footwear", "Footwear", ["mens-shoes", "womens-shoes"]),
    ("mobiles", "Mobiles & Accessories", ["smartphones", "mobile-accessories", "tablets"]),
    ("laptops", "Computers & Laptops", ["laptops"]),
    ("sports_outdoors", "Sports & Outdoors", ["sports-accessories"]),
    ("furniture", "Furniture", ["furniture"]),
    ("home_kitchen", "Home & Kitchen", ["kitchen-accessories", "home-decoration"]),
    ("grocery", "Grocery", ["groceries"]),
    ("automotive", "Automotive", ["motorcycle", "vehicle"]),
    ("jewelry", "Jewellery", ["womens-jewellery"]),
]

# Every table must carry at least this many rows.
MIN_ROWS = {
    "categories": 30,
    "products": EXPECTED_PRODUCTS,
    "customers": 200,
    "orders": 200,
    "order_items": 200,
    "payments": 200,
    "shipments": 200,
    "refunds": 200,
    "reviews": 200,
}

STATUS_MIX = [("delivered", 58), ("shipped", 15), ("processing", 10),
              ("cancelled", 8), ("returned", 9)]
REFUND_REASONS = ["damaged on arrival", "wrong item shipped", "not as described",
                  "changed mind", "late delivery", "duplicate order",
                  "size did not fit"]
CARRIERS = ["BlueDart", "Delhivery", "Ekart", "XpressBees", "DTDC"]
PAY_METHODS = ["card", "upi", "netbanking", "cod", "wallet"]
FIRST_NAMES = ["Aarav", "Diya", "Kabir", "Meera", "Rohan", "Sara", "Vivaan",
               "Ananya", "Ishaan", "Priya", "Arjun", "Nisha", "Karan", "Tara",
               "Dev", "Riya", "Aditya", "Kavya", "Rahul", "Sneha"]
LAST_NAMES = ["Sharma", "Patel", "Iyer", "Khan", "Reddy", "Mehta", "Nair",
              "Gupta", "Bose", "Kulkarni", "Chen", "Dias", "Singh", "Rao"]
CITIES = ["Mumbai", "Bengaluru", "Delhi", "Hyderabad", "Chennai", "Pune",
          "Kolkata", "Ahmedabad", "Jaipur", "Kochi", "Indore", "Chandigarh"]
TIERS = ["bronze", "silver", "gold", "platinum"]


def _iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%S")


def _api_datetime(value: str | None) -> str | None:
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    if moment.tzinfo is not None:
        moment = moment.replace(tzinfo=None)
    return _iso(moment)


def _pick_status(rng: random.Random) -> str:
    roll = rng.random() * 100
    upto = 0.0
    for name, share in STATUS_MIX:
        upto += share
        if roll <= upto:
            return name
    return STATUS_MIX[-1][0]


def _warranty_months(value: str | None) -> float | None:
    text = str(value or "").lower()
    if "no warranty" in text:
        return 0
    if "lifetime" in text:
        return None
    match = re.search(r"(\d+)\s*(year|month|week)", text)
    if not match:
        return None
    amount = int(match.group(1))
    unit = match.group(2)
    if unit == "year":
        return amount * 12
    if unit == "week":
        return round(amount / 4, 2)
    return amount


def _derive_os(raw: dict) -> str | None:
    category = raw.get("category")
    brand = str(raw.get("brand") or "").lower()
    if category == "smartphones" or category == "tablets":
        return "ios" if brand == "apple" else "android"
    if category == "laptops":
        return "macos" if brand == "apple" else "windows"
    return None


def _load_snapshot() -> tuple[list[dict], dict[str, str]]:
    payload = json.loads(PRODUCTS_SNAPSHOT.read_text(encoding="utf-8"))
    products = payload.get("products")
    if not isinstance(products, list):
        raise ValueError(f"{PRODUCTS_SNAPSHOT} has no products list")
    products = sorted(products, key=lambda item: int(item["id"]))

    categories_payload = json.loads(
        CATEGORIES_SNAPSHOT.read_text(encoding="utf-8")
    )
    category_names = {
        item["slug"]: item["name"]
        for item in categories_payload
        if isinstance(item, dict) and "slug" in item
    }
    return products, category_names


def build(path: str | Path, *, seed: int = SEED, now: datetime = NOW) -> dict:
    """Build the DummyJSON-backed store with synthetic transaction history."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()

    products, category_names = _load_snapshot()
    if len(products) != EXPECTED_PRODUCTS:
        raise ValueError(
            f"expected {EXPECTED_PRODUCTS} products in snapshot, found {len(products)}"
        )
    known_categories = {slug for _, _, slugs in TOP_GROUPS for slug in slugs}
    missing_mapping = {
        str(product.get("category"))
        for product in products
        if product.get("category") not in known_categories
    }
    if missing_mapping:
        raise ValueError(
            "DummyJSON categories need mapping: " + ", ".join(sorted(missing_mapping))
        )

    rng = random.Random(seed)
    conn = sqlite3.connect(str(target))
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))

    # --- categories: 11 broad parents + 24 DummyJSON leaves ---------------
    category_rows = []
    leaf_ids: dict[str, int] = {}
    top_slug_for_category: dict[str, str] = {}
    cat_id = 1
    for top_slug, top_label, child_slugs in TOP_GROUPS:
        parent_id = cat_id
        category_rows.append((cat_id, top_label, top_slug, None))
        cat_id += 1
        for raw_slug in child_slugs:
            label = category_names.get(
                raw_slug, raw_slug.replace("-", " ").title()
            )
            leaf_id = cat_id
            category_rows.append((
                leaf_id,
                f"{top_label} / {label}",
                f"{top_slug}-{leaf_id}",
                parent_id,
            ))
            leaf_ids[raw_slug] = leaf_id
            top_slug_for_category[raw_slug] = top_slug
            cat_id += 1
    conn.executemany("INSERT INTO categories VALUES (?,?,?,?)", category_rows)

    # --- products: exactly the DummyJSON snapshot -------------------------
    product_rows = []
    product_meta = []
    for raw in products:
        product_id = int(raw["id"])
        raw_category = str(raw["category"])
        leaf_id = leaf_ids[raw_category]
        attributes: dict = {}
        os_value = _derive_os(raw)
        if os_value:
            attributes["os"] = os_value
        warranty = _warranty_months(raw.get("warrantyInformation"))
        if warranty is not None:
            attributes["warranty_months"] = warranty
        created = _api_datetime((raw.get("meta") or {}).get("createdAt")) or _iso(now)
        data_json = json.dumps(raw, ensure_ascii=False, separators=(",", ":"))
        product_rows.append((
            product_id,
            str(raw["sku"]).strip().upper(),
            str(raw["title"]),
            leaf_id,
            str(raw.get("brand") or "").strip() or "Unbranded",
            float(raw["price"]),
            int(raw["stock"]),
            float(raw["rating"]),
            json.dumps(attributes, ensure_ascii=False, separators=(",", ":")),
            created,
            data_json,
        ))
        product_meta.append((product_id, float(raw["price"])))
    conn.executemany(
        "INSERT INTO products "
        "(id, sku, name, category_id, brand, price, stock, rating, "
        " attributes, created_at, data_json) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        product_rows,
    )

    # --- customers: 300 ---------------------------------------------------
    customer_rows = []
    for customer_id in range(1, 301):
        first = rng.choice(FIRST_NAMES)
        last = rng.choice(LAST_NAMES)
        customer_rows.append((
            customer_id,
            f"{first} {last}",
            f"{first.lower()}.{last.lower()}{customer_id}@example.com",
            rng.choice(CITIES),
            rng.choice(TIERS),
            _iso(now - timedelta(days=rng.randint(60, 1000))),
        ))
    conn.executemany("INSERT INTO customers VALUES (?,?,?,?,?,?)", customer_rows)

    # --- orders, items, payments, shipments -------------------------------
    order_rows, item_rows, payment_rows, shipment_rows = [], [], [], []
    order_totals = {}
    item_id = 1
    payment_id = 1
    shipment_id = 1
    start = now - timedelta(days=540)

    for order_id in range(1, 801):
        customer_id = rng.randint(1, 300)
        placed = start + timedelta(
            days=rng.randint(0, 539), hours=rng.randint(0, 23),
            minutes=rng.randint(0, 59))
        status = _pick_status(rng)

        lines = rng.randint(1, 4)
        subtotal = 0.0
        for _ in range(lines):
            product_id, price = product_meta[rng.randrange(len(product_meta))]
            qty = rng.randint(1, 3)
            unit_price = round(price * rng.choice([1.0, 1.0, 0.9, 0.85]), 2)
            subtotal += qty * unit_price
            item_rows.append((item_id, order_id, product_id, qty, unit_price))
            item_id += 1

        subtotal = round(subtotal, 2)
        shipping = 0.0 if subtotal >= 500 else 49.0
        total = round(subtotal + shipping, 2)
        order_totals[order_id] = total

        delivered_at = None
        if status in ("delivered", "returned"):
            delivered_at = _iso(placed + timedelta(days=rng.randint(2, 9)))
        order_rows.append((order_id, f"ORD-{40000 + order_id}", customer_id,
                           status, subtotal, shipping, total, _iso(placed),
                           delivered_at))

        payment_rows.append((
            payment_id, order_id, rng.choice(PAY_METHODS), total,
            "refunded" if status == "returned" else "captured",
            _iso(placed + timedelta(minutes=rng.randint(1, 90))),
        ))
        payment_id += 1

        if status in ("shipped", "delivered", "returned"):
            shipped = placed + timedelta(days=rng.randint(1, 4))
            shipment_rows.append((
                shipment_id, order_id, rng.choice(CARRIERS),
                f"TRK{100000 + shipment_id}", status,
                _iso(shipped),
                _iso(shipped + timedelta(days=3)) if status != "shipped" else None,
            ))
            shipment_id += 1

    conn.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?)", order_rows)
    conn.executemany("INSERT INTO order_items VALUES (?,?,?,?,?)", item_rows)
    conn.executemany("INSERT INTO payments VALUES (?,?,?,?,?,?)", payment_rows)
    conn.executemany("INSERT INTO shipments VALUES (?,?,?,?,?,?,?)", shipment_rows)

    # --- refunds: 250 against delivered or returned orders ----------------
    eligible = [row for row in order_rows if row[3] in ("delivered", "returned")]
    refund_rows = []
    for refund_id in range(1, 251):
        order = eligible[rng.randrange(len(eligible))]
        total = order_totals[order[0]]
        amount = round(total * rng.choice([1.0, 1.0, 0.5, 0.25]), 2)
        requested = datetime.strptime(order[7], "%Y-%m-%dT%H:%M:%S") \
            + timedelta(days=rng.randint(1, 30))
        resolved = None
        status = rng.choice(["approved", "approved", "pending", "rejected"])
        if status != "pending":
            resolved = _iso(requested + timedelta(days=rng.randint(1, 12)))
        refund_rows.append((refund_id, order[0], amount,
                            rng.choice(REFUND_REASONS), status,
                            _iso(requested), resolved))
    conn.executemany("INSERT INTO refunds VALUES (?,?,?,?,?,?,?)", refund_rows)

    # --- reviews: the exact DummyJSON reviews ------------------------------
    review_rows = []
    review_id = 1
    for raw in products:
        for review in raw.get("reviews") or []:
            review_rows.append((
                review_id,
                int(raw["id"]),
                int(review["rating"]),
                str(review.get("comment") or ""),
                _api_datetime(review.get("date")) or _iso(now),
                str(review.get("reviewerName") or ""),
                str(review.get("reviewerEmail") or ""),
            ))
            review_id += 1
    conn.executemany("INSERT INTO reviews VALUES (?,?,?,?,?,?,?)", review_rows)

    # --- legacy catalog: archived 400 products + complete 216-category tree --
    # Its order/customer/refund history is intentionally not merged.
    from studio.store.legacy_import import import_legacy

    import_legacy(conn)

    conn.commit()
    conn.close()
    return row_counts(target)


def connect(path: str | Path) -> sqlite3.Connection:
    # Read-only connections for everything downstream of the build.
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row
    return conn


def row_counts(path: str | Path = "data/store.db") -> dict:
    conn = sqlite3.connect(str(path))
    try:
        return {
            table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in MIN_ROWS
        }
    finally:
        conn.close()


def verify(path: str | Path = "data/store.db") -> list:
    # Every invariant the rest of the project relies on.
    problems = []
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        for table, minimum in MIN_ROWS.items():
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            if count < minimum:
                problems.append(f"{table}: {count} rows, need >= {minimum}")

        orphans = conn.execute("PRAGMA foreign_key_check").fetchall()
        if orphans:
            problems.append(f"{len(orphans)} foreign key violations")

        bad_json = conn.execute(
            "SELECT COUNT(*) FROM products "
            "WHERE data_json IS NULL OR json_valid(data_json) = 0"
        ).fetchone()[0]
        if bad_json:
            problems.append(f"{bad_json} products without a valid data_json")

        missing_items = conn.execute(
            "SELECT COUNT(*) FROM orders o WHERE NOT EXISTS "
            "(SELECT 1 FROM order_items i WHERE i.order_id = o.id)"
        ).fetchone()[0]
        if missing_items:
            problems.append(f"{missing_items} orders without items")

        missing_payments = conn.execute(
            "SELECT COUNT(*) FROM orders o WHERE NOT EXISTS "
            "(SELECT 1 FROM payments p WHERE p.order_id = o.id)"
        ).fetchone()[0]
        if missing_payments:
            problems.append(f"{missing_payments} orders without a payment")

        bad_total = conn.execute(
            "SELECT COUNT(*) FROM orders o WHERE ABS(o.total - "
            "(o.subtotal + o.shipping_fee)) > 0.011"
        ).fetchone()[0]
        if bad_total:
            problems.append(f"{bad_total} orders whose total != subtotal + shipping")

        drift = conn.execute(
            "SELECT COUNT(*) FROM (SELECT o.id, o.subtotal, "
            "SUM(i.qty * i.unit_price) AS calc FROM orders o "
            "JOIN order_items i ON i.order_id = o.id GROUP BY o.id) "
            "WHERE ABS(subtotal - calc) > 0.011"
        ).fetchone()[0]
        if drift:
            problems.append(f"{drift} orders whose subtotal disagrees with items")

        over = conn.execute(
            "SELECT COUNT(*) FROM refunds r JOIN orders o ON o.id = r.order_id "
            "WHERE r.amount > o.total + 0.011"
        ).fetchone()[0]
        if over:
            problems.append(f"{over} refunds larger than their order")

        bad_refund_status = conn.execute(
            "SELECT COUNT(*) FROM refunds r JOIN orders o ON o.id = r.order_id "
            "WHERE o.status NOT IN ('delivered','returned')"
        ).fetchone()[0]
        if bad_refund_status:
            problems.append(f"{bad_refund_status} refunds on undelivered orders")

        missing_shipment = conn.execute(
            "SELECT COUNT(*) FROM orders o WHERE o.status IN "
            "('delivered','shipped','returned') AND NOT EXISTS "
            "(SELECT 1 FROM shipments s WHERE s.order_id = o.id)"
        ).fetchone()[0]
        if missing_shipment:
            problems.append(f"{missing_shipment} shipped orders without a shipment")

        bad_stock = conn.execute(
            "SELECT COUNT(*) FROM products WHERE stock < 0"
        ).fetchone()[0]
        if bad_stock:
            problems.append(f"{bad_stock} products with negative stock")

        legacy_products = conn.execute(
            "SELECT COUNT(*) FROM products WHERE id BETWEEN 1001 AND 1400"
        ).fetchone()[0]
        if legacy_products != 400:
            problems.append(f"legacy products: {legacy_products}, expected 400")
    finally:
        conn.close()

    return problems


def verify_snapshot(path: str | Path = "data/store.db") -> list:
    """Check that every DummyJSON field was preserved in products.data_json."""
    products, _ = _load_snapshot()
    problems = []
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        all_rows = {
            int(row["id"]): row
            for row in conn.execute(
                "SELECT id, sku, name, data_json FROM products"
            )
        }
        expected_ids = {int(raw["id"]) for raw in products}
        rows = {
            product_id: row
            for product_id, row in all_rows.items()
            if product_id in expected_ids
        }
        if len(rows) != len(products):
            problems.append(
                f"products in db: {len(rows)}, snapshot: {len(products)}"
            )
        for raw in products:
            product_id = int(raw["id"])
            row = rows.get(product_id)
            if row is None:
                problems.append(f"missing product {product_id}")
                continue
            try:
                stored = json.loads(row["data_json"])
            except (TypeError, json.JSONDecodeError):
                problems.append(f"product {product_id}: invalid data_json")
                continue
            if stored != raw:
                problems.append(f"product {product_id}: data_json differs from API")
            if row["sku"] != raw.get("sku"):
                problems.append(f"product {product_id}: sku differs")
            if row["name"] != raw.get("title"):
                problems.append(f"product {product_id}: name differs")
    finally:
        conn.close()
    return problems


def main(argv=None) -> int:
    import argparse as _argparse

    parser = _argparse.ArgumentParser(description="Build data/store.db")
    parser.add_argument("--out", default="data/store.db")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    counts = build(args.out, seed=args.seed)
    print(f"built {args.out}")
    for table, count in counts.items():
        print(f"  {table:<14} {count:>6,}")

    problems = verify(args.out) + verify_snapshot(args.out)
    if problems:
        print()
        print("PROBLEMS:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    print()
    print("all invariants hold")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
