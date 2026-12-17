CREATE TABLE categories (
    id        INTEGER PRIMARY KEY,
    name      TEXT NOT NULL,
    slug      TEXT NOT NULL UNIQUE,
    parent_id INTEGER REFERENCES categories(id)
);

CREATE TABLE products (
    id          INTEGER PRIMARY KEY,
    sku         TEXT NOT NULL UNIQUE,
    name        TEXT NOT NULL,
    category_id INTEGER NOT NULL REFERENCES categories(id),
    brand       TEXT NOT NULL,
    price       REAL NOT NULL CHECK (price > 0),
    stock       INTEGER NOT NULL CHECK (stock >= 0),
    rating      REAL NOT NULL CHECK (rating >= 0 AND rating <= 5),
    attributes  TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    data_json   TEXT NOT NULL
);

CREATE TABLE customers (
    id           INTEGER PRIMARY KEY,
    name         TEXT NOT NULL,
    email        TEXT NOT NULL UNIQUE,
    city         TEXT NOT NULL,
    loyalty_tier TEXT NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE TABLE orders (
    id           INTEGER PRIMARY KEY,
    order_ref    TEXT NOT NULL UNIQUE,
    customer_id  INTEGER NOT NULL REFERENCES customers(id),
    status       TEXT NOT NULL,
    subtotal     REAL NOT NULL,
    shipping_fee REAL NOT NULL,
    total        REAL NOT NULL,
    placed_at    TEXT NOT NULL,
    delivered_at TEXT
);

CREATE TABLE order_items (
    id         INTEGER PRIMARY KEY,
    order_id   INTEGER NOT NULL REFERENCES orders(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    qty        INTEGER NOT NULL CHECK (qty > 0),
    unit_price REAL NOT NULL CHECK (unit_price > 0)
);

CREATE TABLE payments (
    id        INTEGER PRIMARY KEY,
    order_id  INTEGER NOT NULL REFERENCES orders(id),
    method    TEXT NOT NULL,
    amount    REAL NOT NULL,
    status    TEXT NOT NULL,
    paid_at   TEXT NOT NULL
);

CREATE TABLE shipments (
    id         INTEGER PRIMARY KEY,
    order_id   INTEGER NOT NULL REFERENCES orders(id),
    carrier    TEXT NOT NULL,
    tracking   TEXT NOT NULL UNIQUE,
    status     TEXT NOT NULL,
    shipped_at TEXT NOT NULL,
    delivered_at TEXT
);

CREATE TABLE refunds (
    id           INTEGER PRIMARY KEY,
    order_id     INTEGER NOT NULL REFERENCES orders(id),
    amount       REAL NOT NULL CHECK (amount > 0),
    reason       TEXT NOT NULL,
    status       TEXT NOT NULL,
    requested_at TEXT NOT NULL,
    resolved_at  TEXT
);

CREATE TABLE reviews (
    id             INTEGER PRIMARY KEY,
    product_id     INTEGER NOT NULL REFERENCES products(id),
    rating         INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    comment        TEXT NOT NULL,
    reviewed_at    TEXT NOT NULL,
    reviewer_name  TEXT NOT NULL,
    reviewer_email TEXT NOT NULL
);

CREATE INDEX idx_products_category ON products(category_id);
CREATE INDEX idx_products_price ON products(price);
CREATE INDEX idx_orders_customer ON orders(customer_id);
CREATE INDEX idx_orders_placed ON orders(placed_at);
CREATE INDEX idx_items_order ON order_items(order_id);
CREATE INDEX idx_refunds_order ON refunds(order_id);
CREATE INDEX idx_reviews_product ON reviews(product_id);
