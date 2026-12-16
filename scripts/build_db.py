"""Build the demo store database (data/store.db).

The data is synthetic but realistic: 30 products in 5 categories, 300 customers
in 8 cities, ~2,500 orders across 2026 with a November (Black Friday) peak,
and normal order statuses (delivered, shipped, processing, cancelled, returned).

A fixed random seed makes every build identical, so the eval answers never move.

    python scripts/build_db.py            # writes data/store.db
    python scripts/build_db.py --out x.db
"""
from __future__ import annotations

import argparse
import random
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

SEED = 42
TODAY = date(2026, 12, 15)  # the store's "today"; keep in sync with src/agent/config.py
START = date(2026, 1, 1)

PRODUCTS = [
    # (name, category, price)
    ("Wireless Earbuds Pro", "Electronics", 79.00),
    ("Smart Watch S2", "Electronics", 149.00),
    ("USB-C Fast Charger 65W", "Electronics", 29.00),
    ("Bluetooth Speaker Mini", "Electronics", 45.00),
    ("Noise Cancelling Headphones", "Electronics", 199.00),
    ("Portable Power Bank 20000mAh", "Electronics", 39.00),
    ("Air Fryer 5L", "Home & Kitchen", 89.00),
    ("Electric Kettle Steel", "Home & Kitchen", 35.00),
    ("Coffee Grinder Burr", "Home & Kitchen", 59.00),
    ("Non-stick Pan Set", "Home & Kitchen", 69.00),
    ("Blender 1200W", "Home & Kitchen", 99.00),
    ("Vacuum Storage Bags (10)", "Home & Kitchen", 19.00),
    ("Cotton T-Shirt Basic", "Fashion", 15.00),
    ("Denim Jacket Classic", "Fashion", 65.00),
    ("Running Sneakers Light", "Fashion", 85.00),
    ("Leather Wallet Slim", "Fashion", 25.00),
    ("Winter Hoodie Fleece", "Fashion", 45.00),
    ("Canvas Backpack", "Fashion", 39.00),
    ("Vitamin C Serum", "Beauty", 22.00),
    ("Hair Dryer Ionic", "Beauty", 55.00),
    ("Sunscreen SPF50", "Beauty", 14.00),
    ("Beard Trimmer Pro", "Beauty", 42.00),
    ("Perfume Oud 100ml", "Beauty", 95.00),
    ("Face Moisturizer Daily", "Beauty", 18.00),
    ("Yoga Mat Thick", "Sports", 29.00),
    ("Adjustable Dumbbells 20kg", "Sports", 129.00),
    ("Resistance Bands Set", "Sports", 19.00),
    ("Fitness Tracker Band", "Sports", 49.00),
    ("Water Bottle Insulated", "Sports", 21.00),
    ("Cycling Helmet", "Sports", 59.00),
]

CITIES = [
    # (city, country, weight)
    ("Cairo", "Egypt", 26),
    ("Giza", "Egypt", 12),
    ("Alexandria", "Egypt", 10),
    ("Dubai", "UAE", 14),
    ("Riyadh", "Saudi Arabia", 12),
    ("Jeddah", "Saudi Arabia", 8),
    ("London", "UK", 10),
    ("New York", "USA", 8),
]

FIRST = ["Ahmed", "Mona", "Omar", "Sara", "Youssef", "Nour", "Karim", "Laila", "Hassan", "Dina",
         "Ali", "Rana", "Tarek", "Salma", "Mahmoud", "Hana", "Khaled", "Mariam", "James", "Emily",
         "Fatima", "Adam", "Yasmin", "Ziad", "Aya", "Mostafa", "Farah", "Amr", "Reem", "Noah"]
LAST = ["Hassan", "Mostafa", "Ali", "Ibrahim", "Saleh", "Farouk", "Nabil", "Kamal", "Adel", "Fathy",
        "Smith", "Brown", "Al-Harbi", "Al-Otaibi", "Mansour", "Gamal", "Youssef", "Hamdy", "Lee", "Khan"]

# relative monthly order volume (Nov = Black Friday, Dec cut at the 14th)
MONTH_WEIGHT = {1: 1.0, 2: 0.9, 3: 1.05, 4: 1.0, 5: 1.1, 6: 1.0, 7: 0.95, 8: 1.0,
                9: 1.1, 10: 1.15, 11: 1.9, 12: 0.75}

SCHEMA = """
CREATE TABLE products (
    product_id   INTEGER PRIMARY KEY,
    name         TEXT NOT NULL,
    category     TEXT NOT NULL,
    price        REAL NOT NULL          -- list price in USD
);
CREATE TABLE customers (
    customer_id  INTEGER PRIMARY KEY,
    name         TEXT NOT NULL,
    email        TEXT NOT NULL,
    city         TEXT NOT NULL,
    country      TEXT NOT NULL,
    signup_date  TEXT NOT NULL          -- YYYY-MM-DD
);
CREATE TABLE orders (
    order_id     INTEGER PRIMARY KEY,
    customer_id  INTEGER NOT NULL REFERENCES customers(customer_id),
    order_date   TEXT NOT NULL,         -- YYYY-MM-DD
    status       TEXT NOT NULL,         -- processing | shipped | delivered | cancelled | returned
    shipped_date TEXT,
    delivered_date TEXT,
    total        REAL NOT NULL          -- sum of its order_items, USD
);
CREATE TABLE order_items (
    order_id     INTEGER NOT NULL REFERENCES orders(order_id),
    product_id   INTEGER NOT NULL REFERENCES products(product_id),
    quantity     INTEGER NOT NULL,
    unit_price   REAL NOT NULL          -- price actually paid per unit, USD
);
CREATE INDEX idx_orders_date ON orders(order_date);
CREATE INDEX idx_items_order ON order_items(order_id);
"""


def _weighted(rng: random.Random, items, weights):
    return rng.choices(items, weights=weights, k=1)[0]


def build(out: Path) -> dict:
    rng = random.Random(SEED)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    con = sqlite3.connect(out)
    con.executescript(SCHEMA)

    for i, (name, cat, price) in enumerate(PRODUCTS, start=1):
        con.execute("INSERT INTO products VALUES (?,?,?,?)", (i, name, cat, price))

    # popularity: some products sell far more than others
    popularity = [rng.uniform(0.3, 3.0) for _ in PRODUCTS]

    customers = []
    for cid in range(1, 301):
        first, last = rng.choice(FIRST), rng.choice(LAST)
        city, country, _ = _weighted(rng, CITIES, [c[2] for c in CITIES])
        signup = START - timedelta(days=rng.randint(0, 500)) + timedelta(days=rng.randint(0, 300))
        email = f"{first}.{last}{cid}".lower().replace("-", "") + "@example.com"
        customers.append(cid)
        con.execute("INSERT INTO customers VALUES (?,?,?,?,?,?)",
                    (cid, f"{first} {last}", email, city, country, signup.isoformat()))
    # a few loyal customers order much more often
    cust_weight = [min(rng.paretovariate(2.5), 4.0) for _ in customers]

    order_id = 1000
    day = START
    while day < TODAY:
        n = rng.gauss(6.5 * MONTH_WEIGHT[day.month], 1.6)
        if day.month == 11 and 27 <= day.day <= 30:  # Black Friday weekend
            n *= 2.2
        for _ in range(max(0, round(n))):
            order_id += 1
            cid = _weighted(rng, customers, cust_weight)
            age = (TODAY - day).days
            r = rng.random()
            if age <= 2:
                status = "processing" if r < 0.7 else "cancelled" if r < 0.75 else "shipped"
            elif age <= 6:
                status = "shipped" if r < 0.65 else "delivered" if r < 0.9 else "cancelled"
            else:
                status = "delivered" if r < 0.86 else "cancelled" if r < 0.93 else "returned"
            shipped = delivered = None
            if status in ("shipped", "delivered", "returned"):
                shipped = day + timedelta(days=rng.randint(1, 2))
            if status in ("delivered", "returned"):
                delivered = shipped + timedelta(days=rng.randint(1, 5))
                if delivered > TODAY:
                    delivered = TODAY
            items = []
            for _ in range(_weighted(rng, [1, 2, 3, 4], [55, 28, 12, 5])):
                pid = _weighted(rng, list(range(1, len(PRODUCTS) + 1)), popularity)
                qty = _weighted(rng, [1, 2, 3], [78, 17, 5])
                price = PRODUCTS[pid - 1][2]
                discount = 0.2 if (day.month == 11 and day.day >= 20) else (0.1 if rng.random() < 0.08 else 0.0)
                items.append((pid, qty, round(price * (1 - discount), 2)))
            total = round(sum(q * p for _, q, p in items), 2)
            con.execute("INSERT INTO orders VALUES (?,?,?,?,?,?,?)",
                        (order_id, cid, day.isoformat(), status,
                         shipped.isoformat() if shipped else None,
                         delivered.isoformat() if delivered else None, total))
            con.executemany("INSERT INTO order_items VALUES (?,?,?,?)",
                            [(order_id, pid, q, p) for pid, q, p in items])
        day += timedelta(days=1)

    con.commit()
    stats = {
        "products": con.execute("SELECT COUNT(*) FROM products").fetchone()[0],
        "customers": con.execute("SELECT COUNT(*) FROM customers").fetchone()[0],
        "orders": con.execute("SELECT COUNT(*) FROM orders").fetchone()[0],
        "order_items": con.execute("SELECT COUNT(*) FROM order_items").fetchone()[0],
        "built_at": datetime.now().isoformat(timespec="seconds"),
    }
    con.close()
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "store.db"))
    args = ap.parse_args()
    print(build(Path(args.out)))
