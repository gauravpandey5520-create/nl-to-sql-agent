"""Build the bundled sample database: "Northwind Online", a fictional global e-commerce retailer.

The data is synthetic and fully deterministic (seeded), so the same questions always return the
same answers. It covers 2022-01-01 to 2025-12-31 with growth, seasonality, Black-Friday spikes,
channel shifts, cancellations and returns - enough texture for realistic multi-table questions.
"""

from __future__ import annotations

import bisect
import math
import os
import random
import sqlite3
import tempfile
import unicodedata
from datetime import date, timedelta
from pathlib import Path

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "store.db"
START = date(2022, 1, 1)
END = date(2025, 12, 31)
SEED = 42

SCHEMA_SQL = """
CREATE TABLE categories (
    category_id   INTEGER PRIMARY KEY,
    name          TEXT NOT NULL UNIQUE,
    description   TEXT NOT NULL
);

CREATE TABLE suppliers (
    supplier_id   INTEGER PRIMARY KEY,
    company_name  TEXT NOT NULL,
    country       TEXT NOT NULL
);

CREATE TABLE products (
    product_id      INTEGER PRIMARY KEY,
    name            TEXT NOT NULL,
    category_id     INTEGER NOT NULL REFERENCES categories(category_id),
    supplier_id     INTEGER NOT NULL REFERENCES suppliers(supplier_id),
    unit_price      REAL NOT NULL,           -- current list price in USD
    unit_cost       REAL NOT NULL,           -- landed cost in USD
    launched_on     TEXT NOT NULL,           -- ISO date
    is_discontinued INTEGER NOT NULL DEFAULT 0 CHECK (is_discontinued IN (0, 1))
);

CREATE TABLE employees (
    employee_id  INTEGER PRIMARY KEY,
    first_name   TEXT NOT NULL,
    last_name    TEXT NOT NULL,
    title        TEXT NOT NULL,
    region       TEXT NOT NULL,
    hire_date    TEXT NOT NULL,
    manager_id   INTEGER REFERENCES employees(employee_id)
);

CREATE TABLE customers (
    customer_id  INTEGER PRIMARY KEY,
    first_name   TEXT NOT NULL,
    last_name    TEXT NOT NULL,
    email        TEXT NOT NULL UNIQUE,
    segment      TEXT NOT NULL CHECK (segment IN ('Consumer', 'Corporate', 'Small Business')),
    city         TEXT NOT NULL,
    country      TEXT NOT NULL,
    region       TEXT NOT NULL,
    signup_date  TEXT NOT NULL
);

CREATE TABLE orders (
    order_id      INTEGER PRIMARY KEY,
    customer_id   INTEGER NOT NULL REFERENCES customers(customer_id),
    employee_id   INTEGER NOT NULL REFERENCES employees(employee_id),  -- account manager credited
    order_date    TEXT NOT NULL,
    shipped_date  TEXT,                                               -- NULL until shipped
    status        TEXT NOT NULL
                  CHECK (status IN ('Processing', 'Shipped', 'Delivered', 'Cancelled', 'Returned')),
    channel       TEXT NOT NULL CHECK (channel IN ('Web', 'Mobile App', 'Retail Store', 'Phone')),
    ship_city     TEXT NOT NULL,
    ship_country  TEXT NOT NULL,
    shipping_fee  REAL NOT NULL DEFAULT 0
);

CREATE TABLE order_items (
    order_item_id  INTEGER PRIMARY KEY,
    order_id       INTEGER NOT NULL REFERENCES orders(order_id),
    product_id     INTEGER NOT NULL REFERENCES products(product_id),
    quantity       INTEGER NOT NULL CHECK (quantity > 0),
    unit_price     REAL NOT NULL,          -- price charged per unit before discount
    discount       REAL NOT NULL DEFAULT 0 CHECK (discount >= 0 AND discount <= 0.5)
);
"""

INDEX_SQL = """
CREATE INDEX idx_orders_customer ON orders(customer_id);
CREATE INDEX idx_orders_employee ON orders(employee_id);
CREATE INDEX idx_orders_date ON orders(order_date);
CREATE INDEX idx_items_order ON order_items(order_id);
CREATE INDEX idx_items_product ON order_items(product_id);
CREATE INDEX idx_products_category ON products(category_id);
"""

# Business definitions shared with the LLM so that "revenue" means the same thing every time.
GLOSSARY = """\
- Net revenue = SUM(order_items.quantity * order_items.unit_price * (1 - order_items.discount)) over orders \
whose status is NOT 'Cancelled' or 'Returned'. Shipping fees are not revenue. "Revenue" means net revenue.
- Gross profit = net revenue - SUM(order_items.quantity * products.unit_cost) for the same order lines.
- Order value = net revenue of one order. Average order value (AOV) = net revenue / number of distinct orders.
- A customer's country/region is customers.country / customers.region (orders.ship_country can differ for gifts).
- Sales rep / account manager = orders.employee_id -> employees. Units sold = SUM(order_items.quantity).
- All dates are ISO-8601 TEXT ('YYYY-MM-DD'); use strftime('%Y', ...), strftime('%Y-%m', ...) or date(...).
- Data covers 2022-01-01 to 2025-12-31. Recent orders may still be 'Processing' or 'Shipped'.
"""

COUNTRIES: list[tuple[str, str, int, list[str]]] = [
    ("United States", "North America", 30, ["New York", "Chicago", "Austin", "Seattle", "Denver"]),
    ("Canada", "North America", 7, ["Toronto", "Vancouver", "Montreal"]),
    ("Mexico", "Latin America", 4, ["Mexico City", "Guadalajara", "Monterrey"]),
    ("Brazil", "Latin America", 5, ["São Paulo", "Rio de Janeiro", "Belo Horizonte"]),
    ("United Kingdom", "Europe", 9, ["London", "Manchester", "Edinburgh"]),
    ("Germany", "Europe", 9, ["Berlin", "Munich", "Hamburg"]),
    ("France", "Europe", 7, ["Paris", "Lyon", "Marseille"]),
    ("Spain", "Europe", 4, ["Madrid", "Barcelona", "Valencia"]),
    ("Netherlands", "Europe", 3, ["Amsterdam", "Rotterdam"]),
    ("Sweden", "Europe", 2, ["Stockholm", "Gothenburg"]),
    ("India", "Asia Pacific", 8, ["Bengaluru", "Mumbai", "New Delhi"]),
    ("Japan", "Asia Pacific", 5, ["Tokyo", "Osaka"]),
    ("Australia", "Asia Pacific", 5, ["Sydney", "Melbourne", "Brisbane"]),
    ("Singapore", "Asia Pacific", 2, ["Singapore"]),
]

# name -> (description, (min price, max price), brands, products listed from cheapest to most expensive)
CATEGORIES: dict[str, tuple[str, tuple[float, float], list[str], list[str]]] = {
    "Electronics": (
        "Audio, wearables, computer accessories and smart-home gadgets",
        (19, 449),
        ["Voltara", "Nimbus", "Lumio"],
        ["65W Fast Charger", "USB-C Hub", "Power Bank 20000mAh", "Smart Plug 4-Pack", "Wireless Gaming Mouse",
         "HD Webcam", "Bluetooth Speaker", "Wireless Earbuds", "Mechanical Keyboard", "Portable SSD 1TB",
         "E-Reader", "Action Camera", "Smartwatch", "Noise-Cancelling Headphones", "27-inch 4K Monitor"],
    ),
    "Home & Kitchen": (
        "Cookware, small appliances, bedding and home decor",
        (12, 329),
        ["Hearthly", "Casa Nova", "Ember & Oak"],
        ["Bamboo Cutting Board", "Scented Candle Trio", "Water Filter Pitcher", "Glass Storage Containers",
         "Electric Kettle", "Chef's Knife", "Cast-Iron Skillet", "Knitted Throw Blanket", "Ceramic Dinnerware Set",
         "High-Speed Blender", "Linen Duvet Set", "Air Fryer", "Stand Mixer", "Espresso Machine", "Robot Vacuum"],
    ),
    "Outdoor & Sports": (
        "Fitness, camping, cycling and hiking gear",
        (15, 399),
        ["Trailborne", "Peakline", "Rivet Sport"],
        ["Resistance Bands Set", "Insulated Water Bottle", "Foam Roller", "Yoga Mat", "Trail Headlamp",
         "Portable Hammock", "Cycling Helmet", "Trekking Poles", "Fitness Tracker Band", "Running Shoes",
         "Kayak Paddle", "Hiking Backpack 40L", "Down Sleeping Bag", "2-Person Camping Tent",
         "Adjustable Dumbbells"],
    ),
    "Books": (
        "Fiction, non-fiction, technical and children's titles",
        (8, 65),
        [],
        ["Puzzles for Clever Kids", "The Little Robot Who Could", "Mindful Mornings", "The Quiet Harbor (Novel)",
         "Money Habits That Stick", "The Patient Gardener", "Mysteries of the Night Sky", "Leading Small Teams",
         "A Short History of Maps", "Data Stories for Busy People", "The Startup Ledger", "Weekend Woodworking",
         "Coastal Kitchen Cookbook", "Learning Python Calmly", "Atlas of Hidden Islands"],
    ),
    "Beauty & Personal Care": (
        "Skincare, haircare, grooming and fragrance",
        (6, 189),
        ["Lumière", "Verdana Botanics", "Glowlab"],
        ["Lip Balm 3-Pack", "Sheet Mask 10-Pack", "Sunscreen SPF 50", "Shea Body Lotion", "Bath Bomb Gift Set",
         "Nail Care Kit", "Shampoo & Conditioner Set", "Hydrating Face Cream", "Vitamin C Serum",
         "Makeup Brush Set", "Beard Trimmer", "Eau de Parfum 50ml", "Electric Toothbrush",
         "Ceramic Hair Straightener", "Ionic Hair Dryer"],
    ),
    "Toys & Games": (
        "Board games, building sets, puzzles and outdoor toys",
        (9, 159),
        ["Brightblock", "Funforge", "Little Comet"],
        ["Party Card Game", "Plush Bear", "Water Blaster", "Jigsaw Puzzle 1000 pcs", "Art & Craft Box",
         "Classic Chess Set", "Strategy Board Game", "Junior Science Kit", "Marble Run Kit",
         "Magnetic Tiles 60 pcs", "Wooden Train Set", "Remote-Control Car", "Building Blocks Set 1000 pcs",
         "Mini Camera Drone", "Wooden Dollhouse"],
    ),
    "Office Supplies": (
        "Furniture, stationery and small office equipment",
        (5, 499),
        ["Deskwise", "Paperfield", "Clarity Office"],
        ["Gel Pens 12-Pack", "Sticky Notes Mega Pack", "A5 Notebook 3-Pack", "Desk Organizer",
         "Printer Paper 5 Reams", "Label Maker", "LED Desk Lamp", "Whiteboard 90x60", "Monitor Arm",
         "Cross-Cut Paper Shredder", "Document Scanner", "Two-Drawer Filing Cabinet", "Laser Printer",
         "Ergonomic Office Chair", "Standing Desk Converter"],
    ),
    "Grocery & Gourmet": (
        "Coffee, tea, pantry staples and gourmet treats",
        (4, 79),
        ["Harvest & Hive", "Saffron Lane", "Morning Ritual"],
        ["Sea Salt Flakes", "Hot Sauce Trio", "Herbal Tea Sampler", "Organic Pasta Bundle", "Granola Variety Pack",
         "Protein Bars 12-Pack", "Sparkling Water 24-Pack", "Dark Chocolate Assortment", "Pure Maple Syrup",
         "Raw Wildflower Honey", "World Spice Collection", "Extra Virgin Olive Oil 1L",
         "Matcha Green Tea Powder", "Mixed Nuts 1kg", "Single-Origin Coffee Beans 1kg"],
    ),
}

SUPPLIERS: list[tuple[str, str]] = [
    ("Harbor Supply Co.", "United States"), ("Kestrel Trading", "United Kingdom"),
    ("Bluefin Manufacturing", "China"), ("Sierra Goods Ltd.", "United States"),
    ("Pinecrest Imports", "Canada"), ("Orchid Components", "Taiwan"), ("Granite & Oak", "Germany"),
    ("Meridian Foods", "Italy"), ("Copperline Industries", "India"), ("Silverleaf Wellness", "France"),
    ("Northgate Paper", "Sweden"), ("Tidewater Outdoor", "United States"), ("Lantern Toys", "Denmark"),
    ("Summit Brands", "Japan"), ("Atlas Components", "South Korea"), ("Juniper Home", "Portugal"),
    ("Redwood Books", "United States"), ("Coral Beauty Labs", "South Korea"),
    ("Ironbridge Office", "Poland"), ("Saffron & Sage", "India"),
]

FIRST_NAMES = [
    "Olivia", "Liam", "Emma", "Noah", "Ava", "Mateo", "Sophia", "Lucas", "Isabella", "Ethan", "Mia", "Arjun",
    "Aanya", "Hiro", "Yuki", "Chloe", "Leon", "Hannah", "Felix", "Clara", "Lucía", "Diego", "Valentina",
    "Gabriel", "Camila", "Rafael", "Priya", "Rohan", "Meera", "Kabir", "Sakura", "Kenji", "Amelia", "Oliver",
    "Charlotte", "Jack", "Grace", "Thomas", "Elsa", "Lars", "Freya", "Noor", "Omar", "Layla", "Wei", "Mei",
    "Daniel", "Sofia", "Elena", "Marco", "Giulia", "Pierre", "Camille", "Jonas", "Lea", "Ines", "Tiago",
    "Zara", "Ryan", "Nora", "Ishaan", "Ananya", "Sven", "Maja", "Leo", "Ruby", "Hugo", "Alice",
]
LAST_NAMES = [
    "Smith", "Johnson", "Brown", "Garcia", "Martinez", "Silva", "Santos", "Müller", "Schmidt", "Schneider",
    "Dubois", "Martin", "Bernard", "Rossi", "Romero", "Fernández", "López", "Sharma", "Patel", "Iyer",
    "Reddy", "Gupta", "Tanaka", "Suzuki", "Sato", "Kim", "Lee", "Chen", "Wang", "Nguyen", "Andersson",
    "Johansson", "de Vries", "Jansen", "Taylor", "Wilson", "Thompson", "Walker", "O'Brien", "Murphy",
    "Kowalski", "Novak", "Costa", "Pereira", "Hernández", "Clarke", "Evans", "Wright", "Khan", "Ali",
]

REGIONS = ["North America", "Europe", "Asia Pacific", "Latin America"]
REPS_PER_REGION = {"North America": 5, "Europe": 6, "Asia Pacific": 4, "Latin America": 2}
MONTH_SEASON = {1: 0.82, 2: 0.85, 3: 0.95, 4: 0.97, 5: 1.0, 6: 1.02, 7: 1.05, 8: 1.03, 9: 0.98, 10: 1.05,
                11: 1.35, 12: 1.6}
CHANNELS = ["Web", "Mobile App", "Retail Store", "Phone"]
CHANNEL_WEIGHTS = {2022: [50, 20, 22, 8], 2023: [48, 25, 21, 6], 2024: [45, 30, 19, 6], 2025: [42, 35, 18, 5]}
TABLE_ORDER = ("categories", "suppliers", "products", "employees", "customers", "orders", "order_items")


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().replace("'", "").replace(" ", "")


def _poisson(rng: random.Random, lam: float) -> int:
    if lam > 30:
        return max(0, round(rng.gauss(lam, math.sqrt(lam))))
    threshold, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= threshold:
            return k
        k += 1


def _random_date(rng: random.Random, start: date, end: date) -> date:
    return start + timedelta(days=rng.randint(0, (end - start).days))


def _price(rng: random.Random, low: float, high: float) -> float:
    value = math.exp(rng.uniform(math.log(low), math.log(high)))
    return max(round(value) - 0.01, 0.99)


def _category_multiplier(category: str, month: int, segment: str) -> float:
    m = 1.0
    if category == "Toys & Games":
        m *= {11: 1.4, 12: 2.3}.get(month, 0.9)
    elif category == "Outdoor & Sports":
        m *= 1.4 if month in (5, 6, 7, 8) else 0.7 if month in (12, 1, 2) else 1.0
    elif category == "Electronics":
        m *= {11: 1.9, 12: 1.7}.get(month, 1.3)
    elif category == "Beauty & Personal Care":
        m *= 1.35 if month in (2, 12) else 1.0
    elif category == "Office Supplies":
        m *= 1.3 if month in (8, 9) else 1.0
        if segment != "Consumer":
            m *= 1.3
    return m


def _build_rows(seed: int = SEED) -> dict[str, list[tuple]]:
    rng = random.Random(seed)
    rows: dict[str, list[tuple]] = {name: [] for name in TABLE_ORDER}

    for cid, (name, (desc, _, _, _)) in enumerate(CATEGORIES.items(), start=1):
        rows["categories"].append((cid, name, desc))
    for sid, (company, country) in enumerate(SUPPLIERS, start=1):
        rows["suppliers"].append((sid, company, country))

    products: list[dict] = []
    for cid, (category, (_, (low, high), brands, items)) in enumerate(CATEGORIES.items(), start=1):
        prices = sorted(_price(rng, low, high) for _ in items)  # items are listed cheapest first
        for rank, item in enumerate(items):
            name = f"{rng.choice(brands)} {item}" if brands else item
            price = prices[rank]
            cost = round(price * rng.uniform(0.42, 0.72), 2)
            launched = (_random_date(rng, date(2019, 1, 1), date(2021, 12, 31)) if rng.random() < 0.8
                        else _random_date(rng, date(2022, 2, 1), date(2025, 6, 30)))
            discontinued = 1 if rng.random() < 0.08 and launched < date(2023, 1, 1) else 0
            pid = len(products) + 1
            # Cheaper items sell more often, with some product-to-product noise.
            popularity = rng.lognormvariate(0, 0.35) / (rank + 1) ** 0.6
            products.append({"id": pid, "category": category, "price": price, "launched": launched,
                             "discontinued": discontinued, "popularity": popularity})
            rows["products"].append((pid, name, cid, rng.randint(1, len(SUPPLIERS)), price, cost,
                                     launched.isoformat(), discontinued))
    by_category: dict[str, list[dict]] = {c: [p for p in products if p["category"] == c] for c in CATEGORIES}

    def person() -> tuple[str, str]:
        return rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)

    # Employees: VP -> regional sales managers -> reps.
    first, last = person()
    rows["employees"].append((1, first, last, "VP of Sales", "Global", "2018-03-12", None))
    reps_by_region: dict[str, list[int]] = {}
    next_id = 2
    for region in REGIONS:
        manager_id = next_id
        first, last = person()
        rows["employees"].append((manager_id, first, last, "Sales Manager", region,
                                  _random_date(rng, date(2018, 6, 1), date(2020, 12, 31)).isoformat(), 1))
        next_id += 1
        reps_by_region[region] = []
        for _ in range(REPS_PER_REGION[region]):
            first, last = person()
            title = "Senior Sales Representative" if rng.random() < 0.35 else "Sales Representative"
            rows["employees"].append((next_id, first, last, title, region,
                                      _random_date(rng, date(2019, 1, 1), date(2021, 12, 1)).isoformat(),
                                      manager_id))
            reps_by_region[region].append(next_id)
            next_id += 1

    # Customers sorted by signup date, so the customers able to order on a given day form a prefix.
    country_weights = [c[2] for c in COUNTRIES]
    customers: list[dict] = []
    emails: set[str] = set()
    for _ in range(1200):
        country, region, _, cities = rng.choices(COUNTRIES, weights=country_weights)[0]
        first, last = person()
        base = f"{_ascii(first)}.{_ascii(last)}".lower()
        email, n = f"{base}@example.com", 2
        while email in emails:
            email, n = f"{base}{n}@example.com", n + 1
        emails.add(email)
        signup = (_random_date(rng, date(2021, 6, 1), date(2021, 12, 31)) if rng.random() < 0.25
                  else _random_date(rng, date(2022, 1, 1), date(2025, 11, 30)))
        segment = rng.choices(["Consumer", "Corporate", "Small Business"], weights=[62, 23, 15])[0]
        customers.append({"first": first, "last": last, "email": email, "segment": segment,
                          "city": rng.choice(cities), "country": country, "region": region,
                          "signup": signup, "loyalty": rng.lognormvariate(0, 0.9)})
    customers.sort(key=lambda c: (c["signup"], c["email"]))
    signups: list[date] = []
    cum_loyalty: list[float] = []
    running = 0.0
    for cid, c in enumerate(customers, start=1):
        c["id"] = cid
        rows["customers"].append((cid, c["first"], c["last"], c["email"], c["segment"], c["city"],
                                  c["country"], c["region"], c["signup"].isoformat()))
        signups.append(c["signup"])
        running += c["loyalty"]
        cum_loyalty.append(running)

    order_id = item_id = 0
    day = START
    cat_names = list(by_category)
    while day <= END:
        eligible = bisect.bisect_right(signups, day)
        years = (day - START).days / 365.25
        lam = 7.0 * (1.25 ** years) * MONTH_SEASON[day.month] * (1.12 if day.weekday() >= 5 else 1.0)
        black_friday_week = day.month == 11 and 24 <= day.day <= 30
        if black_friday_week:
            lam *= 2.2
        for _ in range(_poisson(rng, lam) if eligible else 0):
            customer = customers[bisect.bisect_left(cum_loyalty, rng.random() * cum_loyalty[eligible - 1])]
            ship_country, ship_city = customer["country"], customer["city"]
            if rng.random() < 0.04:
                other = rng.choice(COUNTRIES)
                ship_country, ship_city = other[0], rng.choice(other[3])
            channel = rng.choices(CHANNELS, weights=CHANNEL_WEIGHTS[day.year])[0]
            employee = rng.choice(reps_by_region[customer["region"]])

            n_items = rng.choices([1, 2, 3, 4, 5], weights=[45, 28, 15, 8, 4])[0]
            if customer["segment"] != "Consumer" and rng.random() < 0.3:
                n_items += 1
            if channel == "Phone" and rng.random() < 0.5:
                n_items += 1
            elif channel == "Mobile App" and n_items > 1 and rng.random() < 0.35:
                n_items -= 1
            cat_weights = [_category_multiplier(c, day.month, customer["segment"]) for c in cat_names]
            lines: dict[int, list] = {}
            for _ in range(n_items):
                category = rng.choices(cat_names, weights=cat_weights)[0]
                options = [p for p in by_category[category]
                           if p["launched"] <= day and not (p["discontinued"] and day >= date(2025, 1, 1))]
                if not options:
                    continue
                product = rng.choices(options, weights=[p["popularity"] for p in options])[0]
                qty = rng.choices([1, 2, 3, 4], weights=[70, 18, 8, 4])[0]
                if category == "Office Supplies" and customer["segment"] != "Consumer" and product["price"] < 40:
                    qty += rng.randint(1, 6)  # businesses buy stationery in bulk
                if product["id"] in lines:
                    lines[product["id"]][0] += qty
                    continue
                price = round(product["price"] * (1 + 0.03 * (day.year - 2022)), 2)
                if black_friday_week and rng.random() < 0.6:
                    discount = rng.choice([0.1, 0.15, 0.2, 0.25, 0.3])
                elif rng.random() < 0.12:
                    discount = rng.choice([0.05, 0.1, 0.15, 0.2])
                else:
                    discount = 0.0
                lines[product["id"]] = [qty, price, discount]
            if not lines:
                continue

            age = (END - day).days
            if age < 7:
                status = rng.choice(["Processing", "Shipped"])
            elif age < 21:
                status = rng.choices(["Shipped", "Delivered"], weights=[40, 60])[0]
            else:
                status = rng.choices(["Delivered", "Cancelled", "Returned"], weights=[91, 5, 4])[0]
            shipped = (None if status in ("Processing", "Cancelled")
                       else (day + timedelta(days=rng.randint(1, 5))).isoformat())
            subtotal = sum(q * p * (1 - d) for q, p, d in lines.values())
            fee = 0.0 if subtotal >= 50 else rng.choice([4.99, 7.99])
            order_id += 1
            rows["orders"].append((order_id, customer["id"], employee, day.isoformat(), shipped, status,
                                   channel, ship_city, ship_country, fee))
            for pid, (qty, price, discount) in lines.items():
                item_id += 1
                rows["order_items"].append((item_id, order_id, pid, qty, price, discount))
        day += timedelta(days=1)
    return rows


def build_sample_db(path: str | os.PathLike[str] = DEFAULT_DB_PATH, *, seed: int = SEED) -> Path:
    """Generate the sample database at ``path``, replacing any existing file atomically."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = _build_rows(seed)
    fd, tmp_name = tempfile.mkstemp(prefix=".store-", suffix=".db", dir=target.parent)
    os.close(fd)
    try:
        conn = sqlite3.connect(tmp_name)
        try:
            conn.executescript(SCHEMA_SQL)
            for table in TABLE_ORDER:
                values = rows[table]
                placeholders = ", ".join("?" * len(values[0]))
                conn.executemany(f"INSERT INTO {table} VALUES ({placeholders})", values)
            conn.executescript(INDEX_SQL)
            conn.commit()
        finally:
            conn.close()
        try:
            os.replace(tmp_name, target)
        except PermissionError:
            # Windows: another session generated the file at the same moment and has it open; keep theirs.
            if not target.exists():
                raise
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
    return target


def ensure_sample_db(path: str | os.PathLike[str] = DEFAULT_DB_PATH) -> Path:
    """Return the sample database path, generating the database on first use."""
    target = Path(path)
    if not target.is_file() or target.stat().st_size == 0:
        build_sample_db(target)
    return target


if __name__ == "__main__":
    print(f"Sample database written to {build_sample_db()}")
