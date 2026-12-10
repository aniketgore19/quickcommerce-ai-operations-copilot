

import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DB_PATH = BASE_DIR / "data" / "quickcommerce.db"

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

tables = [
    "orders",
    "order_items",
    "order_events",
    "sku_master",
    "picker_master",
    "inventory",
    "replenishment"
]

for table in tables:
    print(f"\n{'=' * 50}")
    print(f"TABLE: {table}")
    print("=" * 50)

    cursor.execute(f"PRAGMA table_info({table})")
    columns = cursor.fetchall()

    for column in columns:
        print(column[1], "-", column[2])

conn.close()
