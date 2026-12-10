

import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DB_PATH = BASE_DIR / "data" / "quickcommerce.db"

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

print("\nDATABASE VERIFICATION")
print("-" * 40)

# List all tables
cursor.execute("""
    SELECT name FROM sqlite_master
    WHERE type='table'
""")

tables = cursor.fetchall()

print("\nTABLES FOUND:")
for table in tables:
    print("-", table[0])

# Count records in every table
print("\nRECORD COUNTS:")
for table in tables:
    table_name = table[0]
    cursor.execute(f'SELECT COUNT(*) FROM "{table_name}"')
    count = cursor.fetchone()[0]
    print(f"{table_name}: {count:,} records")

# Check total orders
cursor.execute("SELECT COUNT(*) FROM orders")
print("\nTOTAL ORDERS:", cursor.fetchone()[0])

conn.close()

print("\nDATABASE VERIFICATION COMPLETED!")
