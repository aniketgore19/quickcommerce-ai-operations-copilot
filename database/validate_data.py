

import sqlite3
import pandas as pd

DB_PATH = "data/quickcommerce.db"

conn = sqlite3.connect(DB_PATH)

# List all database tables
tables = pd.read_sql_query(
    "SELECT name FROM sqlite_master WHERE type='table'",
    conn
)

print("\nDATABASE TABLES")
print(tables)

# Display columns and sample records from each table
for table in tables["name"]:
    print(f"\n{'='*50}")
    print(f"TABLE: {table}")
    print("="*50)

    schema = pd.read_sql_query(
        f"PRAGMA table_info('{table}')", conn
    )
    print("\nColumns:")
    print(schema[["name", "type"]])

    sample = pd.read_sql_query(
        f'SELECT * FROM "{table}" LIMIT 3', conn
    )
    print("\nSample records:")
    print(sample.to_string(index=False))

conn.close()
