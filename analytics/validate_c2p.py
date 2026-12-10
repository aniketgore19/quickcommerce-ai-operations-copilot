

import sqlite3
import pandas as pd
import numpy as np

DB_PATH = "data/quickcommerce.db"

conn = sqlite3.connect(DB_PATH)

# Join orders and order_events
query = """
SELECT
    o.order_id,
    o.pod_id,
    o.order_created_at,
    e.picker_id,
    e.assigned_at,
    e.picking_started_at,
    e.picking_completed_at,
    e.qr_scanned_at
FROM orders o
INNER JOIN order_events e
    ON o.order_id = e.order_id
WHERE o.order_status = 'Completed'
"""

df = pd.read_sql_query(query, conn)
conn.close()

# Convert timestamp columns
timestamp_columns = [
    "order_created_at",
    "assigned_at",
    "picking_started_at",
    "picking_completed_at",
    "qr_scanned_at"
]

for col in timestamp_columns:
    df[col] = pd.to_datetime(df[col])

# Calculate process components in minutes
df["assignment_delay"] = (
    df["assigned_at"] - df["order_created_at"]
).dt.total_seconds() / 60

df["pre_pick_wait"] = (
    df["picking_started_at"] - df["assigned_at"]
).dt.total_seconds() / 60

df["picking_duration"] = (
    df["picking_completed_at"] - df["picking_started_at"]
).dt.total_seconds() / 60

df["post_picking_delay"] = (
    df["qr_scanned_at"] - df["picking_completed_at"]
).dt.total_seconds() / 60

df["c2p_time"] = (
    df["qr_scanned_at"] - df["order_created_at"]
).dt.total_seconds() / 60

# Validate component reconciliation
df["component_sum"] = (
    df["assignment_delay"]
    + df["pre_pick_wait"]
    + df["picking_duration"]
    + df["post_picking_delay"]
)

df["reconciliation_difference"] = (
    df["c2p_time"] - df["component_sum"]
)

# Print record counts
print("\n--- ORDER VALIDATION ---")
print("Completed orders:", len(df))

# Check invalid durations
duration_columns = [
    "assignment_delay",
    "pre_pick_wait",
    "picking_duration",
    "post_picking_delay",
    "c2p_time"
]

print("\n--- NEGATIVE DURATION CHECK ---")
for col in duration_columns:
    print(f"{col}: {(df[col] < 0).sum()} negative records")

print("\n--- COMPONENT RECONCILIATION ---")
print(
    "Maximum absolute difference:",
    df["reconciliation_difference"].abs().max()
)

# Calculate C2P KPIs
print("\n--- C2P PERFORMANCE ---")
print(f"Average C2P: {df['c2p_time'].mean():.2f} minutes")
print(f"Median C2P: {df['c2p_time'].median():.2f} minutes")
print(f"P90 C2P: {df['c2p_time'].quantile(0.90):.2f} minutes")

print("\n--- COMPONENT ANALYSIS ---")

for col in duration_columns[:-1]:
    print(f"{col}: {df[col].mean():.2f} minutes")

# Component contribution
print("\n--- CONTRIBUTION TO TOTAL C2P ---")

for col in duration_columns[:-1]:
    contribution = (
        df[col].mean() / df["c2p_time"].mean()
    ) * 100

    print(f"{col}: {contribution:.2f}%")
