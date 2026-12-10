

import sqlite3
import pandas as pd
from pathlib import Path

# Database connection
BASE_DIR = Path(__file__).resolve().parents[1]
DB_PATH = BASE_DIR / "data" / "quickcommerce.db"

conn = sqlite3.connect(DB_PATH)

# Extract order-level operational data
query = """
SELECT
    o.order_id,
    o.pod_id,
    o.order_created_at,
    e.picker_id,
    e.assigned_at,
    e.picking_started_at,
    e.picking_completed_at,
    e.qr_scanned_at,

    (julianday(e.assigned_at) -
     julianday(o.order_created_at)) * 1440
        AS assignment_delay,

    (julianday(e.picking_started_at) -
     julianday(e.assigned_at)) * 1440
        AS pre_pick_wait,

    (julianday(e.picking_completed_at) -
     julianday(e.picking_started_at)) * 1440
        AS picking_duration,

    (julianday(e.qr_scanned_at) -
     julianday(e.picking_completed_at)) * 1440
        AS post_picking_delay,

    (julianday(e.qr_scanned_at) -
     julianday(o.order_created_at)) * 1440
        AS c2p_time

FROM orders o
JOIN order_events e
    ON o.order_id = e.order_id

WHERE o.order_status = 'Completed'
"""

df = pd.read_sql_query(query, conn)
conn.close()

# Remove invalid records, if any
metric_columns = [
    "assignment_delay",
    "pre_pick_wait",
    "picking_duration",
    "post_picking_delay",
    "c2p_time"
]

df = df.dropna(subset=metric_columns)

# KPI calculations
print("\n========== C2P KPI SUMMARY ==========")

print(f"Total completed orders: {len(df):,}")

print(f"Average C2P: {df['c2p_time'].mean():.2f} minutes")

print(f"Median C2P: {df['c2p_time'].median():.2f} minutes")

print(f"P90 C2P: {df['c2p_time'].quantile(0.90):.2f} minutes")

print("\n========== PROCESS BREAKDOWN ==========")

for metric in metric_columns[:-1]:
    print(
        f"{metric}: {df[metric].mean():.2f} minutes"
    )

print("\n========== POD-WISE C2P ==========")

pod_analysis = (
    df.groupby("pod_id")["c2p_time"]
    .agg(["count", "mean", "median"])
    .round(2)
)

print(pod_analysis)

# Save the order-level analysis
OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df.to_csv(
    OUTPUT_DIR / "c2p_analysis.csv",
    index=False
)

pod_analysis.to_csv(
    OUTPUT_DIR / "pod_c2p_analysis.csv"
)

print("\nKPI ENGINE EXECUTED SUCCESSFULLY!")
