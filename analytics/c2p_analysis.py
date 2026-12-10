

import sqlite3
import pandas as pd
from pathlib import Path

# Project database path
BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "quickcommerce.db"

# Connect to database
conn = sqlite3.connect(DB_PATH)

# Fetch orders and order events
query = """
SELECT
    o.order_id,
    o.pod_id,
    o.order_created_at,
    o.item_count,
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

# Convert timestamps
timestamp_columns = [
    "order_created_at",
    "assigned_at",
    "picking_started_at",
    "picking_completed_at",
    "qr_scanned_at"
]

for col in timestamp_columns:
    df[col] = pd.to_datetime(df[col])

# Calculate process durations in minutes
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

# Extract order hour
df["order_hour"] = df["order_created_at"].dt.hour

# Classify peak hours
df["period"] = df["order_hour"].apply(
    lambda h: "Peak" if 7 <= h < 12 or 18 <= h < 24
    else "Non-Peak"
)

# ------------------------------------------------
# 1. POD-WISE ANALYSIS
# ------------------------------------------------

pod_analysis = df.groupby("pod_id").agg(
    total_orders=("order_id", "count"),
    avg_c2p=("c2p_time", "mean"),
    median_c2p=("c2p_time", "median"),
    p90_c2p=("c2p_time", lambda x: x.quantile(0.90))
).round(2)

print("\n========== POD-WISE ANALYSIS ==========")
print(pod_analysis.sort_values("avg_c2p", ascending=False))

# ------------------------------------------------
# 2. HOURLY ANALYSIS
# ------------------------------------------------

hourly_analysis = df.groupby("order_hour").agg(
    total_orders=("order_id", "count"),
    avg_c2p=("c2p_time", "mean"),
    avg_picking_time=("picking_duration", "mean")
).round(2)

print("\n========== HOURLY ANALYSIS ==========")
print(hourly_analysis)

# ------------------------------------------------
# 3. PICKER PRODUCTIVITY
# ------------------------------------------------

picker_analysis = df.groupby("picker_id").agg(
    orders_handled=("order_id", "count"),
    avg_c2p=("c2p_time", "mean"),
    avg_picking_time=("picking_duration", "mean"),
    avg_items=("item_count", "mean")
).round(2)

picker_analysis["orders_per_hour"] = (
    60 / picker_analysis["avg_picking_time"]
).round(2)

print("\n========== PICKER PRODUCTIVITY ==========")
print(
    picker_analysis[picker_analysis["orders_handled"] >= 30]
    .sort_values("avg_picking_time", ascending=False)
)

# ------------------------------------------------
# 4. ORDER COMPLEXITY ANALYSIS
# ------------------------------------------------

df["order_size"] = pd.cut(
    df["item_count"],
    bins=[0, 3, 6, 10, float("inf")],
    labels=["Small", "Medium", "Large", "Very Large"]
)

complexity_analysis = df.groupby(
    "order_size", observed=True
).agg(
    total_orders=("order_id", "count"),
    avg_c2p=("c2p_time", "mean"),
    avg_picking_time=("picking_duration", "mean")
).round(2)

print("\n========== ORDER COMPLEXITY ==========")
print(complexity_analysis)

# ------------------------------------------------
# 5. PEAK VS NON-PEAK ANALYSIS
# ------------------------------------------------

peak_analysis = df.groupby("period").agg(
    total_orders=("order_id", "count"),
    avg_c2p=("c2p_time", "mean"),
    avg_picking_time=("picking_duration", "mean"),
    avg_assignment_delay=("assignment_delay", "mean")
).round(2)

print("\n========== PEAK VS NON-PEAK ==========")
print(peak_analysis)

# ------------------------------------------------
# 6. SAVE OUTPUTS
# ------------------------------------------------

output_dir = BASE_DIR / "data" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

pod_analysis.to_csv(output_dir / "pod_analysis.csv")
hourly_analysis.to_csv(output_dir / "hourly_analysis.csv")
picker_analysis.to_csv(output_dir / "picker_analysis.csv")
complexity_analysis.to_csv(output_dir / "complexity_analysis.csv")
peak_analysis.to_csv(output_dir / "peak_analysis.csv")

print("\nAll analysis files saved in data/processed/")
print("C2P ANALYSIS COMPLETED SUCCESSFULLY!")
