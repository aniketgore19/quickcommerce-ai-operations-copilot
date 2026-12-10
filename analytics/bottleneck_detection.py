

import sqlite3
import pandas as pd
from pathlib import Path

# ------------------------------------------------
# 1. PROJECT PATHS AND DATABASE CONNECTION
# ------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "quickcommerce.db"

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

conn = sqlite3.connect(DB_PATH)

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

# ------------------------------------------------
# 2. DATA PREPARATION
# ------------------------------------------------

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

df["order_hour"] = df["order_created_at"].dt.hour

df["period"] = df["order_hour"].apply(
    lambda h: "Peak" if 7 <= h < 12 or 18 <= h < 24
    else "Non-Peak"
)

# ------------------------------------------------
# 3. OVERALL BOTTLENECK ANALYSIS
# ------------------------------------------------

components = [
    "assignment_delay",
    "pre_pick_wait",
    "picking_duration",
    "post_picking_delay"
]

component_analysis = df[components].mean().to_frame(
    name="average_minutes"
)

component_analysis["share_of_c2p"] = (
    component_analysis["average_minutes"]
    / df["c2p_time"].mean()
) * 100

component_analysis = component_analysis.round(2)

dominant_component = component_analysis[
    "average_minutes"
].idxmax()

overall_avg_c2p = df["c2p_time"].mean()
overall_p90_c2p = df["c2p_time"].quantile(0.90)

print("\n========== OVERALL BOTTLENECK ==========")
print(f"Total completed orders: {len(df):,}")
print(f"Average C2P: {overall_avg_c2p:.2f} minutes")
print(f"P90 C2P: {overall_p90_c2p:.2f} minutes")
print(f"Major bottleneck: {dominant_component}")

print("\n========== PROCESS COMPONENT BREAKDOWN ==========")
print(component_analysis)

# ------------------------------------------------
# 4. POD-WISE BOTTLENECK DETECTION
# ------------------------------------------------

pod_analysis = df.groupby("pod_id").agg(
    total_orders=("order_id", "count"),
    avg_c2p=("c2p_time", "mean"),
    p90_c2p=("c2p_time", lambda x: x.quantile(0.90)),
    avg_assignment_delay=("assignment_delay", "mean"),
    avg_pre_pick_wait=("pre_pick_wait", "mean"),
    avg_picking_duration=("picking_duration", "mean"),
    avg_post_picking_delay=("post_picking_delay", "mean")
).round(2)

def classify_pod_performance(c2p):
    if c2p > overall_avg_c2p * 1.10:
        return "High Bottleneck"
    elif c2p > overall_avg_c2p:
        return "Moderate Bottleneck"
    else:
        return "Normal"

pod_analysis["status"] = pod_analysis["avg_c2p"].apply(
    classify_pod_performance
)

pod_analysis = pod_analysis.sort_values(
    "avg_c2p", ascending=False
)

print("\n========== POD BOTTLENECKS ==========")
print(pod_analysis)

# ------------------------------------------------
# 5. HOURLY BOTTLENECK DETECTION
# ------------------------------------------------

hourly_analysis = df.groupby("order_hour").agg(
    total_orders=("order_id", "count"),
    avg_c2p=("c2p_time", "mean"),
    p90_c2p=("c2p_time", lambda x: x.quantile(0.90)),
    avg_assignment_delay=("assignment_delay", "mean"),
    avg_pre_pick_wait=("pre_pick_wait", "mean"),
    avg_picking_duration=("picking_duration", "mean"),
    avg_post_picking_delay=("post_picking_delay", "mean")
).round(2)

hourly_analysis = hourly_analysis.sort_values(
    "avg_c2p", ascending=False
)

print("\n========== WORST C2P HOURS ==========")
print(hourly_analysis.head(10))

# ------------------------------------------------
# 6. PEAK VS NON-PEAK BOTTLENECKS
# ------------------------------------------------

peak_analysis = df.groupby("period").agg(
    total_orders=("order_id", "count"),
    avg_c2p=("c2p_time", "mean"),
    avg_assignment_delay=("assignment_delay", "mean"),
    avg_pre_pick_wait=("pre_pick_wait", "mean"),
    avg_picking_duration=("picking_duration", "mean"),
    avg_post_picking_delay=("post_picking_delay", "mean")
).round(2)

print("\n========== PEAK VS NON-PEAK ==========")
print(peak_analysis)

# ------------------------------------------------
# 7. PICKER BOTTLENECK DETECTION
# ------------------------------------------------

picker_analysis = df.groupby("picker_id").agg(
    orders_handled=("order_id", "count"),
    avg_c2p=("c2p_time", "mean"),
    avg_picking_duration=("picking_duration", "mean"),
    avg_items=("item_count", "mean")
).round(2)

# Consider pickers who handled at least 30 orders
picker_analysis = picker_analysis[
    picker_analysis["orders_handled"] >= 30
]

picker_analysis["status"] = picker_analysis["avg_c2p"].apply(
    lambda x: "Above Overall Average"
    if x > overall_avg_c2p
    else "Within Overall Average"
)

picker_analysis = picker_analysis.sort_values(
    "avg_c2p", ascending=False
)

print("\n========== PICKER BOTTLENECKS ==========")
print(picker_analysis)

# ------------------------------------------------
# 8. ORDER COMPLEXITY BOTTLENECKS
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
    avg_picking_duration=("picking_duration", "mean"),
    avg_assignment_delay=("assignment_delay", "mean")
).round(2)

print("\n========== ORDER COMPLEXITY BOTTLENECKS ==========")
print(complexity_analysis)

# ------------------------------------------------
# 9. RULE-BASED OPERATIONAL RECOMMENDATIONS
# ------------------------------------------------

recommendations = []

# Identify the largest overall process component
if dominant_component == "assignment_delay":
    recommendations.append(
        "Assignment delay is the largest C2P component. "
        "Review order allocation and picker availability."
    )

elif dominant_component == "pre_pick_wait":
    recommendations.append(
        "Pre-pick wait is the largest component. "
        "Investigate delays between assignment and picking start."
    )

elif dominant_component == "picking_duration":
    recommendations.append(
        "Picking duration is the largest component. "
        "Review SKU slotting, picker routes and order complexity."
    )

elif dominant_component == "post_picking_delay":
    recommendations.append(
        "Post-picking delay is the largest component. "
        "Review QR scanning and pigeon-hole handover processes."
    )

# Peak-hour comparison
if (
    "Peak" in peak_analysis.index
    and "Non-Peak" in peak_analysis.index
):
    peak_c2p = peak_analysis.loc["Peak", "avg_c2p"]
    non_peak_c2p = peak_analysis.loc["Non-Peak", "avg_c2p"]

    if peak_c2p > non_peak_c2p:
        recommendations.append(
            "C2P is higher during peak hours. "
            "Review peak-hour staffing and picker allocation."
        )

# Identify high-C2P PODs
high_c2p_pods = pod_analysis[
    pod_analysis["avg_c2p"] > overall_avg_c2p
].index.tolist()

if high_c2p_pods:
    recommendations.append(
        "Prioritise POD-level investigation for: "
        + ", ".join(high_c2p_pods)
    )

# Identify complex orders
if (
    "Very Large" in complexity_analysis.index
    and complexity_analysis.loc["Very Large", "avg_c2p"]
    > overall_avg_c2p
):
    recommendations.append(
        "Very large orders have above-average C2P. "
        "Review batching, picker routing and SKU placement."
    )

print("\n========== OPERATIONAL RECOMMENDATIONS ==========")

for i, recommendation in enumerate(recommendations, 1):
    print(f"{i}. {recommendation}")

# ------------------------------------------------
# 10. SAVE OUTPUT FILES
# ------------------------------------------------

component_analysis.to_csv(
    OUTPUT_DIR / "component_bottlenecks.csv"
)

pod_analysis.to_csv(
    OUTPUT_DIR / "pod_bottlenecks.csv"
)

hourly_analysis.to_csv(
    OUTPUT_DIR / "hourly_bottlenecks.csv"
)

peak_analysis.to_csv(
    OUTPUT_DIR / "peak_bottlenecks.csv"
)

picker_analysis.to_csv(
    OUTPUT_DIR / "picker_bottlenecks.csv"
)

complexity_analysis.to_csv(
    OUTPUT_DIR / "complexity_bottlenecks.csv"
)

recommendation_df = pd.DataFrame({
    "recommendation": recommendations
})

recommendation_df.to_csv(
    OUTPUT_DIR / "operational_recommendations.csv",
    index=False
)

print("\nAll bottleneck reports saved successfully!")
print("BOTTLENECK DETECTION COMPLETED!")
