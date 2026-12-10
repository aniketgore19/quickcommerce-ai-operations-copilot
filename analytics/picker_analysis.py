from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "quickcommerce.db"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

MIN_ORDERS_PER_PICKER = 30
# Project-defined investigation threshold, not an industry benchmark.
SLOW_PICKING_THRESHOLD_MIN = 0.50


def load_picker_data():
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    query = """
        SELECT
            o.order_id, o.pod_id, o.order_created_at, o.order_status,
            o.item_count, e.picker_id, e.assigned_at,
            e.picking_started_at, e.picking_completed_at, e.qr_scanned_at
        FROM orders AS o
        INNER JOIN order_events AS e ON o.order_id = e.order_id
        WHERE o.order_status = 'Completed'
    """

    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(query, conn)

    if df.empty:
        raise ValueError("No completed orders with picker events were found.")

    timestamp_columns = [
        "order_created_at", "assigned_at", "picking_started_at",
        "picking_completed_at", "qr_scanned_at"
    ]
    for column in timestamp_columns:
        df[column] = pd.to_datetime(df[column], errors="coerce")

    df["item_count"] = pd.to_numeric(df["item_count"], errors="coerce")
    df = df.dropna(subset=[
        "picker_id", "item_count", "order_created_at", "assigned_at",
        "picking_started_at", "picking_completed_at", "qr_scanned_at"
    ]).copy()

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

    duration_columns = [
        "assignment_delay", "pre_pick_wait", "picking_duration",
        "post_picking_delay", "c2p_time"
    ]
    df = df[(df[duration_columns] >= 0).all(axis=1)].copy()

    if df.empty:
        raise ValueError("No valid completed-order duration records remain.")
    return df


def add_complexity_adjustment(df):
    """
    Fit a simple linear baseline: picking_duration = intercept +
    slope * item_count. Positive residuals indicate slower-than-expected
    picking after accounting for order item count.
    """
    if df["item_count"].nunique() < 2:
        raise ValueError("At least two distinct item_count values are required.")

    slope, intercept = np.polyfit(
        df["item_count"].astype(float),
        df["picking_duration"].astype(float),
        1
    )

    df = df.copy()
    df["expected_picking_duration"] = (
        intercept + slope * df["item_count"]
    ).clip(lower=0.01)
    df["picking_time_residual"] = (
        df["picking_duration"] - df["expected_picking_duration"]
    )
    df["actual_vs_expected_pct"] = (
        df["picking_time_residual"] / df["expected_picking_duration"]
    ) * 100
    df["picking_minutes_per_item"] = (
        df["picking_duration"] / df["item_count"].replace(0, np.nan)
    )
    return df, slope, intercept


def build_picker_report(df):
    report = df.groupby("picker_id").agg(
        orders_handled=("order_id", "nunique"),
        avg_c2p=("c2p_time", "mean"),
        median_c2p=("c2p_time", "median"),
        avg_picking_duration=("picking_duration", "mean"),
        avg_items=("item_count", "mean"),
        avg_picking_minutes_per_item=("picking_minutes_per_item", "mean"),
        avg_expected_picking_duration=("expected_picking_duration", "mean"),
        avg_picking_residual=("picking_time_residual", "mean"),
        avg_actual_vs_expected_pct=("actual_vs_expected_pct", "mean"),
        avg_assignment_delay=("assignment_delay", "mean"),
        avg_pre_pick_wait=("pre_pick_wait", "mean"),
        avg_post_picking_delay=("post_picking_delay", "mean")
    )

    report = report[
        report["orders_handled"] >= MIN_ORDERS_PER_PICKER
    ].copy()
    if report.empty:
        raise ValueError(
            "No pickers meet MIN_ORDERS_PER_PICKER. Reduce the threshold."
        )

    report["complexity_adjusted_status"] = np.where(
        report["avg_picking_residual"] > SLOW_PICKING_THRESHOLD_MIN,
        "Needs Investigation",
        "Within Expected Range"
    )
    report["c2p_vs_overall"] = report["avg_c2p"] - df["c2p_time"].mean()
    return report.sort_values("avg_picking_residual", ascending=False)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading completed-order and picker data...")
    df = load_picker_data()
    print(f"Valid completed orders analyzed: {len(df):,}")
    print(f"Unique pickers in data: {df['picker_id'].nunique():,}")

    df, slope, intercept = add_complexity_adjustment(df)
    report = build_picker_report(df)

    print("\n========== OVERALL PICKER BASELINE ==========")
    print(f"Average C2P: {df['c2p_time'].mean():.2f} minutes")
    print(f"Average picking duration: {df['picking_duration'].mean():.2f} minutes")
    print(
        "Expected picking-time model: "
        f"{intercept:.3f} + ({slope:.3f} × item_count)"
    )
    print(
        "Investigation threshold: "
        f"{SLOW_PICKING_THRESHOLD_MIN:.2f} minutes above expected "
        "(project-defined rule)"
    )

    columns = [
        "orders_handled", "avg_c2p", "avg_picking_duration", "avg_items",
        "avg_picking_minutes_per_item", "avg_picking_residual",
        "avg_actual_vs_expected_pct", "complexity_adjusted_status"
    ]
    print("\n========== COMPLEXITY-ADJUSTED PICKER ANALYSIS ==========")
    print(report[columns].round(2).to_string())

    picker_path = OUTPUT_DIR / "picker_performance_analysis.csv"
    report.reset_index().to_csv(picker_path, index=False)

    order_path = OUTPUT_DIR / "order_complexity_adjustment.csv"
    df[[
        "order_id", "picker_id", "pod_id", "item_count",
        "picking_duration", "expected_picking_duration",
        "picking_time_residual", "actual_vs_expected_pct", "c2p_time"
    ]].to_csv(order_path, index=False)

    print("\nReports saved successfully:")
    print(f"- {picker_path}")
    print(f"- {order_path}")
    print("\nPICKER ANALYSIS COMPLETED!")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}")
        sys.exit(1)