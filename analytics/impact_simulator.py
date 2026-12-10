
import sqlite3
import pandas as pd
from pathlib import Path


# ------------------------------------------------
# 1. PROJECT CONFIGURATION
# ------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "quickcommerce.db"

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PEAK_HOURS = list(range(7, 12)) + list(range(18, 24))


# ------------------------------------------------
# 2. LOAD COMPLETED ORDER DATA
# ------------------------------------------------

def load_data():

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

    # Actual C2P time

    df["c2p_time"] = (
        df["qr_scanned_at"] - df["order_created_at"]
    ).dt.total_seconds() / 60

    # Identify peak-hour orders

    df["order_hour"] = df["order_created_at"].dt.hour

    df["is_peak"] = df["order_hour"].isin(PEAK_HOURS)

    # Validate process components

    component_columns = [
        "assignment_delay",
        "pre_pick_wait",
        "picking_duration",
        "post_picking_delay"
    ]

    if df[component_columns].isna().any().any():
        raise ValueError("Missing process timestamps found.")

    if (df[component_columns] < 0).any().any():
        raise ValueError("Negative process duration found.")

    return df


# ------------------------------------------------
# 3. CALCULATE C2P
# ------------------------------------------------

def calculate_c2p(df):

    df = df.copy()

    df["c2p_time"] = (
        df["assignment_delay"]
        + df["pre_pick_wait"]
        + df["picking_duration"]
        + df["post_picking_delay"]
    )

    return df


# ------------------------------------------------
# 4. APPLY IMPROVEMENT SCENARIOS
# ------------------------------------------------

def apply_reduction(df, column, reduction, condition=None):

    df = df.copy()

    if condition is None:
        df[column] = df[column] * (1 - reduction)

    else:
        df.loc[condition, column] = (
            df.loc[condition, column] * (1 - reduction)
        )

    return df


# ------------------------------------------------
# 5. GENERATE SCENARIOS
# ------------------------------------------------

def generate_scenarios(df):

    scenarios = {}

    # Baseline

    scenarios["Baseline"] = calculate_c2p(df)

    # Scenario 1: Better SKU slotting
    # Assumption: 10% reduction in picking duration

    slotting = apply_reduction(
        df,
        "picking_duration",
        0.10
    )

    scenarios["SKU Slotting"] = calculate_c2p(slotting)

    # Scenario 2: Peak-hour staffing
    # Assumption: 20% reduction in assignment delay
    # for peak-hour orders only

    peak_staffing = apply_reduction(
        df,
        "assignment_delay",
        0.20,
        df["is_peak"]
    )

    scenarios["Peak Staffing"] = calculate_c2p(peak_staffing)

    # Scenario 3: Better process coordination
    # Assumption: 15% reduction in waiting delays

    coordination = df.copy()

    coordination = apply_reduction(
        coordination,
        "pre_pick_wait",
        0.15
    )

    coordination = apply_reduction(
        coordination,
        "post_picking_delay",
        0.15
    )

    scenarios["Process Coordination"] = calculate_c2p(
        coordination
    )

    # Scenario 4: Combined improvement

    combined = df.copy()

    combined = apply_reduction(
        combined,
        "picking_duration",
        0.10
    )

    combined = apply_reduction(
        combined,
        "assignment_delay",
        0.20,
        combined["is_peak"]
    )

    combined = apply_reduction(
        combined,
        "pre_pick_wait",
        0.15
    )

    combined = apply_reduction(
        combined,
        "post_picking_delay",
        0.15
    )

    scenarios["Combined Improvement"] = calculate_c2p(
        combined
    )

    return scenarios


# ------------------------------------------------
# 6. COMPARE SCENARIOS
# ------------------------------------------------

def compare_scenarios(scenarios):

    baseline = scenarios["Baseline"]

    baseline_avg = baseline["c2p_time"].mean()

    results = []

    for scenario_name, scenario_df in scenarios.items():

        avg_c2p = scenario_df["c2p_time"].mean()

        median_c2p = scenario_df["c2p_time"].median()

        p90_c2p = scenario_df["c2p_time"].quantile(0.90)

        avg_time_saved = baseline_avg - avg_c2p

        reduction_percentage = (
            avg_time_saved / baseline_avg
        ) * 100 if baseline_avg else 0

        total_order_minutes_saved = (
            baseline["c2p_time"].sum()
            - scenario_df["c2p_time"].sum()
        )

        results.append({
            "scenario": scenario_name,
            "avg_c2p": round(avg_c2p, 2),
            "median_c2p": round(median_c2p, 2),
            "p90_c2p": round(p90_c2p, 2),
            "avg_time_saved": round(avg_time_saved, 2),
            "reduction_percentage": round(
                reduction_percentage, 2
            ),
            "total_order_minutes_saved": round(
                total_order_minutes_saved, 2
            )
        })

    return pd.DataFrame(results)


# ------------------------------------------------
# 7. DISPLAY RESULTS
# ------------------------------------------------

def display_results(results):

    print("\n========== C2P IMPROVEMENT SIMULATOR ==========")

    print(results.to_string(index=False))

    baseline = results.loc[
        results["scenario"] == "Baseline"
    ].iloc[0]

    combined = results.loc[
        results["scenario"] == "Combined Improvement"
    ].iloc[0]

    print("\n========== COMBINED IMPACT ==========")

    print(
        f"Baseline Average C2P: "
        f"{baseline['avg_c2p']:.2f} minutes"
    )

    print(
        f"Projected Average C2P: "
        f"{combined['avg_c2p']:.2f} minutes"
    )

    print(
        f"Average Time Saved per Order: "
        f"{combined['avg_time_saved']:.2f} minutes"
    )

    print(
        f"Projected C2P Reduction: "
        f"{combined['reduction_percentage']:.2f}%"
    )

    print(
        f"Total Order Processing Time Saved: "
        f"{combined['total_order_minutes_saved'] / 60:.2f} "
        f"aggregate minutes-to-hours equivalent"
    )


# ------------------------------------------------
# 8. MAIN EXECUTION
# ------------------------------------------------

def main():

    print("Loading operational data...")

    df = load_data()

    print(f"Total completed orders: {len(df):,}")

    print("\nGenerating improvement scenarios...")

    scenarios = generate_scenarios(df)

    results = compare_scenarios(scenarios)

    display_results(results)

    # Save scenario summary

    results.to_csv(
        OUTPUT_DIR / "impact_simulation_summary.csv",
        index=False
    )

    # Save order-level scenario results

    order_results = pd.DataFrame({
        "order_id": df["order_id"],
        "baseline_c2p": scenarios["Baseline"]["c2p_time"],
        "slotting_c2p": scenarios["SKU Slotting"]["c2p_time"],
        "peak_staffing_c2p": scenarios["Peak Staffing"]["c2p_time"],
        "coordination_c2p": scenarios["Process Coordination"]["c2p_time"],
        "combined_c2p": scenarios["Combined Improvement"]["c2p_time"]
    })

    order_results.to_csv(
        OUTPUT_DIR / "impact_simulation_orders.csv",
        index=False
    )

    print("\nSimulation reports saved successfully!")
    print("Location: data/processed/")


if __name__ == "__main__":
    main()