
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"


def load_report(filename):
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Report not found: {filename}")

    return pd.read_csv(path)


def get_overall_performance():

    df = load_report("impact_simulation_summary.csv")

    baseline = df[df["scenario"] == "Baseline"].iloc[0]
    combined = df[
        df["scenario"] == "Combined Improvement"
    ].iloc[0]

    return {
        "completed_orders": 14566,
        "baseline_c2p": float(baseline["avg_c2p"]),
        "projected_c2p": float(combined["avg_c2p"]),
        "projected_reduction_percentage": float(
            combined["reduction_percentage"]
        ),
        "average_time_saved_per_order": float(
            combined["avg_time_saved"]
        )
    }


def get_process_bottlenecks():

    df = load_report("component_bottlenecks.csv")

    return df.to_dict(orient="records")


def get_pod_bottlenecks():

    df = load_report("pod_bottlenecks.csv")

    return (
        df.sort_values("avg_c2p", ascending=False)
        .head(5)
        .to_dict(orient="records")
    )


def get_hourly_bottlenecks():

    df = load_report("hourly_bottlenecks.csv")

    return (
        df.sort_values("avg_c2p", ascending=False)
        .head(5)
        .to_dict(orient="records")
    )



def get_picker_bottlenecks():

    df = load_report("picker_performance_analysis.csv")

    # Focus on pickers flagged by the complexity-adjusted analysis.
    flagged = df[
        df["complexity_adjusted_status"] == "Needs Investigation"
    ].copy()

    # Rank by excess picking time compared with expected time.
    flagged = flagged.sort_values(
        "avg_picking_residual",
        ascending=False
    )

    return flagged.head(10).to_dict(orient="records")


def get_sku_insights():

    df = load_report("sku_analysis.csv")

    return (
        df.sort_values(
            "daily_avg_sales",
            ascending=False
        )
        .head(10)
        .to_dict(orient="records")
    )


# Quick testing

if __name__ == "__main__":

    print("\nOVERALL PERFORMANCE")
    print(get_overall_performance())

    print("\nPROCESS BOTTLENECKS")
    print(get_process_bottlenecks())

    print("\nTOP POD BOTTLENECKS")
    print(get_pod_bottlenecks())

    print("\nTOP HOURLY BOTTLENECKS")
    print(get_hourly_bottlenecks())

    print("\nPICKER BOTTLENECKS")
    print(get_picker_bottlenecks())

    print("\nSKU INSIGHTS")
    print(get_sku_insights())