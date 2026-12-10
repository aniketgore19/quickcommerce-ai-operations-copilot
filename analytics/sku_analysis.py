from pathlib import Path
import sys

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# 1. CONFIGURATION AND PATHS
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Project-defined thresholds; adjust after operational validation.
FAST_MOVING_UNITS_PER_DAY = 1.5
MEDIUM_MOVING_UNITS_PER_DAY = 0.5
X_CV_MAX = 0.50
Y_CV_MAX = 1.00
MEDIUM_STOCKOUT_RATE = 10.0
HIGH_STOCKOUT_RATE = 20.0


# ---------------------------------------------------------------------
# 2. LOAD AND VALIDATE SOURCE DATA
# ---------------------------------------------------------------------

def load_data():
    required_files = [
        "orders.csv",
        "order_items.csv",
        "sku_master.csv",
        "inventory.csv",
    ]

    missing = [name for name in required_files if not (DATA_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing source file(s) in data/raw: " + ", ".join(missing)
        )

    orders = pd.read_csv(DATA_DIR / "orders.csv")
    order_items = pd.read_csv(DATA_DIR / "order_items.csv")
    sku_master = pd.read_csv(DATA_DIR / "sku_master.csv")
    inventory = pd.read_csv(DATA_DIR / "inventory.csv")

    required_columns = {
        "orders": {"order_id", "order_created_at", "order_status"},
        "order_items": {"order_id", "sku_id", "quantity"},
        "sku_master": {
            "sku_id", "category", "demand_frequency",
            "unit_cost", "location", "abc_class"
        },
        "inventory": {
            "sku_id", "category", "inventory_date", "opening_stock",
            "closing_stock", "stockout_flag", "replenishment_frequency"
        },
    }

    datasets = {
        "orders": orders,
        "order_items": order_items,
        "sku_master": sku_master,
        "inventory": inventory,
    }

    for name, required in required_columns.items():
        missing_columns = required - set(datasets[name].columns)
        if missing_columns:
            raise ValueError(
                f"{name}.csv is missing columns: {sorted(missing_columns)}"
            )

    orders["order_created_at"] = pd.to_datetime(
        orders["order_created_at"], errors="coerce"
    )
    inventory["inventory_date"] = pd.to_datetime(
        inventory["inventory_date"], errors="coerce"
    )

    for column in ["quantity"]:
        order_items[column] = pd.to_numeric(
            order_items[column], errors="coerce"
        )

    for column in ["unit_cost"]:
        sku_master[column] = pd.to_numeric(
            sku_master[column], errors="coerce"
        )

    for column in [
        "opening_stock", "closing_stock", "stockout_flag",
        "replenishment_frequency"
    ]:
        inventory[column] = pd.to_numeric(
            inventory[column], errors="coerce"
        )

    return orders, order_items, sku_master, inventory


# ---------------------------------------------------------------------
# 3. COMPLETED-ORDER DEMAND AND SKU SALES
# ---------------------------------------------------------------------

def calculate_sku_demand(orders, order_items, sku_master):
    completed_orders = orders[
        orders["order_status"].astype(str).str.strip().str.lower()
        == "completed"
    ].copy()

    completed_orders = completed_orders.dropna(
        subset=["order_id", "order_created_at"]
    )

    if completed_orders.empty:
        raise ValueError("No completed orders with valid timestamps were found.")

    # Merge only completed orders so cancelled-order lines do not count as demand.
    sales = order_items.merge(
        completed_orders[["order_id", "order_created_at"]],
        on="order_id",
        how="inner",
        validate="many_to_one",
    )

    sales = sales.dropna(subset=["sku_id", "quantity", "order_created_at"])
    sales = sales[sales["quantity"] > 0].copy()

    if sales.empty:
        raise ValueError("No valid order-item demand records were found.")

    # Include every calendar day in the observed completed-order period,
    # including days with zero demand for a given SKU.
    start_date = completed_orders["order_created_at"].min().normalize()
    end_date = completed_orders["order_created_at"].max().normalize()
    date_index = pd.date_range(start_date, end_date, freq="D")
    total_days = len(date_index)

    sales["demand_date"] = sales["order_created_at"].dt.normalize()

    sku_sales = sales.groupby("sku_id").agg(
        total_units_sold=("quantity", "sum"),
        total_orders=("order_id", "nunique"),
    )

    # Cost-valued demand is a proxy for inventory consumption value.
    sales = sales.merge(
        sku_master[["sku_id", "unit_cost"]],
        on="sku_id",
        how="left",
        validate="many_to_one",
    )
    sales["estimated_cost_value"] = sales["quantity"] * sales["unit_cost"]

    sku_value = sales.groupby("sku_id").agg(
        estimated_cost_value=("estimated_cost_value", "sum")
    )

    daily_demand = (
        sales.groupby(["sku_id", "demand_date"])["quantity"]
        .sum()
        .unstack(fill_value=0)
        .reindex(columns=date_index, fill_value=0)
    )

    daily_stats = pd.DataFrame(index=daily_demand.index)
    daily_stats["daily_avg_sales"] = daily_demand.mean(axis=1)
    daily_stats["daily_demand_std"] = daily_demand.std(axis=1, ddof=0)
    daily_stats["demand_cv"] = np.where(
        daily_stats["daily_avg_sales"] > 0,
        daily_stats["daily_demand_std"] / daily_stats["daily_avg_sales"],
        np.nan,
    )
    daily_stats["active_demand_days"] = (daily_demand > 0).sum(axis=1)

    result = (
        sku_master.merge(sku_sales, on="sku_id", how="left")
        .merge(sku_value, on="sku_id", how="left")
        .merge(daily_stats.reset_index(names="sku_id"), on="sku_id", how="left")
    )

    numeric_fill = [
        "total_units_sold", "total_orders", "estimated_cost_value",
        "daily_avg_sales", "daily_demand_std", "active_demand_days"
    ]
    result[numeric_fill] = result[numeric_fill].fillna(0)

    result["total_units_sold"] = result["total_units_sold"].astype(int)
    result["total_orders"] = result["total_orders"].astype(int)
    result["active_demand_days"] = result["active_demand_days"].astype(int)
    result["observed_demand_days"] = total_days

    result["movement_class"] = pd.cut(
        result["daily_avg_sales"],
        bins=[
            -np.inf,
            MEDIUM_MOVING_UNITS_PER_DAY,
            FAST_MOVING_UNITS_PER_DAY,
            np.inf,
        ],
        labels=["Slow Moving", "Medium Moving", "Fast Moving"],
        right=True,
    ).astype("object")

    # No observed demand -> Slow Moving.
    result.loc[result["daily_avg_sales"] == 0, "movement_class"] = "Slow Moving"

    result["xyz_class"] = np.select(
        [
            result["demand_cv"].notna() & (result["demand_cv"] <= X_CV_MAX),
            result["demand_cv"].notna()
            & (result["demand_cv"] > X_CV_MAX)
            & (result["demand_cv"] <= Y_CV_MAX),
        ],
        ["X", "Y"],
        default="Z",
    )

    return result, sales, total_days


# ---------------------------------------------------------------------
# 4. ABC ANALYSIS BASED ON COST-VALUED DEMAND
# ---------------------------------------------------------------------

def add_abc_classification(sku_analysis):
    df = sku_analysis.copy()
    total_value = df["estimated_cost_value"].sum()

    if total_value <= 0:
        df["sales_value_contribution"] = 0.0
        df["cumulative_value_contribution"] = 0.0
        df["abc_value_class"] = "C"
        return df

    df = df.sort_values(
        "estimated_cost_value", ascending=False
    ).reset_index(drop=True)

    df["sales_value_contribution"] = (
        df["estimated_cost_value"] / total_value
    )
    df["cumulative_value_contribution"] = (
        df["sales_value_contribution"].cumsum()
    )

    # Assign the SKU that crosses a threshold to the class whose
    # cumulative boundary it crosses, using cumulative value before
    # the current SKU.
    cumulative_before = (
        df["cumulative_value_contribution"]
        - df["sales_value_contribution"]
    )

    df["abc_value_class"] = np.select(
        [
            cumulative_before < 0.80,
            cumulative_before < 0.95,
        ],
        ["A", "B"],
        default="C",
    )

    return df


# ---------------------------------------------------------------------
# 5. INVENTORY AND STOCKOUT ANALYSIS
# ---------------------------------------------------------------------

def calculate_stockout_metrics(inventory):
    inventory = inventory.dropna(
        subset=["sku_id", "inventory_date"]
    ).copy()

    if inventory.empty:
        raise ValueError("No valid inventory snapshot records were found.")

    inventory["stockout_flag"] = (
        inventory["stockout_flag"].fillna(0).clip(lower=0)
    )

    stockout = inventory.groupby("sku_id").agg(
        total_inventory_days=("inventory_date", "nunique"),
        stockout_days=("stockout_flag", "sum"),
        avg_opening_stock=("opening_stock", "mean"),
        avg_closing_stock=("closing_stock", "mean"),
        avg_replenishment_frequency=("replenishment_frequency", "mean"),
    ).reset_index()

    stockout["stockout_rate"] = np.where(
        stockout["total_inventory_days"] > 0,
        stockout["stockout_days"] / stockout["total_inventory_days"] * 100,
        0,
    )

    stockout["stockout_risk"] = np.select(
        [
            stockout["stockout_rate"] >= HIGH_STOCKOUT_RATE,
            stockout["stockout_rate"] >= MEDIUM_STOCKOUT_RATE,
        ],
        ["High Risk", "Medium Risk"],
        default="Low Risk",
    )

    return stockout


# ---------------------------------------------------------------------
# 6. SLOTting AND LOCATION OPPORTUNITIES
# ---------------------------------------------------------------------


def recommend_slotting(row):
    movement = row["movement_class"]
    risk = row["stockout_risk"]
    segment = row["abc_xyz_segment"]

    # Stockout risk takes priority over normal slotting decisions.
    if risk == "High Risk":
        return "Urgent replenishment and availability review"

    if risk == "Medium Risk":
        return "Review safety stock and replenishment frequency"

    # ABC-XYZ based recommendations.
    recommendations = {
        "AX": "Prime picking location + frequent availability monitoring",
        "AY": "Accessible picking location + demand monitoring",
        "AZ": "Review safety stock + flexible replenishment",
        "BX": "Standard picking location + periodic review",
        "BY": "Monitor demand variability + adjust replenishment",
        "BZ": "Controlled inventory + replenishment review",
        "CX": "Peripheral location + basic replenishment",
        "CY": "Moderate stock control + periodic review",
        "CZ": "Minimise excess inventory + demand-based replenishment"
    }

    # Movement-based fallback for any unclassified segment.
    if segment in recommendations:
        return recommendations[segment]

    if movement == "Fast Moving":
        return "Prioritise prime-picking zone"

    if movement == "Medium Moving":
        return "Secondary picking zone"

    return "Peripheral storage candidate"



def build_location_opportunities(df):
    result = df.copy()

    # Priority based on ABC-XYZ classification.
    priority_map = {
        "AX": "Very High",
        "AY": "High",
        "AZ": "Very High",
        "BX": "Medium",
        "BY": "Medium",
        "BZ": "Medium",
        "CX": "Low",
        "CY": "Low",
        "CZ": "Low"
    }

    result["location_priority"] = (
        result["abc_xyz_segment"].map(priority_map)
    )

    # Upgrade priority where stockout risk is elevated.
    result.loc[
        result["stockout_risk"] == "High Risk",
        "location_priority"
    ] = "Very High"

    result.loc[
        result["stockout_risk"] == "Medium Risk",
        "location_priority"
    ] = result.loc[
        result["stockout_risk"] == "Medium Risk",
        "location_priority"
    ].replace({
        "Low": "Medium",
        "Medium": "High",
        "High": "Very High"
    })

    result["location_review_flag"] = np.where(
        result["location_priority"].isin(["Very High", "High"]),
        "Review current location for pick accessibility",
        "No immediate location priority"
    )

    result["current_location"] = result["location"]

    result["recommended_location_type"] = result.apply(
        recommend_slotting,
        axis=1
    )

    return result


# ---------------------------------------------------------------------
# 7. CATEGORY ANALYSIS
# ---------------------------------------------------------------------

def build_category_analysis(sku_analysis):
    category = sku_analysis.groupby(
        "category", observed=True
    ).agg(
        total_skus=("sku_id", "nunique"),
        total_units_sold=("total_units_sold", "sum"),
        estimated_cost_value=("estimated_cost_value", "sum"),
        avg_daily_sales_per_sku=("daily_avg_sales", "mean"),
        avg_stockout_rate=("stockout_rate", "mean"),
        high_stockout_skus=(
            "stockout_risk",
            lambda values: (values == "High Risk").sum(),
        ),
        fast_moving_skus=(
            "movement_class",
            lambda values: (values == "Fast Moving").sum(),
        ),
    ).reset_index()

    return category.sort_values("total_units_sold", ascending=False)


# ---------------------------------------------------------------------
# 8. MAIN
# ---------------------------------------------------------------------

def main():
    print("Loading SKU, order and inventory datasets...")
    orders, order_items, sku_master, inventory = load_data()
    print("All datasets loaded successfully!")

    sku_analysis, completed_sales, total_days = calculate_sku_demand(
        orders, order_items, sku_master
    )

    sku_analysis = add_abc_classification(sku_analysis)
    # Create ABC-XYZ segment before generating recommendations.
    sku_analysis["abc_xyz_segment"] = (
        sku_analysis["abc_value_class"].astype(str)
        + sku_analysis["xyz_class"].astype(str)
    )

    stockout_analysis = calculate_stockout_metrics(inventory)

    sku_analysis = sku_analysis.merge(
        stockout_analysis,
        on="sku_id",
        how="left",
        validate="one_to_one",
    )

    numeric_columns = [
        "total_inventory_days", "stockout_days", "avg_opening_stock",
        "avg_closing_stock", "avg_replenishment_frequency", "stockout_rate",
    ]
    sku_analysis[numeric_columns] = sku_analysis[numeric_columns].fillna(0)
    sku_analysis["stockout_risk"] = (
        sku_analysis["stockout_risk"].fillna("Low Risk")
    )

    sku_analysis["slotting_recommendation"] = sku_analysis.apply(
        recommend_slotting, axis=1
    )

    sku_analysis = build_location_opportunities(sku_analysis)
    category_analysis = build_category_analysis(sku_analysis)


    # -------------------------------------------------------------
    # Save outputs
    # -------------------------------------------------------------

    sku_analysis.to_csv(
        OUTPUT_DIR / "sku_analysis.csv", index=False
    )
    category_analysis.to_csv(
        OUTPUT_DIR / "category_analysis.csv", index=False
    )
    stockout_analysis.to_csv(
        OUTPUT_DIR / "stockout_analysis.csv", index=False
    )

    slotting_columns = [
        "sku_id", "category", "location", "current_location",
        "total_units_sold", "daily_avg_sales", "estimated_cost_value",
        "abc_value_class", "xyz_class", "abc_xyz_segment",
        "movement_class", "stockout_days", "stockout_rate",
        "stockout_risk", "slotting_recommendation",
        "location_priority",
        "location_review_flag", "recommended_location_type",
    ]
    sku_analysis[slotting_columns].to_csv(
        OUTPUT_DIR / "slotting_recommendations.csv", index=False
    )

    sku_analysis[
        [
            "sku_id", "category", "estimated_cost_value",
            "sales_value_contribution", "cumulative_value_contribution",
            "abc_value_class", "demand_cv", "xyz_class",
            "abc_xyz_segment", "daily_avg_sales", "active_demand_days",
        ]
    ].to_csv(OUTPUT_DIR / "abc_xyz_analysis.csv", index=False)

    sku_analysis[
        [
            "sku_id", "category", "location", "movement_class",
            "daily_avg_sales", "stockout_rate", "stockout_risk",
            "location_review_flag", "recommended_location_type",
        ]
    ].to_csv(
        OUTPUT_DIR / "sku_location_opportunities.csv", index=False
    )

    # -------------------------------------------------------------
    # Display summaries
    # -------------------------------------------------------------

    print("\n========== DEMAND ANALYSIS PERIOD ==========")
    print(f"Observed calendar days: {total_days}")
    print(f"Completed order lines analyzed: {len(completed_sales):,}")
    print(f"SKUs in master: {sku_analysis['sku_id'].nunique():,}")

    print("\n========== SKU MOVEMENT SUMMARY ==========")
    print(sku_analysis["movement_class"].value_counts(dropna=False).to_string())

    print("\n========== ABC VALUE CLASSIFICATION ==========")
    print(sku_analysis["abc_value_class"].value_counts().to_string())

    print("\n========== XYZ DEMAND VARIABILITY ==========")
    print(sku_analysis["xyz_class"].value_counts().to_string())

    print("\n========== ABC-XYZ SEGMENTS ==========")
    print(sku_analysis["abc_xyz_segment"].value_counts().to_string())

    print("\n========== TOP 10 SKUs BY UNITS SOLD ==========")
    print(
        sku_analysis.nlargest(10, "total_units_sold")[
            [
                "sku_id", "category", "total_units_sold",
                "daily_avg_sales", "abc_value_class",
                "xyz_class", "movement_class",
            ]
        ].to_string(index=False)
    )

    print("\n========== TOP 10 STOCKOUT-PRONE SKUs ==========")
    print(
        sku_analysis.nlargest(10, "stockout_rate")[
            [
                "sku_id", "category", "stockout_days",
                "stockout_rate", "stockout_risk",
            ]
        ].to_string(index=False)
    )

    print("\n========== CATEGORY ANALYSIS ==========")
    print(category_analysis.to_string(index=False))

    print("\nAll SKU analysis files saved successfully!")
    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}")
        sys.exit(1)