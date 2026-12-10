

import numpy as np
import pandas as pd
import sqlite3
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

np.random.seed(42)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
DB_PATH = DATA_DIR / "quickcommerce.db"

RAW_DIR.mkdir(parents=True, exist_ok=True)

N_ORDERS = 15000
N_SKUS = 500
N_PICKERS = 50
N_PODS = 10
N_DAYS = 30

START_DATE = pd.Timestamp("2026-10-01")

# --------------------------------------------------
# 2. SKU MASTER
# --------------------------------------------------

categories = [
    "Chips", "Biscuits", "Beverages", "Water",
    "Ice Cream", "FNV", "Chocolates", "Dairy",
    "Household"
]

sku_master = pd.DataFrame({
    "sku_id": [f"SKU{i:04d}" for i in range(1, N_SKUS + 1)],
    "category": np.random.choice(categories, N_SKUS),
    "demand_frequency": np.random.lognormal(2, 1, N_SKUS),
    "unit_cost": np.random.uniform(10, 300, N_SKUS).round(2),
    "location": np.random.choice(
        [f"ZONE-{i}" for i in range(1, 11)], N_SKUS
    )
})

sku_master = sku_master.sort_values(
    "demand_frequency", ascending=False
).reset_index(drop=True)

sku_master["abc_class"] = np.where(
    sku_master["demand_frequency"].cumsum()
    / sku_master["demand_frequency"].sum() <= 0.80, "A",
    np.where(
        sku_master["demand_frequency"].cumsum()
        / sku_master["demand_frequency"].sum() <= 0.95,
        "B", "C"
    )
)

# --------------------------------------------------
# 3. PICKER MASTER
# --------------------------------------------------

picker_master = pd.DataFrame({
    "picker_id": [f"P{i:03d}" for i in range(1, N_PICKERS + 1)],
    "experience": np.random.choice(
        ["Beginner", "Intermediate", "Expert"],
        N_PICKERS, p=[0.25, 0.50, 0.25]
    ),
    "shift": np.random.choice(
        ["Morning", "Evening", "Night"], N_PICKERS
    )
})

speed_map = {
    "Beginner": 1.30,
    "Intermediate": 1.00,
    "Expert": 0.80
}

picker_master["speed_factor"] = (
    picker_master["experience"].map(speed_map)
)

# --------------------------------------------------
# 4. ORDERS
# --------------------------------------------------

hours = np.arange(7, 24)
weights = np.array([
    1, 1.2, 1.5, 1.8, 1.5, 1.2, 1,
    0.8, 0.8, 1, 1.3, 1.8, 2.2,
    2.4, 2.2, 1.8, 1.3
])
weights = weights / weights.sum()

order_dates = START_DATE + pd.to_timedelta(
    np.random.randint(0, N_DAYS, N_ORDERS), unit="D"
)

order_hours = np.random.choice(
    hours, N_ORDERS, p=weights
)

order_minutes = np.random.randint(0, 60, N_ORDERS)

created_at = (
    order_dates
    + pd.to_timedelta(order_hours, unit="h")
    + pd.to_timedelta(order_minutes, unit="m")
)

orders = pd.DataFrame({
    "order_id": [f"ORD{i:06d}" for i in range(1, N_ORDERS + 1)],
    "pod_id": np.random.choice(
        [f"POD{i:02d}" for i in range(1, N_PODS + 1)],
        N_ORDERS
    ),
    "order_created_at": created_at,
    "order_status": np.random.choice(
        ["Completed", "Cancelled"],
        N_ORDERS, p=[0.97, 0.03]
    ),
    "item_count": np.random.randint(1, 13, N_ORDERS)
})

orders = orders.sort_values(
    "order_created_at"
).reset_index(drop=True)

# --------------------------------------------------
# 5. ORDER ITEMS
# --------------------------------------------------

sku_probabilities = (
    sku_master["demand_frequency"]
    / sku_master["demand_frequency"].sum()
).to_numpy()

order_item_rows = []

for _, order in orders.iterrows():
    selected_skus = np.random.choice(
        sku_master["sku_id"].to_numpy(),
        size=int(order["item_count"]),
        replace=True,
        p=sku_probabilities
    )

    for sku in selected_skus:
        order_item_rows.append({
            "order_id": order["order_id"],
            "sku_id": sku,
            "quantity": np.random.randint(1, 4)
        })

order_items = pd.DataFrame(order_item_rows)

# --------------------------------------------------
# 6. ORDER EVENTS
# --------------------------------------------------

completed_orders = orders[
    orders["order_status"] == "Completed"
].copy()

picker_ids = np.random.choice(
    picker_master["picker_id"],
    len(completed_orders)
)

picker_speed = (
    picker_master.set_index("picker_id")["speed_factor"]
)

event_rows = []

for (_, order), picker_id in zip(
    completed_orders.iterrows(), picker_ids
):

    created = order["order_created_at"]
    speed = picker_speed.loc[picker_id]

    hour = created.hour
    peak_penalty = 1.5 if hour in [8, 9, 10, 19, 20, 21] else 0

    assignment_delay = np.random.gamma(2, 0.7) + peak_penalty
    pre_picking_wait = np.random.uniform(0.2, 1.5)

    picking_duration = (
        order["item_count"] * 1.1 * speed
        + np.random.uniform(1, 4)
        + peak_penalty
    )

    post_picking_delay = np.random.uniform(0.2, 1.5)

    assigned = created + pd.Timedelta(
        minutes=assignment_delay
    )

    picking_started = assigned + pd.Timedelta(
        minutes=pre_picking_wait
    )

    picking_completed = picking_started + pd.Timedelta(
        minutes=picking_duration
    )

    qr_scanned = picking_completed + pd.Timedelta(
        minutes=post_picking_delay
    )

    event_rows.append({
        "order_id": order["order_id"],
        "picker_id": picker_id,
        "assigned_at": assigned,
        "picking_started_at": picking_started,
        "picking_completed_at": picking_completed,
        "qr_scanned_at": qr_scanned
    })

order_events = pd.DataFrame(event_rows)

# --------------------------------------------------
# 7. INVENTORY
# --------------------------------------------------


# --------------------------------------------------
# 7. INVENTORY - DAILY INVENTORY HISTORY
# --------------------------------------------------

# Calculate actual synthetic demand from completed orders.
completed_sales = order_items.merge(
    orders[["order_id", "order_created_at", "order_status"]],
    on="order_id",
    how="inner"
)

completed_sales = completed_sales[
    completed_sales["order_status"] == "Completed"
].copy()

completed_sales["sales_date"] = (
    completed_sales["order_created_at"].dt.normalize()
)

daily_sku_demand = (
    completed_sales.groupby(["sku_id", "sales_date"])["quantity"]
    .sum()
    .to_dict()
)

replenishment_frequency_map = {
    "FNV": 2,
    "Chips": 1,
    "Biscuits": 1,
    "Beverages": 1,
    "Water": 1,
    "Ice Cream": 1,
    "Chocolates": 1,
    "Dairy": 2,
    "Household": 1
}

inventory_rows = []

for _, sku in sku_master.iterrows():

    sku_id = sku["sku_id"]
    category = sku["category"]

    replenishment_frequency = (
        replenishment_frequency_map[category]
    )

    # Average daily demand for this SKU.
    sku_daily_demand = [
        daily_sku_demand.get(
            (sku_id, START_DATE + pd.Timedelta(days=day)),
            0
        )
        for day in range(N_DAYS)
    ]

    avg_daily_demand = np.mean(sku_daily_demand)

    # Initial stock: approximately 1-2 days of demand.
    opening_stock = max(
        20,
        int(avg_daily_demand * np.random.uniform(1, 2))
    )

    # Target stock level: approximately 2 days of demand.
    target_stock = max(
        30,
        int(avg_daily_demand * 2)
    )

    for day in range(N_DAYS):

        inventory_date = (
            START_DATE + pd.Timedelta(days=day)
        )

        daily_demand = sku_daily_demand[day]

        # Stock available at the beginning of the day.
        daily_opening_stock = opening_stock

        # Stockout occurs if demand exceeds available stock.
        stockout_flag = int(
            daily_demand > daily_opening_stock
        )

        # Remaining stock after demand.
        closing_stock = max(
            0,
            daily_opening_stock - daily_demand
        )

        inventory_rows.append({
            "sku_id": sku_id,
            "category": category,
            "inventory_date": inventory_date,
            "opening_stock": daily_opening_stock,
            "closing_stock": closing_stock,
            "stockout_flag": stockout_flag,
            "replenishment_frequency": replenishment_frequency
        })

        # Replenishment is assumed to happen at the end of the day.
        # It becomes available as opening stock the following day.
        replenishment_qty = max(
            0,
            target_stock - closing_stock
        )

        opening_stock = closing_stock + replenishment_qty

inventory = pd.DataFrame(inventory_rows)

print(
    f"Inventory history generated: {len(inventory):,} records"
)


# --------------------------------------------------
# 8. REPLENISHMENT
# --------------------------------------------------

replenishment = pd.DataFrame({
    "replenishment_id": [
        f"REP{i:05d}" for i in range(1, 3001)
    ],
    "sku_id": np.random.choice(
        sku_master["sku_id"], 3000
    ),
    "pod_id": np.random.choice(
        [f"POD{i:02d}" for i in range(1, N_PODS + 1)],
        3000
    ),
    "replenishment_qty": np.random.randint(10, 101, 3000),
    "replenishment_date": (
        START_DATE
        + pd.to_timedelta(
            np.random.randint(0, N_DAYS, 3000), unit="D"
        )
    )
})

# --------------------------------------------------
# 9. EXPORT CSV FILES AND SQLITE DATABASE
# --------------------------------------------------

tables = {
    "orders": orders,
    "order_items": order_items,
    "order_events": order_events,
    "sku_master": sku_master,
    "picker_master": picker_master,
    "inventory": inventory,
    "replenishment": replenishment
}

with sqlite3.connect(DB_PATH) as conn:

    for table_name, dataframe in tables.items():

        dataframe.to_csv(
            RAW_DIR / f"{table_name}.csv",
            index=False
        )

        dataframe.to_sql(
            table_name,
            conn,
            if_exists="replace",
            index=False
        )

        print(
            f"{table_name}: {len(dataframe):,} records generated"
        )

print("\nDATA GENERATION COMPLETED!")
print(f"CSV files location: {RAW_DIR}")
print(f"SQLite database: {DB_PATH}")
