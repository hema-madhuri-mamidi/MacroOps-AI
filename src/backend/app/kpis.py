
import pandas as pd


def calculate_kpis(datasets: dict[str, pd.DataFrame]) -> dict:
    """Calculate the initial operational KPIs."""

    orders = datasets["orders"].copy()
    picking = datasets["picking"].copy()
    packing = datasets["packing"].copy()
    inventory = datasets["inventory"].copy()
    exceptions = datasets["exceptions"].copy()

    # Convert timestamps
    orders["order_time"] = pd.to_datetime(orders["order_time"], errors="coerce")
    orders["promised_delivery_time"] = pd.to_datetime(
        orders["promised_delivery_time"], errors="coerce"
    )

    delivered = orders[orders["order_status"] == "Delivered"]
    non_cancelled = orders[orders["order_status"] != "Cancelled"]

    on_time_delivered = delivered[delivered["sla_status"] == "On Time"]

    # Picking duration in minutes
    picking["pick_start"] = pd.to_datetime(picking["pick_start"], errors="coerce")
    picking["pick_end"] = pd.to_datetime(picking["pick_end"], errors="coerce")

    picking_duration = (
        picking["pick_end"] - picking["pick_start"]
    ).dt.total_seconds() / 60

    # Packing duration in minutes
    packing["pack_start"] = pd.to_datetime(packing["pack_start"], errors="coerce")
    packing["pack_end"] = pd.to_datetime(packing["pack_end"], errors="coerce")

    packing_duration = (
        packing["pack_end"] - packing["pack_start"]
    ).dt.total_seconds() / 60

    # Inventory mismatch
    inventory_mismatches = (
        inventory["system_stock"] != inventory["counted_shelf_stock"]
    )

    # Unresolved exceptions
    unresolved = exceptions[
        ~exceptions["status"].isin(["Resolved", "Resolved/Closed"])
    ]

    return {
        "total_orders": int(len(orders)),
        "delivered_orders": int(len(delivered)),
        "cancelled_orders": int(
            (orders["order_status"] == "Cancelled").sum()
        ),
        "sla_breached_orders": int(
            (orders["sla_status"] == "Breached").sum()
        ),
        "sla_at_risk_orders": int(
            (orders["sla_status"] == "At Risk").sum()
        ),
        "on_time_delivery_rate": round(
            len(on_time_delivered) / len(delivered) * 100, 2
        ) if len(delivered) else 0,
        "average_picking_time_minutes": round(
            picking_duration.mean(), 2
        ),
        "average_packing_time_minutes": round(
            packing_duration.mean(), 2
        ),
        "inventory_mismatch_count": int(inventory_mismatches.sum()),
        "inventory_mismatch_rate": round(
            inventory_mismatches.mean() * 100, 2
        ),
        "total_exceptions": int(len(exceptions)),
        "unresolved_exceptions": int(len(unresolved)),
    }
