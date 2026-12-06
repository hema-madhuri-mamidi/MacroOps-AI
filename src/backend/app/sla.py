
import pandas as pd


ACTIVE_ORDER_STATUS = "In Progress"


def get_sla_summary(datasets: dict[str, pd.DataFrame]) -> dict:
    orders = datasets["orders"].copy()

    delivered = orders[orders["order_status"] == "Delivered"]
    active = orders[orders["order_status"] == ACTIVE_ORDER_STATUS]

    on_time_delivered = delivered[
        delivered["sla_status"] == "On Time"
    ]

    active_at_risk = active[
        active["sla_status"] == "At Risk"
    ]

    active_breached = active[
        active["sla_status"] == "Breached"
    ]

    historical_breached = orders[
        orders["sla_status"] == "Breached"
    ]

    return {
        "total_orders": int(len(orders)),
        "delivered_orders": int(len(delivered)),
        "on_time_delivered": int(len(on_time_delivered)),
        "delivered_late": int(
            (delivered["sla_status"] == "Breached").sum()
        ),
        "total_breached": int(len(historical_breached)),
        "active_orders": int(len(active)),
        "active_at_risk": int(len(active_at_risk)),
        "active_breached": int(len(active_breached)),
        "sla_compliance_rate": round(
            len(on_time_delivered) / len(delivered) * 100, 2
        ) if len(delivered) else 0,
    }


def get_sla_orders(
    datasets: dict[str, pd.DataFrame],
    status: str | None = None,
    store_id: str | None = None,
    current_stage: str | None = None,
    active_only: bool = False,
) -> list[dict]:
    orders = datasets["orders"].copy()

    if status:
        orders = orders[
            orders["sla_status"].str.casefold() == status.casefold()
        ]

    if store_id:
        orders = orders[
            orders["store_id"].str.casefold() == store_id.casefold()
        ]

    if current_stage:
        orders = orders[
            orders["current_stage"].str.casefold()
            == current_stage.casefold()
        ]

    if active_only:
        orders = orders[
            orders["order_status"] == ACTIVE_ORDER_STATUS
        ]

    # Replace pandas NaN values with JSON-compatible None.
    orders = orders.astype(object).where(pd.notna(orders), None)

    return orders.to_dict(orient="records")
