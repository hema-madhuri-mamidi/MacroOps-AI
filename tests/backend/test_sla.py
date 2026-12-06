
from src.backend.app.data_loader import load_all_datasets
from src.backend.app.sla import get_sla_summary, get_sla_orders


def test_sla_summary():
    datasets = load_all_datasets()
    summary = get_sla_summary(datasets)

    assert summary["total_orders"] == 1200
    assert summary["delivered_orders"] == 1137
    assert summary["on_time_delivered"] == 1031
    assert summary["delivered_late"] == 106
    assert summary["total_breached"] == 120
    assert summary["active_at_risk"] == 6
    assert summary["active_breached"] == 4
    assert summary["sla_compliance_rate"] == 90.68


def test_active_at_risk_filter():
    datasets = load_all_datasets()

    results = get_sla_orders(
        datasets,
        status="At Risk",
        active_only=True,
    )

    assert len(results) == 6
    assert all(row["order_status"] == "In Progress" for row in results)


def test_store_filter():
    datasets = load_all_datasets()

    results = get_sla_orders(
        datasets,
        store_id="ST001",
    )

    assert all(row["store_id"] == "ST001" for row in results)


def test_breached_orders_filter():
    datasets = load_all_datasets()

    results = get_sla_orders(
        datasets,
        status="Breached",
    )

    assert len(results) == 120
