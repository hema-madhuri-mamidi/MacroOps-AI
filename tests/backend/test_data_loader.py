
from src.backend.app.data_loader import (
    load_all_datasets,
    validate_datasets,
)
from src.backend.app.kpis import calculate_kpis


def test_all_datasets_load():
    datasets = load_all_datasets()

    assert len(datasets) == 11
    assert "orders" in datasets
    assert len(datasets["orders"]) == 1200

    validate_datasets(datasets)


def test_kpis_are_calculated():
    datasets = load_all_datasets()
    kpis = calculate_kpis(datasets)

    assert kpis["total_orders"] == 1200
    assert kpis["delivered_orders"] == 1137
    assert kpis["total_exceptions"] == 362
    assert 0 <= kpis["on_time_delivery_rate"] <= 100
