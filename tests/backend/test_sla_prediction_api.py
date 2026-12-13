from copy import deepcopy

import pandas as pd
from fastapi.testclient import TestClient

from src.backend.app import main
from src.backend.app import sla_prediction


def active_order(order_id="ORD_ACTIVE"):
    return {
        "order_id": order_id,
        "store_id": "ST001",
        "order_time": "2026-10-01T10:00:00+05:30",
        "promised_delivery_time": "2026-10-01T10:30:00+05:30",
        "current_stage": "Out for Delivery",
        "order_status": "In Progress",
        "sla_status": "On Time",
        "pick_start": "2026-10-01T10:02:00+05:30",
        "pick_end": "2026-10-01T10:08:00+05:30",
        "pack_start": "2026-10-01T10:08:00+05:30",
        "pack_end": "2026-10-01T10:12:00+05:30",
        "assignment_time": "2026-10-01T10:14:00+05:30",
        "pickup_time": "2026-10-01T10:16:00+05:30",
    }


def prediction_datasets():
    return {
        "orders": pd.DataFrame([
            active_order(),
            active_order("ORD_UNAVAILABLE"),
            active_order("ORD_DELIVERED"),
            active_order("ORD_CANCELLED"),
            active_order("ORD_FAILED"),
        ]),
        "picking": pd.DataFrame([{
            "order_id": "ORD_ACTIVE",
            "pick_start": "2026-10-01T10:02:00+05:30",
            "pick_end": "2026-10-01T10:08:00+05:30",
        }]),
        "packing": pd.DataFrame([{
            "order_id": "ORD_ACTIVE",
            "pack_start": "2026-10-01T10:08:00+05:30",
            "pack_end": "2026-10-01T10:12:00+05:30",
        }]),
        "delivery_rider": pd.DataFrame([{
            "order_id": "ORD_ACTIVE",
            "assignment_time": "2026-10-01T10:14:00+05:30",
            "pickup_time": "2026-10-01T10:16:00+05:30",
        }]),
    }


def configure_api(monkeypatch, datasets, exceptions=None):
    monkeypatch.setattr(main, "get_datasets", lambda: datasets)
    monkeypatch.setattr(
        main,
        "list_exceptions",
        lambda: [] if exceptions is None else exceptions,
    )
    return TestClient(main.app)


def test_successful_endpoint_response_preserves_scorer_contract(monkeypatch):
    datasets = prediction_datasets()
    datasets["orders"].loc[
        datasets["orders"]["order_id"] == "ORD_UNAVAILABLE",
        "promised_delivery_time",
    ] = None
    datasets["orders"].loc[
        datasets["orders"]["order_id"] == "ORD_DELIVERED",
        "order_status",
    ] = "Delivered"
    datasets["orders"].loc[
        datasets["orders"]["order_id"] == "ORD_CANCELLED",
        "order_status",
    ] = "Cancelled"
    datasets["orders"].loc[
        datasets["orders"]["order_id"] == "ORD_FAILED",
        "order_status",
    ] = "Delivery Failed"
    client = configure_api(monkeypatch, datasets)

    response = client.get(
        "/api/sla/predictions",
        params={"as_of": "2026-10-01T10:20:00+05:30"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["data_context"] == {
        "classification": "synthetic_snapshot",
        "live_operations": False,
        "as_of": "2026-10-01T10:20:00+05:30",
    }
    assert body["summary"] == {
        "total_orders": 5,
        "evaluated_orders": 2,
        "available": 1,
        "unavailable": 1,
        "excluded": 3,
        "excluded_by_status": {
            "Delivered": 1,
            "Cancelled": 1,
            "Delivery Failed": 1,
        },
    }
    assert body["predictions"][0]["prediction_status"] == "available"
    assert body["predictions"][0]["risk"] in {"low", "medium", "high"}
    assert body["predictions"][0]["score"] == (
        body["predictions"][0]["risk_score"]
    )
    assert "raw_score" in body["predictions"][0]
    assert "score_clipped" in body["predictions"][0]
    assert body["predictions"][1]["prediction_status"] == "unavailable"
    assert body["predictions"][1]["score"] is None
    assert body["predictions"][2]["prediction_status"] == "excluded"
    assert body["predictions"][3]["prediction_status"] == "excluded"
    assert body["predictions"][4]["prediction_status"] == "excluded"
    assert "scoring_definitions" in body
    assert "warnings" in body


def test_endpoint_uses_latest_valid_order_time_when_as_of_is_omitted(
    monkeypatch,
):
    datasets = prediction_datasets()
    client = configure_api(monkeypatch, datasets)

    response = client.get("/api/sla/predictions")

    assert response.status_code == 200
    body = response.json()
    assert body["data_context"]["as_of"] == (
        "2026-10-01T10:00:00+05:30"
    )
    assert body["summary"]["total_orders"] == 5


def test_naive_order_times_use_project_timezone_for_automatic_as_of(
    monkeypatch,
):
    datasets = prediction_datasets()
    datasets["orders"]["order_time"] = [
        "2026-10-01T10:00:00",
        "2026-10-01T10:10:00",
        "2026-10-01T10:20:00",
        "2026-10-01T10:30:00",
        "2026-10-01T10:40:00",
    ]
    client = configure_api(monkeypatch, datasets)

    response = client.get("/api/sla/predictions")

    assert response.status_code == 200
    body = response.json()
    assert body["data_context"]["as_of"] == (
        "2026-10-01T10:40:00+05:30"
    )


def test_invalid_as_of_returns_scorer_unavailable_response(monkeypatch):
    datasets = prediction_datasets()
    client = configure_api(monkeypatch, datasets)

    response = client.get(
        "/api/sla/predictions",
        params={"as_of": "not-a-timestamp"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["data_context"]["as_of"] is None
    assert body["predictions"] == []
    assert body["summary"] == {
        "total_orders": 0,
        "evaluated_orders": 0,
        "available": 0,
        "unavailable": 0,
        "excluded": 0,
        "excluded_by_status": {},
    }
    assert body["warnings"] == [
        "The prediction timestamp is missing or invalid."
    ]


def test_empty_orders_dataset_returns_unavailable_response(monkeypatch):
    datasets = {
        "orders": pd.DataFrame(columns=["order_id", "order_time"]),
        "picking": pd.DataFrame(),
        "packing": pd.DataFrame(),
        "delivery_rider": pd.DataFrame(),
    }
    client = configure_api(monkeypatch, datasets)

    response = client.get("/api/sla/predictions")

    assert response.status_code == 200
    body = response.json()
    assert body["data_context"]["as_of"] is None
    assert body["predictions"] == []
    assert body["summary"]["total_orders"] == 0
    assert body["warnings"] == [
        "The prediction timestamp is missing or invalid."
    ]


def test_missing_orders_dataset_returns_unavailable_response(monkeypatch):
    datasets = {
        "picking": pd.DataFrame(),
        "packing": pd.DataFrame(),
        "delivery_rider": pd.DataFrame(),
    }
    client = configure_api(monkeypatch, datasets)

    response = client.get(
        "/api/sla/predictions",
        params={"as_of": "2026-10-01T10:20:00+05:30"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["predictions"] == []
    assert body["warnings"] == ["orders source is unavailable."]


def test_sla_prediction_does_not_mutate_datasets_or_exception_records(
    monkeypatch,
):
    datasets = prediction_datasets()
    exceptions = [{
        "order_id": "ORD_ACTIVE",
        "category": "Picking Delay",
        "detected_at": "2026-10-01T10:10:00+05:30",
    }]
    before = {
        name: frame.copy(deep=True)
        for name, frame in datasets.items()
    }
    before_exceptions = deepcopy(exceptions)
    client = configure_api(monkeypatch, datasets, exceptions)

    response = client.get(
        "/api/sla/predictions",
        params={"as_of": "2026-10-01T10:20:00+05:30"},
    )

    assert response.status_code == 200
    for name, frame in datasets.items():
        pd.testing.assert_frame_equal(frame, before[name])
    assert exceptions == before_exceptions


def test_api_calculates_benchmarks_once_per_request(monkeypatch):
    datasets = prediction_datasets()
    original = sla_prediction._historical_duration_benchmarks
    call_count = 0

    def counted_benchmarks(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(
        sla_prediction,
        "_historical_duration_benchmarks",
        counted_benchmarks,
    )
    client = configure_api(monkeypatch, datasets)

    response = client.get(
        "/api/sla/predictions",
        params={"as_of": "2026-10-01T10:20:00+05:30"},
    )

    assert response.status_code == 200
    assert call_count == 1


def test_existing_sla_endpoints_remain_unchanged(monkeypatch):
    datasets = prediction_datasets()
    client = configure_api(monkeypatch, datasets)

    summary_response = client.get("/api/sla/summary")
    orders_response = client.get("/api/sla/orders")

    assert summary_response.status_code == 200
    assert summary_response.json()["total_orders"] == 5
    assert summary_response.json()["active_orders"] == 5
    assert orders_response.status_code == 200
    assert len(orders_response.json()) == 5
