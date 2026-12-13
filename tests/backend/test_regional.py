from copy import deepcopy

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.backend.app import main
from src.backend.app.regional import build_regional_cross_store


@pytest.fixture
def regional_datasets():
    return {
        "stores": pd.DataFrame([
            {
                "store_id": "ST001",
                "store_name": "Synthetic Store 001",
                "zone": "Zone_A",
                "pincode": "900001",
                "status": "Active",
            },
            {
                "store_id": "ST002",
                "store_name": "Synthetic Store 002",
                "zone": "Zone_A",
                "pincode": "900002",
                "status": "Active",
            },
            {
                "store_id": "ST003",
                "store_name": "Synthetic Store 003",
                "zone": "Zone_B",
                "pincode": "900003",
                "status": "Active",
            },
        ]),
        "orders": pd.DataFrame([
            {
                "order_id": "ORD_001",
                "store_id": "ST001",
                "order_status": "Delivered",
                "sla_status": "On Time",
            },
            {
                "order_id": "ORD_002",
                "store_id": "ST001",
                "order_status": "Delivered",
                "sla_status": "Breached",
            },
            {
                "order_id": "ORD_003",
                "store_id": "ST001",
                "order_status": "Cancelled",
                "sla_status": "Not Applicable",
            },
            {
                "order_id": "ORD_004",
                "store_id": "ST001",
                "order_status": "In Progress",
                "sla_status": "At Risk",
            },
            {
                "order_id": "ORD_005",
                "store_id": "ST001",
                "order_status": "In Progress",
                "sla_status": "Breached",
            },
            {
                "order_id": "ORD_006",
                "store_id": "ST002",
                "order_status": "Delivered",
                "sla_status": "On Time",
            },
            {
                "order_id": "ORD_007",
                "store_id": "ST002",
                "order_status": "Delivered",
                "sla_status": "On Time",
            },
            {
                "order_id": "ORD_008",
                "store_id": "ST002",
                "order_status": "In Progress",
                "sla_status": "At Risk",
            },
            {
                "order_id": "ORD_009",
                "store_id": "ST003",
                "order_status": "Delivered",
                "sla_status": "Breached",
            },
        ]),
        "picking": pd.DataFrame([
            {
                "order_id": "ORD_001",
                "pick_start": "2026-10-01T10:00:00+05:30",
                "pick_end": "2026-10-01T10:10:00+05:30",
                "mis_pick_flag": "True",
            },
            {
                "order_id": "ORD_002",
                "pick_start": "2026-10-01T10:00:00+05:30",
                "pick_end": "2026-10-01T10:20:00+05:30",
                "mis_pick_flag": "False",
            },
            {
                "order_id": "ORD_006",
                "pick_start": "2026-10-01T10:00:00+05:30",
                "pick_end": "2026-10-01T10:30:00+05:30",
                "mis_pick_flag": "False",
            },
            {
                "order_id": "ORD_007",
                "pick_start": "2026-10-01T10:00:00+05:30",
                "pick_end": "2026-10-01T10:40:00+05:30",
                "mis_pick_flag": "True",
            },
            {
                "order_id": "ORD_009",
                "pick_start": "2026-10-01T10:00:00+05:30",
                "pick_end": "2026-10-01T10:15:00+05:30",
                "mis_pick_flag": "False",
            },
        ]),
        "packing": pd.DataFrame([
            {
                "order_id": "ORD_001",
                "pack_start": "2026-10-01T10:00:00+05:30",
                "pack_end": "2026-10-01T10:05:00+05:30",
                "packing_issue_flag": "False",
            },
            {
                "order_id": "ORD_002",
                "pack_start": "2026-10-01T10:00:00+05:30",
                "pack_end": "2026-10-01T10:10:00+05:30",
                "packing_issue_flag": "True",
            },
            {
                "order_id": "ORD_006",
                "pack_start": "2026-10-01T10:00:00+05:30",
                "pack_end": "2026-10-01T10:15:00+05:30",
                "packing_issue_flag": "False",
            },
            {
                "order_id": "ORD_007",
                "pack_start": "2026-10-01T10:00:00+05:30",
                "pack_end": "2026-10-01T10:20:00+05:30",
                "packing_issue_flag": "True",
            },
        ]),
        "delivery_rider": pd.DataFrame([
            {
                "order_id": "ORD_001",
                "assignment_time": "2026-10-01T10:00:00+05:30",
                "delivery_time": "2026-10-01T10:10:00+05:30",
                "failed_attempt_flag": "False",
            },
            {
                "order_id": "ORD_002",
                "assignment_time": "2026-10-01T10:00:00+05:30",
                "delivery_time": "2026-10-01T10:20:00+05:30",
                "failed_attempt_flag": "True",
            },
            {
                "order_id": "ORD_006",
                "assignment_time": "2026-10-01T10:00:00+05:30",
                "delivery_time": "2026-10-01T10:30:00+05:30",
                "failed_attempt_flag": "False",
            },
            {
                "order_id": "ORD_007",
                "assignment_time": "2026-10-01T10:00:00+05:30",
                "delivery_time": "2026-10-01T10:40:00+05:30",
                "failed_attempt_flag": "True",
            },
        ]),
        "inventory": pd.DataFrame([
            {
                "store_id": "ST001",
                "system_stock": 10,
                "counted_shelf_stock": 9,
            },
            {
                "store_id": "ST001",
                "system_stock": 10,
                "counted_shelf_stock": 10,
            },
            {
                "store_id": "ST002",
                "system_stock": 10,
                "counted_shelf_stock": 10,
            },
            {
                "store_id": "ST003",
                "system_stock": 10,
                "counted_shelf_stock": 8,
            },
        ]),
    }


@pytest.fixture
def exception_records():
    return [
        {"store_id": "ST001", "status": "Open"},
        {"store_id": "ST001", "status": "resolved"},
        {"store_id": "ST001", "status": "Resolved/Closed"},
        {"store_id": "ST001", "status": "Pending Approval"},
        {"store_id": "ST002", "status": "OPEN"},
        {"store_id": "ST002", "status": "resolved"},
        {"store_id": "ST003", "status": "Under Investigation"},
    ]


def test_zone_filtering_and_regional_formulas(
    regional_datasets,
    exception_records,
):
    result = build_regional_cross_store(
        regional_datasets,
        exception_records,
        zone="zone_a",
    )

    assert result["selection"]["selected_store_ids"] == ["ST001", "ST002"]
    assert result["selection"]["empty_selection"] is False
    assert [store["store_id"] for store in result["stores"]] == [
        "ST001",
        "ST002",
    ]

    metrics = result["regional"]["metrics"]
    assert metrics["total_orders"]["value"] == 8
    assert metrics["delivered_orders"]["value"] == 4
    assert metrics["cancelled_orders"]["value"] == 1
    assert metrics["in_progress_orders"]["value"] == 3
    assert metrics["failed_delivery_orders"]["value"] == 0
    assert metrics["sla_compliance"]["value"] == 75.0
    assert metrics["sla_compliance"]["valid_record_count"] == 4
    assert metrics["historical_breached_orders"]["value"] == 2
    assert metrics["active_at_risk_orders"]["value"] == 2
    assert metrics["active_breached_orders"]["value"] == 1
    assert metrics["average_picking_time_minutes"]["value"] == 25.0
    assert metrics["average_picking_time_minutes"]["valid_record_count"] == 4
    assert metrics["mis_pick_count"]["value"] == 2
    assert metrics["mis_pick_rate"]["value"] == 50.0
    assert metrics["average_packing_time_minutes"]["value"] == 12.5
    assert metrics["packing_issue_count"]["value"] == 2
    assert metrics["packing_issue_rate"]["value"] == 50.0
    assert metrics["inventory_mismatch_count"]["value"] == 1
    assert metrics["inventory_mismatch_rate"]["value"] == 33.33
    assert metrics["average_assignment_to_delivery_minutes"]["value"] == 25.0
    assert metrics["failed_delivery_attempt_count"]["value"] == 2
    assert metrics["failed_delivery_attempt_rate"]["value"] == 50.0
    assert metrics["unresolved_exceptions"]["value"] == 3
    assert metrics["unresolved_exceptions"]["valid_record_count"] == 6


def test_failed_delivery_orders_are_aggregated_by_store(
    regional_datasets,
    exception_records,
):
    initial = build_regional_cross_store(
        regional_datasets,
        exception_records,
        zone="Zone_A",
    )
    assert initial["regional"]["metrics"]["failed_delivery_orders"]["value"] == 0
    assert initial["regional"]["metrics"]["failed_delivery_attempt_count"]["value"] == 2

    regional_datasets["orders"] = pd.concat(
        [
            regional_datasets["orders"],
            pd.DataFrame([
                {
                    "order_id": "ORD_FAILED_ST001",
                    "store_id": "ST001",
                    "order_status": "Delivery Failed",
                    "sla_status": "Breached",
                },
                {
                    "order_id": "ORD_FAILED_ST002",
                    "store_id": "ST002",
                    "order_status": "Delivery Failed",
                    "sla_status": "Breached",
                },
            ]),
        ],
        ignore_index=True,
    )

    result = build_regional_cross_store(
        regional_datasets,
        exception_records,
        zone="Zone_A",
    )
    store_metrics = {
        store["store_id"]: store["metrics"]
        for store in result["stores"]
    }

    assert store_metrics["ST001"]["failed_delivery_orders"]["value"] == 1
    assert store_metrics["ST002"]["failed_delivery_orders"]["value"] == 1
    assert result["regional"]["metrics"]["failed_delivery_orders"]["value"] == 2
    assert result["metric_definitions"]["failed_delivery_orders"][
        "formula"
    ] == 'count(order_status == "Delivery Failed")'


def test_multiple_store_filtering(
    regional_datasets,
    exception_records,
):
    result = build_regional_cross_store(
        regional_datasets,
        exception_records,
        store_ids=["ST001", "ST003"],
    )

    assert result["selection"]["selected_store_ids"] == ["ST001", "ST003"]
    assert result["regional"]["selected_store_count"] == 2
    assert result["regional"]["metrics"]["total_orders"]["value"] == 6


def test_unknown_and_duplicate_store_ids_are_explicit(
    regional_datasets,
    exception_records,
):
    result = build_regional_cross_store(
        regional_datasets,
        exception_records,
        store_ids=["ST001", "ST001", "UNKNOWN"],
    )

    assert result["selection"]["requested_store_ids"] == [
        "ST001",
        "ST001",
        "UNKNOWN",
    ]
    assert result["selection"]["duplicate_store_ids"] == ["ST001"]
    assert result["selection"]["unknown_store_ids"] == ["UNKNOWN"]
    assert result["selection"]["selected_store_ids"] == ["ST001"]
    assert "Unknown store IDs were ignored." in result["warnings"]
    assert "Duplicate store IDs were deduplicated." in result["warnings"]


def test_empty_selection_returns_unavailable_regional_metrics(
    regional_datasets,
    exception_records,
):
    result = build_regional_cross_store(
        regional_datasets,
        exception_records,
        store_ids=[],
    )

    assert result["selection"]["empty_selection"] is True
    assert result["selection"]["selected_store_count"] == 0
    assert result["stores"] == []
    assert result["regional"]["metrics"]["total_orders"] == {
        "value": None,
        "valid_record_count": 0,
        "source_record_count": 0,
        "available": False,
        "reason": "no_selected_stores",
    }


def test_missing_invalid_and_negative_durations_are_excluded(
    regional_datasets,
    exception_records,
):
    regional_datasets["picking"] = pd.DataFrame([
        {
            "order_id": "ORD_001",
            "pick_start": "2026-10-01T10:00:00+05:30",
            "pick_end": "2026-10-01T10:10:00+05:30",
            "mis_pick_flag": "true",
        },
        {
            "order_id": "ORD_001",
            "pick_start": None,
            "pick_end": "2026-10-01T10:20:00+05:30",
            "mis_pick_flag": "invalid",
        },
        {
            "order_id": "ORD_001",
            "pick_start": "not-a-date",
            "pick_end": "2026-10-01T10:20:00+05:30",
            "mis_pick_flag": "",
        },
        {
            "order_id": "ORD_001",
            "pick_start": "2026-10-01T10:20:00+05:30",
            "pick_end": "2026-10-01T10:10:00+05:30",
            "mis_pick_flag": "false",
        },
    ])

    result = build_regional_cross_store(
        regional_datasets,
        exception_records,
        store_ids=["ST001"],
    )
    metrics = result["regional"]["metrics"]

    assert metrics["average_picking_time_minutes"]["value"] == 10.0
    assert metrics["average_picking_time_minutes"]["valid_record_count"] == 1
    assert metrics["mis_pick_count"]["value"] == 1
    assert metrics["mis_pick_count"]["valid_record_count"] == 2
    assert metrics["mis_pick_rate"]["value"] == 50.0


def test_zero_denominator_metrics_are_unavailable(
    regional_datasets,
    exception_records,
):
    regional_datasets["orders"] = pd.DataFrame([
        {
            "order_id": "ORD_001",
            "store_id": "ST001",
            "order_status": "Cancelled",
            "sla_status": "Not Applicable",
        },
    ])

    result = build_regional_cross_store(
        regional_datasets,
        exception_records,
        store_ids=["ST001"],
    )
    metrics = result["regional"]["metrics"]

    assert metrics["sla_compliance"]["value"] is None
    assert metrics["sla_compliance"]["available"] is False
    assert metrics["sla_compliance"]["reason"] == "zero_denominator"


def test_missing_dataset_marks_affected_metrics_unavailable(
    regional_datasets,
    exception_records,
):
    regional_datasets.pop("picking")

    result = build_regional_cross_store(
        regional_datasets,
        exception_records,
        store_ids=["ST001"],
    )

    assert result["sources"]["picking"]["available"] is False
    assert result["sources"]["picking"]["reason"] == "source_data_missing"
    assert result["regional"]["metrics"]["average_picking_time_minutes"] == {
        "value": None,
        "valid_record_count": 0,
        "source_record_count": 0,
        "available": False,
        "reason": "source_data_missing",
    }


def test_exception_status_normalization(
    regional_datasets,
    exception_records,
):
    result = build_regional_cross_store(
        regional_datasets,
        exception_records,
        store_ids=["ST001", "ST002"],
    )

    metric = result["regional"]["metrics"]["unresolved_exceptions"]
    assert metric["value"] == 3
    assert metric["valid_record_count"] == 6
    assert metric["available"] is True


def test_synthetic_metadata_and_metric_definitions(
    regional_datasets,
    exception_records,
):
    result = build_regional_cross_store(
        regional_datasets,
        exception_records,
        store_ids=["ST001"],
    )

    assert result["data_context"] == {
        "classification": "synthetic_snapshot",
        "live_operations": False,
    }
    assert result["metric_definitions"]["sla_compliance"][
        "formula"
    ] == "on-time delivered / all delivered"
    assert result["metric_definitions"]["sla_compliance"][
        "denominator"
    ] == 'order_status == "Delivered"'


def test_dataset_immutability(
    regional_datasets,
    exception_records,
):
    before_datasets = {
        name: frame.copy(deep=True)
        for name, frame in regional_datasets.items()
    }
    before_exceptions = deepcopy(exception_records)

    build_regional_cross_store(
        regional_datasets,
        exception_records,
        zone="Zone_A",
    )

    for name, frame in regional_datasets.items():
        pd.testing.assert_frame_equal(frame, before_datasets[name])
    assert exception_records == before_exceptions


def test_endpoint_response_contract(
    regional_datasets,
    exception_records,
    monkeypatch,
):
    monkeypatch.setattr(main, "get_datasets", lambda: regional_datasets)
    monkeypatch.setattr(
        main,
        "list_exceptions",
        lambda: exception_records,
    )

    response = TestClient(main.app).get(
        "/api/regional/cross-store",
        params=[
            ("zone", "Zone_A"),
            ("store_ids", "ST001"),
            ("store_ids", "ST001"),
            ("store_ids", "UNKNOWN"),
        ],
    )

    assert response.status_code == 200
    body = response.json()
    assert body["data_context"] == {
        "classification": "synthetic_snapshot",
        "live_operations": False,
    }
    assert body["selection"]["selected_store_ids"] == ["ST001"]
    assert body["selection"]["duplicate_store_ids"] == ["ST001"]
    assert body["selection"]["unknown_store_ids"] == ["UNKNOWN"]
    assert body["regional"]["selected_store_count"] == 1
    assert body["regional"]["metrics"]["total_orders"]["value"] == 5
    assert body["stores"][0]["store_id"] == "ST001"
    assert "sla_compliance" in body["metric_definitions"]
    assert "orders" in body["sources"]
