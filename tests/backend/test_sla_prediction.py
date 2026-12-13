from copy import deepcopy

import pandas as pd
import pytest

from src.backend.app import sla_prediction
from src.backend.app.sla_prediction import (
    SCORING_DEFINITIONS,
    _bounded_score,
    build_sla_risk_intelligence,
    score_active_order,
)


AS_OF = "2026-10-01T10:20:00+05:30"


def active_order(**overrides):
    order = {
        "order_id": "ORD_ACTIVE",
        "store_id": "ST001",
        "order_time": "2026-10-01T10:00:00+05:30",
        "promised_delivery_time": "2026-10-01T10:30:00+05:30",
        "current_stage": "Out for Delivery",
        "order_status": "In Progress",
        "pick_start": "2026-10-01T10:02:00+05:30",
        "pick_end": "2026-10-01T10:08:00+05:30",
        "pack_start": "2026-10-01T10:08:00+05:30",
        "pack_end": "2026-10-01T10:12:00+05:30",
        "assignment_time": "2026-10-01T10:14:00+05:30",
        "pickup_time": "2026-10-01T10:16:00+05:30",
    }
    order.update(overrides)
    return order


def test_normal_out_for_delivery_score_is_deterministic_and_low():
    order = active_order()

    first = score_active_order(order, as_of=AS_OF)
    second = score_active_order(order, as_of=AS_OF)

    assert first == second
    assert first["prediction_status"] == "available"
    assert first["risk"] == "low"
    assert first["score"] == 11
    assert first["raw_score"] == 11
    assert first["risk_score"] == 11
    assert first["score_clipped"] is False
    assert first["remaining_minutes"] == 10.0
    assert first["contributors"] == [
        {
            "feature": "remaining_minutes",
            "observed_evidence": "10.00 minutes remain",
            "direction": "increases_risk",
            "contribution": 22,
        },
        {
            "feature": "current_stage",
            "observed_evidence": "Current stage is Out for Delivery",
            "direction": "increases_risk",
            "contribution": 5,
        },
        {
            "feature": "picking_state",
            "observed_evidence": "Picking is complete",
            "direction": "reduces_risk",
            "contribution": -4,
        },
        {
            "feature": "packing_state",
            "observed_evidence": "Packing is complete",
            "direction": "reduces_risk",
            "contribution": -4,
        },
        {
            "feature": "rider_assignment_state",
            "observed_evidence": "Rider assignment is complete",
            "direction": "reduces_risk",
            "contribution": -4,
        },
        {
            "feature": "rider_pickup_state",
            "observed_evidence": "Rider pickup is complete",
            "direction": "reduces_risk",
            "contribution": -4,
        },
    ]


def test_awaiting_rider_score_is_medium():
    result = score_active_order(
        active_order(
            current_stage="Awaiting Rider",
            assignment_time=None,
            pickup_time=None,
        ),
        as_of=AS_OF,
    )

    assert result["score"] == 32
    assert result["risk"] == "low"
    assert {
        contributor["feature"]: contributor["contribution"]
        for contributor in result["contributors"]
    }["current_stage"] == 18


def test_past_promise_with_exception_is_high():
    result = score_active_order(
        active_order(
            current_stage="Awaiting Rider",
            promised_delivery_time="2026-10-01T10:19:00+05:30",
            assignment_time=None,
            pickup_time=None,
        ),
        as_of=AS_OF,
        exception_records=[{
            "order_id": "ORD_ACTIVE",
            "category": "Failed Delivery Attempt",
            "detected_at": "2026-10-01T10:18:00+05:30",
        }],
    )

    assert result["remaining_minutes"] == -1.0
    assert result["score"] == 64
    assert result["risk"] == "medium"


def test_score_is_always_bounded():
    result = score_active_order(
        active_order(
            current_stage="Awaiting Rider",
            promised_delivery_time="2026-10-01T10:19:00+05:30",
            assignment_time=None,
            pickup_time=None,
        ),
        as_of=AS_OF,
        exception_records=[{
            "order_id": "ORD_ACTIVE",
            "category": "Failed Delivery Attempt",
            "detected_at": "2026-10-01T10:10:00+05:30",
        }],
        historical_benchmarks={"assignment_wait": 1},
    )

    assert 0 <= result["score"] <= 100


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        (
            {"promised_delivery_time": None},
            "missing_or_invalid_order_timestamps",
        ),
        (
            {"promised_delivery_time": "not-a-timestamp"},
            "missing_or_invalid_order_timestamps",
        ),
        (
            {"order_time": "not-a-timestamp"},
            "missing_or_invalid_order_timestamps",
        ),
        (
            {
                "order_time": "2026-10-01T10:30:00+05:30",
                "promised_delivery_time": "2026-10-01T10:30:00+05:30",
            },
            "invalid_promise_window",
        ),
        (
            {"current_stage": "Unknown Stage"},
            "unknown_current_stage",
        ),
        (
            {"order_time": "2026-10-01T10:21:00+05:30"},
            "order_not_yet_observable",
        ),
    ],
)
def test_missing_or_invalid_essential_data_is_unavailable(
    overrides,
    reason,
):
    result = score_active_order(
        active_order(**overrides),
        as_of=AS_OF,
    )

    assert result["prediction_status"] == "unavailable"
    assert result["risk"] == "unavailable"
    assert result["score"] is None
    assert result["reason"] == reason
    assert result["data_quality"]["warnings"]


def test_invalid_prediction_time_is_unavailable():
    result = score_active_order(active_order(), as_of="invalid")

    assert result["prediction_status"] == "unavailable"
    assert result["reason"] == "invalid_prediction_time"


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        ("Cancelled", "cancelled_order_not_scored"),
        ("Delivery Failed", "delivery_failed_order_not_scored"),
        ("Delivered", "order_not_active"),
    ],
)
def test_non_active_statuses_are_separate_and_not_scored(status, reason):
    result = score_active_order(
        active_order(order_status=status),
        as_of=AS_OF,
    )

    assert result["prediction_status"] == "excluded"
    assert result["risk"] == "excluded"
    assert result["score"] is None
    assert result["reason"] == reason


@pytest.mark.parametrize(
    ("stage", "overrides"),
    [
        (
            "Picking",
            {"pick_start": None, "pick_end": None},
        ),
        (
            "Packing",
            {"pack_start": None, "pack_end": None},
        ),
        (
            "Awaiting Rider",
            {"pack_end": None},
        ),
        (
            "Out for Delivery",
            {"pickup_time": None},
        ),
    ],
)
def test_incomplete_stage_information_is_unavailable(stage, overrides):
    result = score_active_order(
        active_order(current_stage=stage, **overrides),
        as_of=AS_OF,
    )

    assert result["prediction_status"] == "unavailable"
    assert result["reason"] == "missing_or_invalid_stage_evidence"
    assert result["data_quality"]["warnings"]


def test_negative_stage_duration_is_unavailable():
    result = score_active_order(
        active_order(
            current_stage="Picking",
            pick_start="2026-10-01T10:10:00+05:30",
            pick_end="2026-10-01T10:05:00+05:30",
        ),
        as_of=AS_OF,
    )

    assert result["prediction_status"] == "unavailable"
    assert result["reason"] == "missing_or_invalid_stage_evidence"


def test_future_stage_timestamp_is_ignored_and_unavailable_when_essential():
    result = score_active_order(
        active_order(
            current_stage="Out for Delivery",
            pickup_time="2026-10-01T10:25:00+05:30",
        ),
        as_of=AS_OF,
    )

    assert result["prediction_status"] == "unavailable"
    assert any(
        "future pickup_time" in warning
        for warning in result["data_quality"]["warnings"]
    )


def test_pending_picking_and_packing_are_scored_without_future_data():
    result = score_active_order(
        active_order(
            current_stage="Packing",
            pack_start="2026-10-01T10:15:00+05:30",
            pack_end=None,
            assignment_time=None,
            pickup_time=None,
        ),
        as_of=AS_OF,
    )

    assert result["prediction_status"] == "available"
    assert result["score"] == 26
    assert {
        contributor["feature"]: contributor["contribution"]
        for contributor in result["contributors"]
    }["current_stage"] == 8


def test_pre_prediction_exception_increases_risk():
    result = score_active_order(
        active_order(),
        as_of=AS_OF,
        exception_records=[{
            "order_id": "ORD_ACTIVE",
            "category": "Picking Delay",
            "detected_at": "2026-10-01T10:10:00+05:30",
        }],
    )

    assert result["score"] == 19
    assert result["contributors"][-1] == {
        "feature": "pre_prediction_exception",
        "observed_evidence": (
            "Highest-severity matching exception category: Picking Delay"
        ),
        "direction": "increases_risk",
        "contribution": 8,
    }


def test_future_exception_is_ignored():
    result = score_active_order(
        active_order(),
        as_of=AS_OF,
        exception_records=[{
            "order_id": "ORD_ACTIVE",
            "category": "Failed Delivery Attempt",
            "detected_at": "2026-10-01T10:21:00+05:30",
        }],
    )

    assert result["score"] == 11
    assert any(
        "future exception" in warning
        for warning in result["data_quality"]["warnings"]
    )


def test_exception_without_timestamp_is_ignored():
    result = score_active_order(
        active_order(),
        as_of=AS_OF,
        exception_records=[{
            "order_id": "ORD_ACTIVE",
            "category": "Delivery Delay",
            "detected_at": None,
        }],
    )

    assert result["score"] == 11
    assert any(
        "invalid or missing detected_at" in warning
        for warning in result["data_quality"]["warnings"]
    )


def test_unknown_exception_category_is_not_silently_scored():
    result = score_active_order(
        active_order(),
        as_of=AS_OF,
        exception_records=[{
            "order_id": "ORD_ACTIVE",
            "category": "Mysterious Category",
            "detected_at": "2026-10-01T10:10:00+05:30",
        }],
    )

    assert result["score"] == 11
    assert any(
        "Unknown exception category" in warning
        for warning in result["data_quality"]["warnings"]
    )


def test_sla_status_delivery_time_and_failed_attempt_flag_do_not_leak():
    baseline = score_active_order(active_order(), as_of=AS_OF)
    altered = score_active_order(
        active_order(
            sla_status="Breached",
            delivery_time="2026-10-01T10:45:00+05:30",
            failed_attempt_flag=True,
            scenario_labels="Failed delivery",
        ),
        as_of=AS_OF,
    )

    assert altered["score"] == baseline["score"]
    assert altered["contributors"] == baseline["contributors"]


def test_historical_benchmarks_are_validated_and_safe():
    historical_orders = [
        {
            "order_id": f"ORD_HIST_{index}",
            "order_time": "2026-10-01T09:00:00+05:30",
            "order_status": "Delivered",
        }
        for index in range(10)
    ]
    historical_orders.append({
        "order_id": "ORD_NEGATIVE",
        "order_time": "2026-10-01T09:00:00+05:30",
        "order_status": "Delivered",
    })
    datasets = {
        "orders": pd.DataFrame(historical_orders + [{
            "order_id": "ORD_ACTIVE",
            "order_time": "2026-10-01T10:00:00+05:30",
            "order_status": "In Progress",
        }]),
        "picking": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "pick_start": "2026-10-01T09:00:00+05:30",
                "pick_end": "2026-10-01T09:10:00+05:30",
            }
            for index in range(10)
        ] + [{
            "order_id": "ORD_NEGATIVE",
            "pick_start": "2026-10-01T09:10:00+05:30",
            "pick_end": "2026-10-01T09:00:00+05:30",
        }]),
    }

    result = score_active_order(
        active_order(
            current_stage="Picking",
            pick_start="2026-10-01T10:00:00+05:30",
            pick_end=None,
            pack_start=None,
            pack_end=None,
            assignment_time=None,
            pickup_time=None,
        ),
        as_of=AS_OF,
        datasets=datasets,
    )

    assert result["prediction_status"] == "available"
    assert result["data_quality"]["historical_benchmark_available"] is True
    assert result["data_quality"]["historical_benchmark_record_count"] == 10
    assert any(
        contributor["feature"] == "picking_duration_benchmark"
        for contributor in result["contributors"]
    )


def test_benchmark_records_do_not_depend_on_order_status():
    statuses = ["Delivered", "In Progress"] * 5
    datasets = {
        "orders": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "order_time": "2026-10-01T09:00:00+05:30",
                "order_status": statuses[index],
            }
            for index in range(10)
        ]),
        "picking": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "pick_start": "2026-10-01T09:00:00+05:30",
                "pick_end": "2026-10-01T09:10:00+05:30",
            }
            for index in range(10)
        ]),
    }

    result = score_active_order(
        active_order(
            current_stage="Picking",
            pick_start="2026-10-01T10:00:00+05:30",
            pick_end=None,
            pack_start=None,
            pack_end=None,
            assignment_time=None,
            pickup_time=None,
        ),
        as_of=AS_OF,
        datasets=datasets,
    )

    assert result["prediction_status"] == "available"
    assert result["data_quality"]["historical_benchmark_available"] is True
    assert result["data_quality"]["historical_benchmark_record_count"] == 10


def test_benchmark_records_require_events_at_or_before_as_of():
    datasets = {
        "picking": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "pick_start": "2026-10-01T09:00:00+05:30",
                "pick_end": (
                    "2026-10-01T10:21:00+05:30"
                    if index == 9
                    else "2026-10-01T09:10:00+05:30"
                ),
            }
            for index in range(10)
        ]),
    }

    result = score_active_order(
        active_order(
            current_stage="Picking",
            pick_start="2026-10-01T10:00:00+05:30",
            pick_end=None,
            pack_start=None,
            pack_end=None,
            assignment_time=None,
            pickup_time=None,
        ),
        as_of=AS_OF,
        datasets=datasets,
    )

    assert result["prediction_status"] == "available"
    assert result["data_quality"]["historical_benchmark_available"] is False
    assert result["data_quality"]["historical_benchmark_record_count"] == 9


@pytest.mark.parametrize(
    ("dataset_name", "rows", "stage"),
    [
        (
            "picking",
            [
                {
                    "order_id": f"ORD_HIST_{index}",
                    "pick_start": "2026-10-01T09:10:00+05:30",
                    "pick_end": "2026-10-01T09:05:00+05:30",
                }
                for index in range(10)
            ],
            "Picking",
        ),
        (
            "packing",
            [
                {
                    "order_id": f"ORD_HIST_{index}",
                    "pack_start": "2026-10-01T09:10:00+05:30",
                    "pack_end": "2026-10-01T09:05:00+05:30",
                }
                for index in range(10)
            ],
            "Packing",
        ),
        (
            "delivery_rider",
            [
                {
                    "order_id": f"ORD_HIST_{index}",
                    "assignment_time": "2026-10-01T09:05:00+05:30",
                }
                for index in range(10)
            ],
            "Awaiting Rider",
        ),
    ],
)
def test_invalid_benchmark_sequences_are_excluded(
    dataset_name,
    rows,
    stage,
):
    datasets = {
        "picking": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "pick_start": "2026-10-01T09:00:00+05:30",
                "pick_end": "2026-10-01T09:10:00+05:30",
            }
            for index in range(10)
        ]),
        "packing": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "pack_start": "2026-10-01T09:10:00+05:30",
                "pack_end": "2026-10-01T09:15:00+05:30",
            }
            for index in range(10)
        ]),
        "delivery_rider": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "assignment_time": "2026-10-01T09:16:00+05:30",
            }
            for index in range(10)
        ]),
    }
    datasets[dataset_name] = pd.DataFrame(rows)

    active = active_order(current_stage=stage)
    if stage == "Picking":
        active.update(
            pick_start="2026-10-01T10:00:00+05:30",
            pick_end=None,
            pack_start=None,
            pack_end=None,
            assignment_time=None,
            pickup_time=None,
        )
    elif stage == "Packing":
        active.update(
            pack_start="2026-10-01T10:15:00+05:30",
            pack_end=None,
            assignment_time=None,
            pickup_time=None,
        )
    else:
        active.update(
            assignment_time=None,
            pickup_time=None,
        )

    result = score_active_order(
        active,
        as_of=AS_OF,
        datasets=datasets,
    )

    assert result["data_quality"]["historical_benchmark_available"] is False
    assert result["data_quality"]["historical_benchmark_record_count"] == 0


def test_minimum_benchmark_sample_size_remains_ten():
    datasets = {
        "picking": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "pick_start": "2026-10-01T09:00:00+05:30",
                "pick_end": "2026-10-01T09:10:00+05:30",
            }
            for index in range(9)
        ]),
    }

    below_minimum = score_active_order(
        active_order(
            current_stage="Picking",
            pick_start="2026-10-01T10:00:00+05:30",
            pick_end=None,
            pack_start=None,
            pack_end=None,
            assignment_time=None,
            pickup_time=None,
        ),
        as_of=AS_OF,
        datasets=datasets,
    )

    datasets["picking"] = pd.concat([
        datasets["picking"],
        pd.DataFrame([{
            "order_id": "ORD_HIST_9",
            "pick_start": "2026-10-01T09:00:00+05:30",
            "pick_end": "2026-10-01T09:10:00+05:30",
        }]),
    ], ignore_index=True)
    at_minimum = score_active_order(
        active_order(
            current_stage="Picking",
            pick_start="2026-10-01T10:00:00+05:30",
            pick_end=None,
            pack_start=None,
            pack_end=None,
            assignment_time=None,
            pickup_time=None,
        ),
        as_of=AS_OF,
        datasets=datasets,
    )

    assert below_minimum["data_quality"]["historical_benchmark_available"] is False
    assert below_minimum["data_quality"]["historical_benchmark_record_count"] == 9
    assert at_minimum["data_quality"]["historical_benchmark_available"] is True
    assert at_minimum["data_quality"]["historical_benchmark_record_count"] == 10


def test_packing_before_picking_finishes_is_excluded():
    datasets = {
        "picking": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "pick_start": "2026-10-01T09:00:00+05:30",
                "pick_end": "2026-10-01T09:10:00+05:30",
            }
            for index in range(10)
        ]),
        "packing": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "pack_start": "2026-10-01T09:09:00+05:30",
                "pack_end": "2026-10-01T09:15:00+05:30",
            }
            for index in range(10)
        ]),
    }

    result = score_active_order(
        active_order(
            current_stage="Packing",
            pack_start="2026-10-01T10:15:00+05:30",
            pack_end=None,
            assignment_time=None,
            pickup_time=None,
        ),
        as_of=AS_OF,
        datasets=datasets,
    )

    assert result["data_quality"]["historical_benchmark_available"] is False
    assert result["data_quality"]["historical_benchmark_record_count"] == 0


def test_assignment_before_packing_finishes_is_excluded():
    datasets = {
        "picking": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "pick_start": "2026-10-01T09:00:00+05:30",
                "pick_end": "2026-10-01T09:10:00+05:30",
            }
            for index in range(10)
        ]),
        "packing": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "pack_start": "2026-10-01T09:10:00+05:30",
                "pack_end": "2026-10-01T09:15:00+05:30",
            }
            for index in range(10)
        ]),
        "delivery_rider": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "assignment_time": "2026-10-01T09:14:00+05:30",
            }
            for index in range(10)
        ]),
    }

    result = score_active_order(
        active_order(
            current_stage="Awaiting Rider",
            assignment_time=None,
            pickup_time=None,
        ),
        as_of=AS_OF,
        datasets=datasets,
    )

    assert result["data_quality"]["historical_benchmark_available"] is False
    assert result["data_quality"]["historical_benchmark_record_count"] == 0


def test_duplicate_benchmark_rows_count_once_per_order():
    datasets = {
        "picking": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "pick_start": "2026-10-01T09:00:00+05:30",
                "pick_end": "2026-10-01T09:10:00+05:30",
            }
            for index in range(10)
        ] + [
            {
                "order_id": "ORD_HIST_0",
                "pick_start": "2026-10-01T09:00:00+05:30",
                "pick_end": "2026-10-01T09:10:00+05:30",
            },
        ]),
    }

    result = score_active_order(
        active_order(
            current_stage="Picking",
            pick_start="2026-10-01T10:00:00+05:30",
            pick_end=None,
            pack_start=None,
            pack_end=None,
            assignment_time=None,
            pickup_time=None,
        ),
        as_of=AS_OF,
        datasets=datasets,
    )

    assert result["data_quality"]["historical_benchmark_available"] is True
    assert result["data_quality"]["historical_benchmark_record_count"] == 10


def test_conflicting_duplicate_benchmark_rows_are_excluded_with_warning():
    datasets = {
        "picking": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "pick_start": "2026-10-01T09:00:00+05:30",
                "pick_end": "2026-10-01T09:10:00+05:30",
            }
            for index in range(10)
        ] + [
            {
                "order_id": "ORD_HIST_0",
                "pick_start": "2026-10-01T09:00:00+05:30",
                "pick_end": "2026-10-01T09:12:00+05:30",
            },
        ]),
    }

    result = score_active_order(
        active_order(
            current_stage="Picking",
            pick_start="2026-10-01T10:00:00+05:30",
            pick_end=None,
            pack_start=None,
            pack_end=None,
            assignment_time=None,
            pickup_time=None,
        ),
        as_of=AS_OF,
        datasets=datasets,
    )

    assert result["data_quality"]["historical_benchmark_available"] is False
    assert result["data_quality"]["historical_benchmark_record_count"] == 9
    assert any(
        "Conflicting duplicate picking records" in warning
        for warning in result["data_quality"]["warnings"]
    )


def test_conflicting_picking_duplicates_exclude_downstream_observations():
    datasets = {
        "picking": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "pick_start": "2026-10-01T09:00:00+05:30",
                "pick_end": "2026-10-01T09:10:00+05:30",
            }
            for index in range(10)
        ] + [
            {
                "order_id": "ORD_HIST_0",
                "pick_start": "2026-10-01T09:00:00+05:30",
                "pick_end": "2026-10-01T09:12:00+05:30",
            },
        ]),
        "packing": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "pack_start": "2026-10-01T09:10:00+05:30",
                "pack_end": "2026-10-01T09:15:00+05:30",
            }
            for index in range(10)
        ]),
        "delivery_rider": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "assignment_time": "2026-10-01T09:16:00+05:30",
            }
            for index in range(10)
        ]),
    }

    result = score_active_order(
        active_order(
            current_stage="Awaiting Rider",
            assignment_time=None,
            pickup_time=None,
        ),
        as_of=AS_OF,
        datasets=datasets,
    )

    assert result["data_quality"]["historical_benchmark_record_count"] == 9
    assert result["data_quality"]["historical_benchmark_available"] is False


def test_conflicting_packing_duplicates_exclude_assignment_observation():
    datasets = {
        "picking": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "pick_start": "2026-10-01T09:00:00+05:30",
                "pick_end": "2026-10-01T09:10:00+05:30",
            }
            for index in range(10)
        ]),
        "packing": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "pack_start": "2026-10-01T09:10:00+05:30",
                "pack_end": "2026-10-01T09:15:00+05:30",
            }
            for index in range(10)
        ] + [
            {
                "order_id": "ORD_HIST_0",
                "pack_start": "2026-10-01T09:10:00+05:30",
                "pack_end": "2026-10-01T09:17:00+05:30",
            },
        ]),
        "delivery_rider": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "assignment_time": "2026-10-01T09:16:00+05:30",
            }
            for index in range(10)
        ]),
    }

    result = score_active_order(
        active_order(
            current_stage="Awaiting Rider",
            assignment_time=None,
            pickup_time=None,
        ),
        as_of=AS_OF,
        datasets=datasets,
    )

    assert result["data_quality"]["historical_benchmark_record_count"] == 9
    assert result["data_quality"]["historical_benchmark_available"] is False
    assert any(
        "Conflicting duplicate packing records" in warning
        for warning in result["data_quality"]["warnings"]
    )


def test_conflicting_assignment_duplicates_are_excluded():
    datasets = {
        "picking": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "pick_start": "2026-10-01T09:00:00+05:30",
                "pick_end": "2026-10-01T09:10:00+05:30",
            }
            for index in range(10)
        ]),
        "packing": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "pack_start": "2026-10-01T09:10:00+05:30",
                "pack_end": "2026-10-01T09:15:00+05:30",
            }
            for index in range(10)
        ]),
        "delivery_rider": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "assignment_time": "2026-10-01T09:16:00+05:30",
            }
            for index in range(10)
        ] + [
            {
                "order_id": "ORD_HIST_0",
                "assignment_time": "2026-10-01T09:18:00+05:30",
            },
        ]),
    }

    result = score_active_order(
        active_order(
            current_stage="Awaiting Rider",
            assignment_time=None,
            pickup_time=None,
        ),
        as_of=AS_OF,
        datasets=datasets,
    )

    assert result["data_quality"]["historical_benchmark_available"] is False
    assert result["data_quality"]["historical_benchmark_record_count"] == 9
    assert any(
        "Conflicting duplicate assignment records" in warning
        for warning in result["data_quality"]["warnings"]
    )


def test_identical_picking_duplicates_allow_downstream_observations():
    datasets = {
        "picking": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "pick_start": "2026-10-01T09:00:00+05:30",
                "pick_end": "2026-10-01T09:10:00+05:30",
            }
            for index in range(10)
        ] + [
            {
                "order_id": "ORD_HIST_0",
                "pick_start": "2026-10-01T09:00:00+05:30",
                "pick_end": "2026-10-01T09:10:00+05:30",
            },
        ]),
        "packing": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "pack_start": "2026-10-01T09:10:00+05:30",
                "pack_end": "2026-10-01T09:15:00+05:30",
            }
            for index in range(10)
        ]),
        "delivery_rider": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "assignment_time": "2026-10-01T09:16:00+05:30",
            }
            for index in range(10)
        ]),
    }

    result = score_active_order(
        active_order(
            current_stage="Awaiting Rider",
            assignment_time=None,
            pickup_time=None,
        ),
        as_of=AS_OF,
        datasets=datasets,
    )

    assert result["data_quality"]["historical_benchmark_available"] is True
    assert result["data_quality"]["historical_benchmark_record_count"] == 10


def test_missing_historical_source_returns_warning_not_zero_risk():
    result = score_active_order(
        active_order(),
        as_of=AS_OF,
        datasets={"orders": pd.DataFrame([active_order()])},
    )

    assert result["prediction_status"] == "available"
    assert result["data_quality"]["historical_benchmark_available"] is False
    assert any(
        "picking source is unavailable" in warning
        for warning in result["data_quality"]["warnings"]
    )


def test_actual_delivery_time_is_not_used_for_historical_benchmark():
    historical_orders = pd.DataFrame([
        {
            "order_id": f"ORD_HIST_{index}",
            "order_time": "2026-10-01T09:00:00+05:30",
            "order_status": "Delivered",
        }
        for index in range(10)
    ])
    datasets = {
        "orders": historical_orders,
        "delivery_rider": pd.DataFrame([
            {
                "order_id": f"ORD_HIST_{index}",
                "pickup_time": "2026-10-01T09:10:00+05:30",
                "delivery_time": "2026-10-01T09:40:00+05:30",
            }
            for index in range(10)
        ]),
    }

    result = score_active_order(
        active_order(),
        as_of=AS_OF,
        datasets=datasets,
    )

    assert result["prediction_status"] == "available"
    assert result["data_quality"]["historical_benchmark_available"] is False
    assert not any(
        contributor["feature"] == "delivery_duration_benchmark"
        for contributor in result["contributors"]
    )


@pytest.mark.parametrize(
    ("stage", "overrides"),
    [
        (
            "Picking",
            {"pick_end": "2026-10-01T10:09:00+05:30"},
        ),
        (
            "Packing",
            {"pack_end": "2026-10-01T10:13:00+05:30"},
        ),
        (
            "Awaiting Rider",
            {"assignment_time": "2026-10-01T10:14:00+05:30"},
        ),
        (
            "Out for Delivery",
            {
                "assignment_time": "2026-10-01T10:11:00+05:30",
                "pickup_time": "2026-10-01T10:10:00+05:30",
            },
        ),
    ],
)
def test_contradictory_stage_states_are_unavailable(stage, overrides):
    result = score_active_order(
        active_order(current_stage=stage, **overrides),
        as_of=AS_OF,
    )

    assert result["prediction_status"] == "unavailable"
    assert result["reason"] == "missing_or_invalid_stage_evidence"
    assert any(
        "contradict" in warning or "sequence" in warning
        for warning in result["data_quality"]["warnings"]
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {
            "pick_start": "2026-10-01T10:09:00+05:30",
            "pick_end": "2026-10-01T10:08:00+05:30",
        },
        {
            "pack_start": "2026-10-01T10:07:00+05:30",
            "pack_end": "2026-10-01T10:12:00+05:30",
        },
        {
            "pack_end": "2026-10-01T10:15:00+05:30",
            "assignment_time": "2026-10-01T10:14:00+05:30",
        },
        {
            "assignment_time": "2026-10-01T10:17:00+05:30",
            "pickup_time": "2026-10-01T10:16:00+05:30",
        },
    ],
)
def test_invalid_stage_sequences_are_unavailable(overrides):
    result = score_active_order(
        active_order(current_stage="Out for Delivery", **overrides),
        as_of=AS_OF,
    )

    assert result["prediction_status"] == "unavailable"
    assert any(
        "chronological sequence" in warning
        for warning in result["data_quality"]["warnings"]
    )


def test_timezone_aware_and_naive_values_are_handled_consistently():
    aware = score_active_order(active_order(), as_of=AS_OF)
    naive_order = active_order(
        order_time="2026-10-01T10:00:00",
        promised_delivery_time="2026-10-01T10:30:00",
        pick_start="2026-10-01T10:02:00",
        pick_end="2026-10-01T10:08:00",
        pack_start="2026-10-01T10:08:00",
        pack_end="2026-10-01T10:12:00",
        assignment_time="2026-10-01T10:14:00",
        pickup_time="2026-10-01T10:16:00",
    )
    naive = score_active_order(
        naive_order,
        as_of="2026-10-01T10:20:00",
    )

    assert naive["prediction_status"] == "available"
    assert naive["score"] == aware["score"]
    assert naive["remaining_minutes"] == aware["remaining_minutes"]
    assert naive["contributors"] == aware["contributors"]


def test_mixed_timezone_values_are_normalized_safely():
    result = score_active_order(
        active_order(
            order_time="2026-10-01T10:00:00",
            promised_delivery_time="2026-10-01T10:30:00+05:30",
            pick_start="2026-10-01T04:32:00+00:00",
        ),
        as_of="2026-10-01T10:20:00+05:30",
    )

    assert result["prediction_status"] == "available"
    assert result["remaining_minutes"] == 10.0


@pytest.mark.parametrize(
    ("stage", "event_dataset", "event_fields"),
    [
        (
            "Picking",
            "picking",
            {
                "pick_start": "2026-10-01T09:00:00+05:30",
                "pick_end": "2026-10-01T10:21:00+05:30",
            },
        ),
        (
            "Packing",
            "packing",
            {
                "pack_start": "2026-10-01T09:00:00+05:30",
                "pack_end": "2026-10-01T10:21:00+05:30",
            },
        ),
        (
            "Awaiting Rider",
            "delivery_rider",
            {
                "assignment_time": "2026-10-01T10:21:00+05:30",
            },
        ),
    ],
)
def test_future_historical_stage_events_do_not_enter_benchmarks(
    stage,
    event_dataset,
    event_fields,
):
    historical_orders = pd.DataFrame([
        {
            "order_id": f"ORD_HIST_{index}",
            "order_time": "2026-10-01T09:00:00+05:30",
            "order_status": "Delivered",
        }
        for index in range(10)
    ])
    datasets = {"orders": historical_orders}
    datasets["picking"] = pd.DataFrame([
        {
            "order_id": f"ORD_HIST_{index}",
            "pick_start": "2026-10-01T09:00:00+05:30",
            "pick_end": "2026-10-01T09:10:00+05:30",
        }
        for index in range(10)
    ])
    datasets["packing"] = pd.DataFrame([
        {
            "order_id": f"ORD_HIST_{index}",
            "pack_start": "2026-10-01T09:10:00+05:30",
            "pack_end": "2026-10-01T09:15:00+05:30",
        }
        for index in range(10)
    ])
    datasets["delivery_rider"] = pd.DataFrame([
        {
            "order_id": f"ORD_HIST_{index}",
            "assignment_time": "2026-10-01T09:16:00+05:30",
        }
        for index in range(10)
    ])

    event_rows = []
    for index in range(10):
        event_rows.append({
            "order_id": f"ORD_HIST_{index}",
            **event_fields,
        })
    datasets[event_dataset] = pd.DataFrame(event_rows)

    active = active_order(current_stage=stage)
    if stage == "Picking":
        active.update(
            pick_start="2026-10-01T10:10:00+05:30",
            pick_end=None,
            pack_start=None,
            pack_end=None,
            assignment_time=None,
            pickup_time=None,
        )
    elif stage == "Packing":
        active.update(
            pick_start="2026-10-01T10:02:00+05:30",
            pick_end="2026-10-01T10:08:00+05:30",
            pack_start="2026-10-01T10:10:00+05:30",
            pack_end=None,
            assignment_time=None,
            pickup_time=None,
        )
    else:
        active.update(
            assignment_time=None,
            pickup_time=None,
        )

    baseline = score_active_order(active, as_of=AS_OF)
    result = score_active_order(
        active,
        as_of=AS_OF,
        datasets=datasets,
    )

    assert result["prediction_status"] == "available"
    assert result["data_quality"]["historical_benchmark_available"] is False
    assert result["score"] == baseline["score"]
    assert result["contributors"] == baseline["contributors"]


def test_score_clipping_and_contributor_sum_are_exposed():
    result = score_active_order(active_order(), as_of=AS_OF)
    raw_score = sum(
        contributor["contribution"]
        for contributor in result["contributors"]
    )

    assert result["raw_score"] == raw_score
    assert result["risk_score"] == result["score"]
    assert result["score_clipped"] is False
    assert _bounded_score(120) == (100, True)
    assert _bounded_score(-20) == (0, True)
    assert _bounded_score(55) == (55, False)


def test_dataset_immutability():
    datasets = {
        "orders": pd.DataFrame([active_order()]),
        "picking": pd.DataFrame(),
        "packing": pd.DataFrame(),
        "delivery_rider": pd.DataFrame(),
    }
    before = {
        name: frame.copy(deep=True)
        for name, frame in datasets.items()
    }

    score_active_order(
        active_order(),
        as_of=AS_OF,
        datasets=datasets,
    )

    for name, frame in datasets.items():
        pd.testing.assert_frame_equal(frame, before[name])


def test_scoring_definitions_are_explicit_and_bounded():
    assert SCORING_DEFINITIONS["score_range"] == {
        "minimum": 0,
        "maximum": 100,
    }
    assert SCORING_DEFINITIONS["risk_bands"]["low"]["maximum"] == 39
    assert SCORING_DEFINITIONS["risk_bands"]["medium"]["minimum"] == 40
    assert SCORING_DEFINITIONS["risk_bands"]["medium"]["maximum"] == 69
    assert SCORING_DEFINITIONS["risk_bands"]["high"]["minimum"] == 70
    assert SCORING_DEFINITIONS["not_a_probability"] is True
    assert "sla_status" in SCORING_DEFINITIONS["excluded_features"]
    assert "delivery_time" in SCORING_DEFINITIONS["excluded_features"]
    assert "scenario_labels" in SCORING_DEFINITIONS["excluded_features"]


def test_bulk_engine_separates_cancelled_and_failed_orders():
    datasets = {
        "orders": pd.DataFrame([
            active_order(),
            active_order(
                order_id="ORD_CANCELLED",
                order_status="Cancelled",
            ),
            active_order(
                order_id="ORD_FAILED",
                order_status="Delivery Failed",
            ),
            active_order(
                order_id="ORD_DELIVERED",
                order_status="Delivered",
            ),
            active_order(
                order_id="ORD_UNKNOWN",
                current_stage="Unknown",
            ),
        ]),
        "picking": pd.DataFrame(),
        "packing": pd.DataFrame(),
        "delivery_rider": pd.DataFrame(),
    }
    before = deepcopy(datasets)

    result = build_sla_risk_intelligence(
        datasets,
        [],
        as_of=AS_OF,
    )

    assert result["summary"] == {
        "total_orders": 5,
        "evaluated_orders": 2,
        "available": 1,
        "unavailable": 1,
        "excluded": 3,
        "excluded_by_status": {
            "Cancelled": 1,
            "Delivery Failed": 1,
            "Delivered": 1,
        },
    }
    assert result["predictions"][1]["prediction_status"] == "excluded"
    assert result["predictions"][1]["reason"] == (
        "cancelled_order_not_scored"
    )
    assert result["predictions"][2]["prediction_status"] == "excluded"
    assert result["predictions"][2]["reason"] == (
        "delivery_failed_order_not_scored"
    )
    assert result["predictions"][3]["prediction_status"] == "excluded"
    assert result["predictions"][3]["reason"] == "order_not_active"
    assert result["predictions"][4]["prediction_status"] == "unavailable"
    assert result["data_context"]["classification"] == "synthetic_snapshot"
    assert result["data_context"]["live_operations"] is False
    assert result["data_context"]["as_of"] == (
        "2026-10-01T10:20:00+05:30"
    )
    for name, frame in datasets.items():
        pd.testing.assert_frame_equal(frame, before[name])


def test_bulk_engine_handles_missing_orders_source():
    result = build_sla_risk_intelligence(
        {},
        [],
        as_of=AS_OF,
    )

    assert result["predictions"] == []
    assert result["summary"]["evaluated_orders"] == 0
    assert result["warnings"] == ["orders source is unavailable."]


def test_bulk_engine_calculates_benchmarks_once(monkeypatch):
    datasets = {
        "orders": pd.DataFrame([
            active_order(),
            active_order(
                order_id="ORD_UNAVAILABLE",
                promised_delivery_time=None,
            ),
        ]),
        "picking": pd.DataFrame([
            {
                "order_id": "ORD_ACTIVE",
                "pick_start": "2026-10-01T10:02:00+05:30",
                "pick_end": "2026-10-01T10:08:00+05:30",
            },
        ]),
        "packing": pd.DataFrame([
            {
                "order_id": "ORD_ACTIVE",
                "pack_start": "2026-10-01T10:08:00+05:30",
                "pack_end": "2026-10-01T10:12:00+05:30",
            },
        ]),
        "delivery_rider": pd.DataFrame([
            {
                "order_id": "ORD_ACTIVE",
                "assignment_time": "2026-10-01T10:14:00+05:30",
            },
        ]),
    }
    order_records = datasets["orders"].to_dict(orient="records")
    expected_predictions = [
        score_active_order(
            order,
            as_of=AS_OF,
            datasets=datasets,
            exception_records=[],
        )
        for order in order_records
    ]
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

    result = build_sla_risk_intelligence(
        datasets,
        [],
        as_of=AS_OF,
    )

    assert call_count == 1
    assert result["predictions"] == expected_predictions
    assert result["summary"] == {
        "total_orders": 2,
        "evaluated_orders": 2,
        "available": 1,
        "unavailable": 1,
        "excluded": 0,
        "excluded_by_status": {},
    }


def test_bulk_engine_skips_benchmarks_for_excluded_only_orders(
    monkeypatch,
):
    datasets = {
        "orders": pd.DataFrame([
            active_order(order_id="ORD_CANCELLED", order_status="Cancelled"),
            active_order(
                order_id="ORD_FAILED",
                order_status="Delivery Failed",
            ),
            active_order(
                order_id="ORD_DELIVERED",
                order_status="Delivered",
            ),
        ]),
        "picking": pd.DataFrame(),
        "packing": pd.DataFrame(),
        "delivery_rider": pd.DataFrame(),
    }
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

    result = build_sla_risk_intelligence(
        datasets,
        [],
        as_of=AS_OF,
    )

    assert call_count == 0
    assert result["summary"]["evaluated_orders"] == 0
    assert result["summary"]["excluded"] == 3
