from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import timedelta, timezone
from typing import Any

import pandas as pd


ACTIVE_ORDER_STATUS = "In Progress"
CANCELLED_ORDER_STATUS = "Cancelled"
FAILED_DELIVERY_ORDER_STATUS = "Delivery Failed"
PROJECT_TIMEZONE = timezone(timedelta(hours=5, minutes=30))
PROJECT_TIMEZONE_LABEL = "Asia/Kolkata (UTC+05:30)"

KNOWN_STAGES = {
    "Picking",
    "Packing",
    "Awaiting Rider",
    "Out for Delivery",
}

STAGE_RISK_CONTRIBUTIONS = {
    "Picking": 12,
    "Packing": 8,
    "Awaiting Rider": 18,
    "Out for Delivery": 5,
}

EXCEPTION_RISK_CONTRIBUTIONS = {
    "Delivery Delay": 12,
    "Failed Delivery Attempt": 14,
    "Picking Delay": 8,
    "Packing Delay": 8,
    "Rider Assignment Delay": 10,
    "SLA Risk/Breach": 10,
    "Stockout": 8,
}

SCORING_DEFINITIONS = {
    "score_range": {
        "minimum": 0,
        "maximum": 100,
    },
    "formula": (
        "clamp(sum(contributor.contribution), 0, 100)"
    ),
    "raw_score": "sum(contributor.contribution), without clipping",
    "risk_score": "clamped integer score displayed in the 0–100 range",
    "timestamp_timezone": PROJECT_TIMEZONE_LABEL,
    "timestamp_rule": (
        "Timezone-aware timestamps are normalized to UTC for comparison; "
        "timezone-naive timestamps are interpreted as project-local "
        "Asia/Kolkata time."
    ),
    "risk_bands": {
        "low": {
            "minimum": 0,
            "maximum": 39,
            "rationale": (
                "Lower operational urgency; the available evidence does "
                "not indicate an immediate SLA risk."
            ),
        },
        "medium": {
            "minimum": 40,
            "maximum": 69,
            "rationale": (
                "Moderate operational urgency; review the order and "
                "supporting evidence."
            ),
        },
        "high": {
            "minimum": 70,
            "maximum": 100,
            "rationale": (
                "High operational urgency; the available evidence "
                "suggests a material risk of missing the promise."
            ),
        },
        "unavailable": {
            "minimum": None,
            "maximum": None,
            "rationale": (
                "Essential prediction-time evidence is missing or invalid."
            ),
        },
    },
    "rules": [
        {
            "feature": "remaining_minutes",
            "rule": "remaining <= 0",
            "contribution": 40,
            "rationale": "The promise time has already passed.",
        },
        {
            "feature": "remaining_minutes",
            "rule": "0 < remaining <= 5",
            "contribution": 30,
            "rationale": "Very little time remains.",
        },
        {
            "feature": "remaining_minutes",
            "rule": "5 < remaining <= 10",
            "contribution": 22,
            "rationale": "A short remaining window increases urgency.",
        },
        {
            "feature": "remaining_minutes",
            "rule": "10 < remaining <= 15",
            "contribution": 14,
            "rationale": "The remaining window is narrow.",
        },
        {
            "feature": "remaining_minutes",
            "rule": "15 < remaining <= 20",
            "contribution": 8,
            "rationale": "The remaining window is approaching the alert range.",
        },
        {
            "feature": "remaining_minutes",
            "rule": "20 < remaining <= 30",
            "contribution": 0,
            "rationale": "No additional urgency contribution.",
        },
        {
            "feature": "remaining_minutes",
            "rule": "30 < remaining <= 45",
            "contribution": -4,
            "rationale": "A moderate buffer reduces urgency.",
        },
        {
            "feature": "remaining_minutes",
            "rule": "remaining > 45",
            "contribution": -8,
            "rationale": "A substantial buffer reduces urgency.",
        },
        {
            "feature": "current_stage",
            "rule": "stage is Picking",
            "contribution": 12,
            "rationale": "Picking is an earlier, more uncertain stage.",
        },
        {
            "feature": "current_stage",
            "rule": "stage is Packing",
            "contribution": 8,
            "rationale": "Packing remains before rider handoff.",
        },
        {
            "feature": "current_stage",
            "rule": "stage is Awaiting Rider",
            "contribution": 18,
            "rationale": "No rider handoff is available yet.",
        },
        {
            "feature": "current_stage",
            "rule": "stage is Out for Delivery",
            "contribution": 5,
            "rationale": "Delivery is underway but may still miss the promise.",
        },
        {
            "feature": "picking_state",
            "rule": "picking complete in a later stage",
            "contribution": -4,
            "rationale": (
                "Picking completion reduces uncertainty once the order "
                "has advanced beyond Picking."
            ),
        },
        {
            "feature": "packing_state",
            "rule": "packing complete in a later stage",
            "contribution": -4,
            "rationale": (
                "Packing completion reduces uncertainty once the order "
                "has advanced beyond Packing."
            ),
        },
        {
            "feature": "rider_assignment_state",
            "rule": "rider assigned in Out for Delivery",
            "contribution": -4,
            "rationale": "Rider assignment is completed progress.",
        },
        {
            "feature": "rider_pickup_state",
            "rule": "rider pickup complete in Out for Delivery",
            "contribution": -4,
            "rationale": "Rider pickup is completed progress.",
        },
        {
            "feature": "pre_prediction_exception",
            "rule": "highest-severity matching category",
            "contribution": "8 to 14",
            "rationale": (
                "Only the strongest matching pre-prediction exception "
                "contributes, preventing duplicate counting."
            ),
        },
        {
            "feature": "historical_duration",
            "rule": "elapsed duration > 150% of validated median",
            "contribution": 12,
            "rationale": "The current stage is materially slower than history.",
        },
        {
            "feature": "historical_duration",
            "rule": "elapsed duration > validated median",
            "contribution": 6,
            "rationale": "The current stage is slower than history.",
        },
        {
            "feature": "historical_duration",
            "rule": "elapsed duration < 75% of validated median",
            "contribution": -4,
            "rationale": "The current stage is materially faster than history.",
        },
    ],
    "historical_duration_benchmark": {
        "minimum_records": 10,
        "statistic": "median",
        "rationale": (
            "The median is robust to outliers; benchmarks are used only "
            "when at least 10 valid completed-order durations are available."
        ),
    },
    "not_a_probability": True,
    "excluded_features": [
        "sla_status",
        "delivery_time",
        "future_stage_timestamps",
        "failed_attempt_flag",
        "scenario_labels",
    ],
}


def _normalized_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _parse_timestamp(value: Any) -> pd.Timestamp | None:
    if value is None or pd.isna(value):
        return None
    try:
        parsed = pd.to_datetime(value, errors="coerce")
    except (TypeError, ValueError):
        return None
    if pd.isna(parsed):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize(PROJECT_TIMEZONE)
    else:
        parsed = parsed.tz_convert("UTC")
    return parsed


def _duration_minutes(start: Any, end: Any) -> float | None:
    start_time = _parse_timestamp(start)
    end_time = _parse_timestamp(end)
    if start_time is None or end_time is None:
        return None
    if end_time < start_time:
        return None
    return float((end_time - start_time).total_seconds() / 60)


def _add_contributor(
    contributors: list[dict[str, Any]],
    *,
    feature: str,
    evidence: str,
    direction: str,
    contribution: int,
) -> None:
    if contribution == 0:
        return
    contributors.append({
        "feature": feature,
        "observed_evidence": evidence,
        "direction": direction,
        "contribution": contribution,
    })


def _risk_band(score: int) -> str:
    if score >= 70:
        return "high"
    if score >= 40:
        return "medium"
    return "low"


def _bounded_score(raw_score: int | float) -> tuple[int, bool]:
    bounded = max(0, min(100, int(round(raw_score))))
    return bounded, raw_score != bounded


def _frame_records(frame: Any) -> list[dict[str, Any]]:
    if not isinstance(frame, pd.DataFrame):
        return []
    return frame.to_dict(orient="records")


class _BenchmarkSnapshot(dict):
    def __init__(
        self,
        benchmarks: Mapping[str, float],
        counts: Mapping[str, int],
        warnings: Sequence[str],
    ) -> None:
        super().__init__(benchmarks)
        self.counts = dict(counts)
        self.warnings = tuple(warnings)


def _collect_unique_stage_events(
    frame: Any,
    *,
    timestamp_fields: tuple[str, ...],
    as_of: pd.Timestamp,
    stage_name: str,
    warnings: list[str],
) -> tuple[
    dict[str, dict[str, pd.Timestamp]],
    set[str],
]:
    events_by_order: dict[
        str,
        dict[str, pd.Timestamp],
    ] = {}
    ambiguous_orders: set[str] = set()

    if not isinstance(frame, pd.DataFrame):
        warnings.append(
            f"{stage_name} source is unavailable for benchmarks."
        )
        return events_by_order, ambiguous_orders

    for row in frame.to_dict(orient="records"):
        order_id = _normalized_text(row.get("order_id"))
        if not order_id:
            continue

        timestamps = {
            field: _parse_timestamp(row.get(field))
            for field in timestamp_fields
        }
        if any(timestamp is None for timestamp in timestamps.values()):
            continue
        if any(timestamp > as_of for timestamp in timestamps.values()):
            continue

        event = timestamps
        existing = events_by_order.get(order_id)
        if existing is None:
            events_by_order[order_id] = event
            continue

        if existing != event:
            ambiguous_orders.add(order_id)
            warnings.append(
                f"Conflicting duplicate {stage_name} records for "
                f"order {order_id} were excluded."
            )

    for order_id in ambiguous_orders:
        events_by_order.pop(order_id, None)

    return events_by_order, ambiguous_orders


def _historical_duration_benchmarks(
    datasets: Mapping[str, Any],
    as_of: pd.Timestamp,
) -> tuple[dict[str, float], dict[str, int], list[str]]:
    warnings: list[str] = []
    duration_sets: dict[str, list[float]] = {
        "picking": [],
        "packing": [],
        "assignment_wait": [],
    }

    picking_events, ambiguous_picking_orders = (
        _collect_unique_stage_events(
            datasets.get("picking"),
            timestamp_fields=("pick_start", "pick_end"),
            as_of=as_of,
            stage_name="picking",
            warnings=warnings,
        )
    )
    packing_events, ambiguous_packing_orders = (
        _collect_unique_stage_events(
            datasets.get("packing"),
            timestamp_fields=("pack_start", "pack_end"),
            as_of=as_of,
            stage_name="packing",
            warnings=warnings,
        )
    )
    assignment_events, ambiguous_assignment_orders = (
        _collect_unique_stage_events(
            datasets.get("delivery_rider"),
            timestamp_fields=("assignment_time",),
            as_of=as_of,
            stage_name="assignment",
            warnings=warnings,
        )
    )

    for order_id, event in picking_events.items():
        pick_start = event["pick_start"]
        pick_end = event["pick_end"]
        if pick_end < pick_start:
            continue
        duration_sets["picking"].append(
            float((pick_end - pick_start).total_seconds() / 60)
        )

    for order_id, event in packing_events.items():
        pack_start = event["pack_start"]
        pack_end = event["pack_end"]
        if pack_end < pack_start:
            continue
        if order_id in ambiguous_picking_orders:
            continue
        picking_event = picking_events.get(order_id)
        if (
            picking_event is not None
            and pack_start < picking_event["pick_end"]
        ):
            continue
        duration_sets["packing"].append(
            float((pack_end - pack_start).total_seconds() / 60)
        )

    for order_id, event in assignment_events.items():
        assignment_time = event["assignment_time"]
        if (
            order_id in ambiguous_picking_orders
            or order_id in ambiguous_packing_orders
            or order_id in ambiguous_assignment_orders
        ):
            continue
        packing_event = packing_events.get(order_id)
        if (
            packing_event is None
            or assignment_time < packing_event["pack_end"]
        ):
            continue
        picking_event = picking_events.get(order_id)
        if (
            picking_event is not None
            and packing_event["pack_start"]
            < picking_event["pick_end"]
        ):
            continue
        duration_sets["assignment_wait"].append(
            float(
                (assignment_time - packing_event["pack_end"])
                .total_seconds()
                / 60
            )
        )

    benchmarks = {}
    counts = {}
    minimum_records = 10
    for name, durations in duration_sets.items():
        counts[name] = len(durations)
        if len(durations) >= minimum_records:
            benchmarks[name] = float(pd.Series(durations).median())

    if not benchmarks:
        warnings.append(
            "No validated historical duration benchmark met the "
            "minimum sample size."
        )

    return benchmarks, counts, warnings


def _pre_prediction_exception_contribution(
    exception_records: Sequence[Mapping[str, Any]],
    order_id: str,
    as_of: pd.Timestamp,
) -> tuple[int, dict[str, Any] | None, list[str]]:
    warnings: list[str] = []
    matching: list[Mapping[str, Any]] = []

    for record in exception_records:
        if _normalized_text(record.get("order_id")) != order_id:
            continue
        detected_at = _parse_timestamp(record.get("detected_at"))
        if detected_at is None:
            warnings.append(
                "An exception for this order has an invalid or missing "
                "detected_at timestamp and was ignored."
            )
            continue
        if detected_at > as_of:
            warnings.append(
                "A future exception was ignored for this prediction."
            )
            continue
        matching.append(record)

    if not matching:
        return 0, None, warnings

    category_contributions = []
    for record in matching:
        category = _normalized_text(record.get("category"))
        if not category:
            warnings.append(
                "An exception for this order has no category and was "
                "ignored."
            )
            continue
        if category not in EXCEPTION_RISK_CONTRIBUTIONS:
            warnings.append(
                f"Unknown exception category '{category}' was ignored."
            )
            continue
        contribution = EXCEPTION_RISK_CONTRIBUTIONS[category]
        category_contributions.append((contribution, category))

    if not category_contributions:
        return 0, None, warnings

    contribution, category = max(
        category_contributions,
        key=lambda item: item[0],
    )
    return contribution, {
        "feature": "pre_prediction_exception",
        "observed_evidence": (
            f"Highest-severity matching exception category: {category}"
        ),
        "direction": "increases_risk",
        "contribution": contribution,
    }, warnings


def _duration_benchmark_contributor(
    *,
    feature: str,
    elapsed_minutes: float | None,
    benchmark_minutes: float | None,
) -> dict[str, Any] | None:
    if elapsed_minutes is None or benchmark_minutes is None:
        return None

    if elapsed_minutes > benchmark_minutes * 1.5:
        contribution = 12
        evidence = (
            f"{elapsed_minutes:.2f} minutes elapsed versus "
            f"{benchmark_minutes:.2f} minute median"
        )
    elif elapsed_minutes > benchmark_minutes:
        contribution = 6
        evidence = (
            f"{elapsed_minutes:.2f} minutes elapsed versus "
            f"{benchmark_minutes:.2f} minute median"
        )
    elif elapsed_minutes < benchmark_minutes * 0.75:
        contribution = -4
        evidence = (
            f"{elapsed_minutes:.2f} minutes elapsed versus "
            f"{benchmark_minutes:.2f} minute median"
        )
    else:
        contribution = 0
        evidence = (
            f"{elapsed_minutes:.2f} minutes elapsed versus "
            f"{benchmark_minutes:.2f} minute median"
        )

    return {
        "feature": feature,
        "observed_evidence": evidence,
        "direction": (
            "increases_risk"
            if contribution > 0
            else "reduces_risk"
            if contribution < 0
            else "neutral"
        ),
        "contribution": contribution,
    }


def _unavailable_result(
    *,
    order_id: str,
    status: str,
    reason: str,
    warnings: list[str],
) -> dict[str, Any]:
    return {
        "order_id": order_id,
        "order_status": status,
        "prediction_status": "unavailable",
        "risk": "unavailable",
        "score": None,
        "raw_score": None,
        "risk_score": None,
        "score_clipped": False,
        "contributors": [],
        "reason": reason,
        "data_quality": {
            "warnings": warnings,
            "essential_fields_missing": [reason],
        },
    }


def _excluded_result(
    *,
    order_id: str,
    status: str,
    reason: str,
) -> dict[str, Any]:
    return {
        "order_id": order_id,
        "order_status": status,
        "prediction_status": "excluded",
        "risk": "excluded",
        "score": None,
        "raw_score": None,
        "risk_score": None,
        "score_clipped": False,
        "contributors": [],
        "reason": reason,
        "data_quality": {
            "warnings": [],
            "essential_fields_missing": [],
        },
    }


def _stage_evidence(
    order: Mapping[str, Any],
    stage: str,
    prediction_time: pd.Timestamp,
) -> tuple[
    dict[str, pd.Timestamp | None],
    list[str],
    list[str],
]:
    timestamp_fields = (
        "order_time",
        "pick_start",
        "pick_end",
        "pack_start",
        "pack_end",
        "assignment_time",
        "pickup_time",
    )
    timestamps = {
        field: _parse_timestamp(order.get(field))
        for field in timestamp_fields
    }
    warnings: list[str] = []
    missing: list[str] = []

    for field, timestamp in timestamps.items():
        if timestamp is not None and timestamp > prediction_time:
            warnings.append(
                f"A future {field} timestamp was ignored."
            )
            timestamps[field] = None
            missing.append(f"future_{field}")

    required_by_stage = {
        "Picking": ("order_time", "pick_start"),
        "Packing": (
            "order_time",
            "pick_start",
            "pick_end",
            "pack_start",
        ),
        "Awaiting Rider": (
            "order_time",
            "pick_start",
            "pick_end",
            "pack_start",
            "pack_end",
        ),
        "Out for Delivery": (
            "order_time",
            "pick_start",
            "pick_end",
            "pack_start",
            "pack_end",
            "assignment_time",
            "pickup_time",
        ),
    }
    allowed_by_stage = {
        "Picking": {"order_time", "pick_start"},
        "Packing": {
            "order_time",
            "pick_start",
            "pick_end",
            "pack_start",
        },
        "Awaiting Rider": {
            "order_time",
            "pick_start",
            "pick_end",
            "pack_start",
            "pack_end",
        },
        "Out for Delivery": set(timestamp_fields),
    }

    for field in required_by_stage[stage]:
        if timestamps[field] is None:
            missing.append(f"missing_{field}")
            warnings.append(
                f"{field} is missing or invalid for stage {stage}."
            )

    for field in timestamp_fields:
        if (
            timestamps[field] is not None
            and field not in allowed_by_stage[stage]
        ):
            warnings.append(
                f"{field} contradicts current stage {stage}."
            )
            missing.append(f"contradictory_{field}")

    observed_sequence = [
        timestamps[field]
        for field in timestamp_fields
        if timestamps[field] is not None
    ]
    if any(
        later < earlier
        for earlier, later in zip(
            observed_sequence,
            observed_sequence[1:],
        )
    ):
        warnings.append(
            "Stage timestamps are not in valid chronological sequence."
        )
        missing.append("invalid_stage_sequence")

    return timestamps, warnings, missing


def score_active_order(
    order: Mapping[str, Any],
    *,
    as_of: Any,
    datasets: Mapping[str, Any] | None = None,
    exception_records: Sequence[Mapping[str, Any]] | None = None,
    historical_benchmarks: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Score one active order using prediction-time evidence only."""
    order_id = _normalized_text(order.get("order_id")) or "Unknown"
    order_status = _normalized_text(order.get("order_status"))

    if order_status == CANCELLED_ORDER_STATUS:
        return _excluded_result(
            order_id=order_id,
            status=order_status,
            reason="cancelled_order_not_scored",
        )
    if order_status == FAILED_DELIVERY_ORDER_STATUS:
        return _excluded_result(
            order_id=order_id,
            status=order_status,
            reason="delivery_failed_order_not_scored",
        )
    if order_status != ACTIVE_ORDER_STATUS:
        return _excluded_result(
            order_id=order_id,
            status=order_status or "Unknown",
            reason="order_not_active",
        )

    prediction_time = _parse_timestamp(as_of)
    if prediction_time is None:
        return _unavailable_result(
            order_id=order_id,
            status=order_status,
            reason="invalid_prediction_time",
            warnings=["The prediction timestamp is missing or invalid."],
        )

    order_time = _parse_timestamp(order.get("order_time"))
    promised_time = _parse_timestamp(
        order.get("promised_delivery_time")
    )
    if order_time is None or promised_time is None:
        return _unavailable_result(
            order_id=order_id,
            status=order_status,
            reason="missing_or_invalid_order_timestamps",
            warnings=[
                "Order time or promised delivery time is missing or invalid."
            ],
        )
    if promised_time <= order_time:
        return _unavailable_result(
            order_id=order_id,
            status=order_status,
            reason="invalid_promise_window",
            warnings=[
                "Promised delivery time must be after order time."
            ],
        )
    if order_time > prediction_time:
        return _unavailable_result(
            order_id=order_id,
            status=order_status,
            reason="order_not_yet_observable",
            warnings=["The order timestamp is after the prediction time."],
        )

    stage = _normalized_text(order.get("current_stage"))
    if stage not in KNOWN_STAGES:
        return _unavailable_result(
            order_id=order_id,
            status=order_status,
            reason="unknown_current_stage",
            warnings=[
                "The current operational stage is missing or unsupported."
            ],
        )

    warnings: list[str] = []
    missing_essential_fields: list[str] = []
    contributors: list[dict[str, Any]] = []
    remaining_minutes = (
        promised_time - prediction_time
    ).total_seconds() / 60

    if remaining_minutes <= 0:
        remaining_contribution = 40
        evidence = (
            f"Promise passed by {abs(remaining_minutes):.2f} minutes"
        )
    elif remaining_minutes <= 5:
        remaining_contribution = 30
        evidence = f"{remaining_minutes:.2f} minutes remain"
    elif remaining_minutes <= 10:
        remaining_contribution = 22
        evidence = f"{remaining_minutes:.2f} minutes remain"
    elif remaining_minutes <= 15:
        remaining_contribution = 14
        evidence = f"{remaining_minutes:.2f} minutes remain"
    elif remaining_minutes <= 20:
        remaining_contribution = 8
        evidence = f"{remaining_minutes:.2f} minutes remain"
    elif remaining_minutes <= 30:
        remaining_contribution = 0
        evidence = f"{remaining_minutes:.2f} minutes remain"
    elif remaining_minutes <= 45:
        remaining_contribution = -4
        evidence = f"{remaining_minutes:.2f} minutes remain"
    else:
        remaining_contribution = -8
        evidence = f"{remaining_minutes:.2f} minutes remain"

    _add_contributor(
        contributors,
        feature="remaining_minutes",
        evidence=evidence,
        direction=(
            "increases_risk"
            if remaining_contribution > 0
            else "reduces_risk"
            if remaining_contribution < 0
            else "neutral"
        ),
        contribution=remaining_contribution,
    )
    stage_evidence = {
        "Picking": "Current stage is Picking; picking is pending",
        "Packing": "Current stage is Packing; packing is pending",
        "Awaiting Rider": (
            "Current stage is Awaiting Rider; rider assignment is missing"
        ),
        "Out for Delivery": "Current stage is Out for Delivery",
    }
    _add_contributor(
        contributors,
        feature="current_stage",
        evidence=stage_evidence[stage],
        direction="increases_risk",
        contribution=STAGE_RISK_CONTRIBUTIONS[stage],
    )

    timestamps, stage_warnings, stage_missing = _stage_evidence(
        order,
        stage,
        prediction_time,
    )
    warnings.extend(stage_warnings)
    missing_essential_fields.extend(stage_missing)
    pick_start = timestamps["pick_start"]
    pick_end = timestamps["pick_end"]
    pack_start = timestamps["pack_start"]
    pack_end = timestamps["pack_end"]
    assignment_time = timestamps["assignment_time"]
    pickup_time = timestamps["pickup_time"]

    if stage in {"Packing", "Awaiting Rider", "Out for Delivery"}:
        _add_contributor(
            contributors,
            feature="picking_state",
            evidence="Picking is complete",
            direction="reduces_risk",
            contribution=-4,
        )
    if stage in {"Awaiting Rider", "Out for Delivery"}:
        _add_contributor(
            contributors,
            feature="packing_state",
            evidence="Packing is complete",
            direction="reduces_risk",
            contribution=-4,
        )
    if stage == "Out for Delivery":
        _add_contributor(
            contributors,
            feature="rider_assignment_state",
            evidence="Rider assignment is complete",
            direction="reduces_risk",
            contribution=-4,
        )
        _add_contributor(
            contributors,
            feature="rider_pickup_state",
            evidence="Rider pickup is complete",
            direction="reduces_risk",
            contribution=-4,
        )

    if missing_essential_fields:
        return _unavailable_result(
            order_id=order_id,
            status=order_status,
            reason="missing_or_invalid_stage_evidence",
            warnings=warnings,
        )

    benchmarks = dict(historical_benchmarks or {})
    benchmark_counts: dict[str, int] = {}
    benchmark_warnings: list[str] = []
    if isinstance(historical_benchmarks, _BenchmarkSnapshot):
        benchmark_counts = dict(historical_benchmarks.counts)
        benchmark_warnings = list(historical_benchmarks.warnings)
    elif datasets is not None:
        benchmarks, benchmark_counts, benchmark_warnings = (
            _historical_duration_benchmarks(datasets, prediction_time)
        )
    warnings.extend(benchmark_warnings)

    elapsed_by_feature = {
        "picking_duration": (
            (prediction_time - pick_start).total_seconds() / 60
            if pick_start is not None
            else None
        ),
        "packing_duration": (
            (prediction_time - pack_start).total_seconds() / 60
            if pack_start is not None
            else None
        ),
        "assignment_wait": (
            (prediction_time - pack_end).total_seconds() / 60
            if pack_end is not None
            else None
        ),
        "delivery_duration": (
            (prediction_time - pickup_time).total_seconds() / 60
            if pickup_time is not None
            else None
        ),
    }
    benchmark_feature = {
        "Picking": ("picking_duration", "picking"),
        "Packing": ("packing_duration", "packing"),
        "Awaiting Rider": ("assignment_wait", "assignment_wait"),
        "Out for Delivery": (None, None),
    }
    elapsed_feature, benchmark_name = benchmark_feature[stage]
    duration_contributor = None
    if elapsed_feature is not None:
        duration_contributor = _duration_benchmark_contributor(
            feature=f"{elapsed_feature}_benchmark",
            elapsed_minutes=elapsed_by_feature[elapsed_feature],
            benchmark_minutes=benchmarks.get(benchmark_name),
        )
    if duration_contributor is not None:
        contributors.append(duration_contributor)

    exception_contribution, exception_contributor, exception_warnings = (
        _pre_prediction_exception_contribution(
            exception_records or [],
            order_id,
            prediction_time,
        )
    )
    warnings.extend(exception_warnings)
    if exception_contributor is not None:
        contributors.append(exception_contributor)

    raw_score = sum(
        contributor["contribution"] for contributor in contributors
    )
    risk_score, score_clipped = _bounded_score(raw_score)
    risk = _risk_band(risk_score)

    return {
        "order_id": order_id,
        "order_status": order_status,
        "prediction_status": "available",
        "risk": risk,
        "score": risk_score,
        "raw_score": raw_score,
        "risk_score": risk_score,
        "score_clipped": score_clipped,
        "remaining_minutes": round(remaining_minutes, 2),
        "current_stage": stage,
        "contributors": contributors,
        "data_quality": {
            "warnings": warnings,
            "essential_fields_missing": [],
            "historical_benchmark_available": (
                benchmark_name in benchmarks
            ),
            "historical_benchmark_record_count": (
                benchmark_counts.get(benchmark_name, 0)
            ),
        },
    }


def build_sla_risk_intelligence(
    datasets: Mapping[str, Any],
    exception_records: Sequence[Mapping[str, Any]] | None,
    *,
    as_of: Any,
) -> dict[str, Any]:
    """Score all orders in a dataset and separate non-active statuses."""
    prediction_time = _parse_timestamp(as_of)
    if prediction_time is None:
        return {
            "data_context": {
                "classification": "synthetic_snapshot",
                "live_operations": False,
                "as_of": None,
            },
            "scoring_definitions": SCORING_DEFINITIONS,
            "predictions": [],
            "summary": {
                "total_orders": 0,
                "evaluated_orders": 0,
                "available": 0,
                "unavailable": 0,
                "excluded": 0,
                "excluded_by_status": {},
            },
            "warnings": ["The prediction timestamp is missing or invalid."],
        }

    orders_frame = datasets.get("orders")
    if not isinstance(orders_frame, pd.DataFrame):
        return {
            "data_context": {
                "classification": "synthetic_snapshot",
                "live_operations": False,
                "as_of": prediction_time.tz_convert(
                    PROJECT_TIMEZONE
                ).isoformat(),
            },
            "scoring_definitions": SCORING_DEFINITIONS,
            "predictions": [],
            "summary": {
                "total_orders": 0,
                "evaluated_orders": 0,
                "available": 0,
                "unavailable": 0,
                "excluded": 0,
                "excluded_by_status": {},
            },
            "warnings": ["orders source is unavailable."],
        }

    order_records = orders_frame.to_dict(orient="records")
    has_active_orders = any(
        _normalized_text(order.get("order_status")) == ACTIVE_ORDER_STATUS
        for order in order_records
    )
    benchmark_snapshot = None
    if has_active_orders:
        benchmarks, benchmark_counts, benchmark_warnings = (
            _historical_duration_benchmarks(datasets, prediction_time)
        )
        benchmark_snapshot = _BenchmarkSnapshot(
            benchmarks,
            benchmark_counts,
            benchmark_warnings,
        )

    predictions = []
    for order in order_records:
        predictions.append(
            score_active_order(
                order,
                as_of=prediction_time,
                datasets=None,
                exception_records=exception_records,
                historical_benchmarks=benchmark_snapshot,
            )
        )

    available = sum(
        prediction["prediction_status"] == "available"
        for prediction in predictions
    )
    unavailable = sum(
        prediction["prediction_status"] == "unavailable"
        for prediction in predictions
    )
    excluded_by_status = {}
    for prediction in predictions:
        if prediction["prediction_status"] != "excluded":
            continue
        status = prediction["order_status"] or "Unknown"
        excluded_by_status[status] = (
            excluded_by_status.get(status, 0) + 1
        )
    excluded = sum(excluded_by_status.values())
    evaluated = available + unavailable

    return {
        "data_context": {
            "classification": "synthetic_snapshot",
            "live_operations": False,
            "as_of": prediction_time.tz_convert(
                PROJECT_TIMEZONE
            ).isoformat(),
        },
        "scoring_definitions": SCORING_DEFINITIONS,
        "predictions": predictions,
        "summary": {
            "total_orders": len(predictions),
            "evaluated_orders": evaluated,
            "available": available,
            "unavailable": unavailable,
            "excluded": excluded,
            "excluded_by_status": excluded_by_status,
        },
        "warnings": [],
    }
