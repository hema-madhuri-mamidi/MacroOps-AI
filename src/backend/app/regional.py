from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd


METRIC_DEFINITIONS = {
    "total_orders": {
        "label": "Total orders",
        "formula": "count(order_id)",
        "denominator": "All order records for the selected stores",
        "source_datasets": ["orders"],
        "unit": "orders",
    },
    "delivered_orders": {
        "label": "Delivered orders",
        "formula": 'count(order_status == "Delivered")',
        "denominator": "All order records for the selected stores",
        "source_datasets": ["orders"],
        "unit": "orders",
    },
    "cancelled_orders": {
        "label": "Cancelled orders",
        "formula": 'count(order_status == "Cancelled")',
        "denominator": "All order records for the selected stores",
        "source_datasets": ["orders"],
        "unit": "orders",
    },
    "in_progress_orders": {
        "label": "In-progress orders",
        "formula": 'count(order_status == "In Progress")',
        "denominator": "All order records for the selected stores",
        "source_datasets": ["orders"],
        "unit": "orders",
    },
    "failed_delivery_orders": {
        "label": "Failed-delivery orders",
        "formula": 'count(order_status == "Delivery Failed")',
        "denominator": "All order records for the selected stores",
        "source_datasets": ["orders"],
        "unit": "orders",
    },
    "sla_compliance": {
        "label": "SLA compliance",
        "formula": 'on-time delivered / all delivered',
        "denominator": 'order_status == "Delivered"',
        "source_datasets": ["orders"],
        "unit": "percent",
    },
    "historical_breached_orders": {
        "label": "Historical breached orders",
        "formula": 'count(sla_status == "Breached")',
        "denominator": "All order records for the selected stores",
        "source_datasets": ["orders"],
        "unit": "orders",
    },
    "active_at_risk_orders": {
        "label": "Active at-risk orders",
        "formula": (
            'count(order_status == "In Progress" '
            'and sla_status == "At Risk")'
        ),
        "denominator": "All order records for the selected stores",
        "source_datasets": ["orders"],
        "unit": "orders",
    },
    "active_breached_orders": {
        "label": "Active breached orders",
        "formula": (
            'count(order_status == "In Progress" '
            'and sla_status == "Breached")'
        ),
        "denominator": "All order records for the selected stores",
        "source_datasets": ["orders"],
        "unit": "orders",
    },
    "average_picking_time_minutes": {
        "label": "Average valid picking duration",
        "formula": "mean(pick_end - pick_start)",
        "denominator": "Valid, non-negative pick timestamp pairs",
        "source_datasets": ["picking"],
        "unit": "minutes",
    },
    "average_packing_time_minutes": {
        "label": "Average valid packing duration",
        "formula": "mean(pack_end - pack_start)",
        "denominator": "Valid, non-negative pack timestamp pairs",
        "source_datasets": ["packing"],
        "unit": "minutes",
    },
    "mis_pick_count": {
        "label": "Mis-pick count",
        "formula": 'count(mis_pick_flag == "true")',
        "denominator": "Picking records with a valid mis-pick flag",
        "source_datasets": ["picking"],
        "unit": "records",
    },
    "mis_pick_rate": {
        "label": "Mis-pick rate",
        "formula": 'true mis-pick flags / valid mis-pick flags',
        "denominator": "Picking records with a valid mis-pick flag",
        "source_datasets": ["picking"],
        "unit": "percent",
    },
    "packing_issue_count": {
        "label": "Packing issue count",
        "formula": 'count(packing_issue_flag == "true")',
        "denominator": "Packing records with a valid issue flag",
        "source_datasets": ["packing"],
        "unit": "records",
    },
    "packing_issue_rate": {
        "label": "Packing issue rate",
        "formula": 'true packing issue flags / valid packing issue flags',
        "denominator": "Packing records with a valid issue flag",
        "source_datasets": ["packing"],
        "unit": "percent",
    },
    "inventory_mismatch_count": {
        "label": "Inventory mismatch count",
        "formula": "count(system_stock != counted_shelf_stock)",
        "denominator": "Inventory records with two valid stock values",
        "source_datasets": ["inventory"],
        "unit": "records",
    },
    "inventory_mismatch_rate": {
        "label": "Inventory mismatch rate",
        "formula": "inventory mismatches / valid inventory records",
        "denominator": "Inventory records with two valid stock values",
        "source_datasets": ["inventory"],
        "unit": "percent",
    },
    "average_assignment_to_delivery_minutes": {
        "label": "Average assignment-to-delivery duration",
        "formula": "mean(delivery_time - assignment_time)",
        "denominator": "Valid, non-negative assignment/delivery pairs",
        "source_datasets": ["delivery_rider"],
        "unit": "minutes",
    },
    "failed_delivery_attempt_count": {
        "label": "Failed delivery attempt count",
        "formula": 'count(failed_attempt_flag == "true")',
        "denominator": "Delivery records with a valid failed-attempt flag",
        "source_datasets": ["delivery_rider"],
        "unit": "records",
    },
    "failed_delivery_attempt_rate": {
        "label": "Failed delivery attempt rate",
        "formula": (
            'true failed-attempt flags / valid failed-attempt flags'
        ),
        "denominator": "Delivery records with a valid failed-attempt flag",
        "source_datasets": ["delivery_rider"],
        "unit": "percent",
    },
    "unresolved_exceptions": {
        "label": "Unresolved exceptions",
        "formula": (
            'count(status != "Resolved" and status != "Resolved/Closed")'
        ),
        "denominator": "Exception records with a valid status",
        "source_datasets": ["exceptions"],
        "unit": "exceptions",
    },
}


def _source_status(
    datasets: Mapping[str, Any],
    name: str,
    required_columns: set[str],
) -> dict[str, Any]:
    frame = datasets.get(name)
    if not isinstance(frame, pd.DataFrame):
        return {
            "available": False,
            "record_count": 0,
            "missing_columns": sorted(required_columns),
            "reason": "source_data_missing",
        }

    missing_columns = sorted(required_columns - set(frame.columns))
    return {
        "available": not missing_columns,
        "record_count": int(len(frame)),
        "missing_columns": missing_columns,
        "reason": (
            "source_columns_missing"
            if missing_columns
            else None
        ),
    }


def _exception_source_status(
    exception_records: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    if exception_records is None:
        return {
            "available": False,
            "record_count": 0,
            "missing_columns": [],
            "reason": "source_data_missing",
        }

    return {
        "available": True,
        "record_count": len(exception_records),
        "missing_columns": [],
        "reason": None,
    }


def _metric(
    value: int | float | None,
    *,
    valid_record_count: int,
    source_record_count: int,
    available: bool,
    reason: str | None = None,
) -> dict[str, Any]:
    return {
        "value": value,
        "valid_record_count": int(valid_record_count),
        "source_record_count": int(source_record_count),
        "available": available,
        "reason": reason,
    }


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(numerator / denominator * 100, 2)


def _duration_minutes(start: Any, end: Any) -> float | None:
    if pd.isna(start) or pd.isna(end):
        return None

    try:
        start_time = pd.to_datetime(start, errors="coerce", utc=True)
        end_time = pd.to_datetime(end, errors="coerce", utc=True)
    except (TypeError, ValueError):
        return None

    if pd.isna(start_time) or pd.isna(end_time):
        return None
    if end_time < start_time:
        return None

    duration = (end_time - start_time).total_seconds() / 60
    return float(duration) if duration >= 0 else None


def _boolean_flag(value: Any) -> bool | None:
    if pd.isna(value):
        return None
    normalized = str(value).strip().casefold()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    return None


def _numeric(value: Any) -> float | None:
    if pd.isna(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if pd.notna(number) else None


def _normalized_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _normalized_key(value: Any) -> str:
    return _normalized_text(value).casefold()


def _valid_status(value: Any) -> str | None:
    normalized = _normalized_text(value)
    return normalized if normalized else None


def _records(frame: pd.DataFrame | None) -> list[dict[str, Any]]:
    if frame is None:
        return []
    return frame.to_dict(orient="records")


def _source_missing_metric(
    reason: str,
) -> dict[str, Any]:
    return _metric(
        None,
        valid_record_count=0,
        source_record_count=0,
        available=False,
        reason=reason,
    )


def _calculate_metrics(
    *,
    orders: list[dict[str, Any]],
    picking: list[dict[str, Any]],
    packing: list[dict[str, Any]],
    delivery: list[dict[str, Any]],
    inventory: list[dict[str, Any]],
    exceptions: list[dict[str, Any]],
    source_status: Mapping[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    order_source = source_status["orders"]
    picking_source = source_status["picking"]
    packing_source = source_status["packing"]
    delivery_source = source_status["delivery_rider"]
    inventory_source = source_status["inventory"]
    exception_source = source_status["exceptions"]

    metrics: dict[str, dict[str, Any]] = {}

    if order_source["available"]:
        order_count = len(orders)
        delivered = [
            row for row in orders
            if _normalized_text(row.get("order_status")) == "Delivered"
        ]
        on_time_delivered = [
            row for row in delivered
            if _normalized_text(row.get("sla_status")) == "On Time"
        ]
        cancelled = [
            row for row in orders
            if _normalized_text(row.get("order_status")) == "Cancelled"
        ]
        in_progress = [
            row for row in orders
            if _normalized_text(row.get("order_status")) == "In Progress"
        ]
        failed_delivery = [
            row for row in orders
            if _normalized_text(row.get("order_status")) == "Delivery Failed"
        ]
        historical_breached = [
            row for row in orders
            if _normalized_text(row.get("sla_status")) == "Breached"
        ]
        active_at_risk = [
            row for row in in_progress
            if _normalized_text(row.get("sla_status")) == "At Risk"
        ]
        active_breached = [
            row for row in in_progress
            if _normalized_text(row.get("sla_status")) == "Breached"
        ]

        metrics["total_orders"] = _metric(
            order_count,
            valid_record_count=order_count,
            source_record_count=order_count,
            available=True,
        )
        metrics["delivered_orders"] = _metric(
            len(delivered),
            valid_record_count=len(delivered),
            source_record_count=order_count,
            available=True,
        )
        metrics["cancelled_orders"] = _metric(
            len(cancelled),
            valid_record_count=len(cancelled),
            source_record_count=order_count,
            available=True,
        )
        metrics["in_progress_orders"] = _metric(
            len(in_progress),
            valid_record_count=len(in_progress),
            source_record_count=order_count,
            available=True,
        )
        metrics["failed_delivery_orders"] = _metric(
            len(failed_delivery),
            valid_record_count=len(failed_delivery),
            source_record_count=order_count,
            available=True,
        )
        metrics["sla_compliance"] = _metric(
            _rate(len(on_time_delivered), len(delivered)),
            valid_record_count=len(delivered),
            source_record_count=order_count,
            available=len(delivered) > 0,
            reason=None if len(delivered) > 0 else "zero_denominator",
        )
        metrics["historical_breached_orders"] = _metric(
            len(historical_breached),
            valid_record_count=len(historical_breached),
            source_record_count=order_count,
            available=True,
        )
        metrics["active_at_risk_orders"] = _metric(
            len(active_at_risk),
            valid_record_count=len(active_at_risk),
            source_record_count=order_count,
            available=True,
        )
        metrics["active_breached_orders"] = _metric(
            len(active_breached),
            valid_record_count=len(active_breached),
            source_record_count=order_count,
            available=True,
        )
    else:
        for name in (
            "total_orders",
            "delivered_orders",
            "cancelled_orders",
            "in_progress_orders",
            "failed_delivery_orders",
            "sla_compliance",
            "historical_breached_orders",
            "active_at_risk_orders",
            "active_breached_orders",
        ):
            metrics[name] = _source_missing_metric(order_source["reason"])

    if picking_source["available"]:
        durations = [
            duration
            for row in picking
            if (
                duration := _duration_minutes(
                    row.get("pick_start"),
                    row.get("pick_end"),
                )
            ) is not None
        ]
        flags = [
            flag
            for row in picking
            if (
                flag := _boolean_flag(row.get("mis_pick_flag"))
            ) is not None
        ]
        picking_count = len(picking)
        metrics["average_picking_time_minutes"] = _metric(
            round(sum(durations) / len(durations), 2)
            if durations else None,
            valid_record_count=len(durations),
            source_record_count=picking_count,
            available=bool(durations),
            reason=None if durations else "zero_denominator",
        )
        metrics["mis_pick_count"] = _metric(
            sum(flags),
            valid_record_count=len(flags),
            source_record_count=picking_count,
            available=bool(flags),
            reason=None if flags else "zero_denominator",
        )
        metrics["mis_pick_rate"] = _metric(
            _rate(sum(flags), len(flags)),
            valid_record_count=len(flags),
            source_record_count=picking_count,
            available=bool(flags),
            reason=None if flags else "zero_denominator",
        )
    else:
        for name in (
            "average_picking_time_minutes",
            "mis_pick_count",
            "mis_pick_rate",
        ):
            metrics[name] = _source_missing_metric(picking_source["reason"])

    if packing_source["available"]:
        durations = [
            duration
            for row in packing
            if (
                duration := _duration_minutes(
                    row.get("pack_start"),
                    row.get("pack_end"),
                )
            ) is not None
        ]
        flags = [
            flag
            for row in packing
            if (
                flag := _boolean_flag(row.get("packing_issue_flag"))
            ) is not None
        ]
        packing_count = len(packing)
        metrics["average_packing_time_minutes"] = _metric(
            round(sum(durations) / len(durations), 2)
            if durations else None,
            valid_record_count=len(durations),
            source_record_count=packing_count,
            available=bool(durations),
            reason=None if durations else "zero_denominator",
        )
        metrics["packing_issue_count"] = _metric(
            sum(flags),
            valid_record_count=len(flags),
            source_record_count=packing_count,
            available=bool(flags),
            reason=None if flags else "zero_denominator",
        )
        metrics["packing_issue_rate"] = _metric(
            _rate(sum(flags), len(flags)),
            valid_record_count=len(flags),
            source_record_count=packing_count,
            available=bool(flags),
            reason=None if flags else "zero_denominator",
        )
    else:
        for name in (
            "average_packing_time_minutes",
            "packing_issue_count",
            "packing_issue_rate",
        ):
            metrics[name] = _source_missing_metric(packing_source["reason"])

    if inventory_source["available"]:
        valid_inventory = []
        for row in inventory:
            system_stock = _numeric(row.get("system_stock"))
            counted_stock = _numeric(row.get("counted_shelf_stock"))
            if system_stock is not None and counted_stock is not None:
                valid_inventory.append(system_stock != counted_stock)

        inventory_count = len(inventory)
        mismatch_count = sum(valid_inventory)
        metrics["inventory_mismatch_count"] = _metric(
            mismatch_count,
            valid_record_count=len(valid_inventory),
            source_record_count=inventory_count,
            available=bool(valid_inventory),
            reason=None if valid_inventory else "zero_denominator",
        )
        metrics["inventory_mismatch_rate"] = _metric(
            _rate(mismatch_count, len(valid_inventory)),
            valid_record_count=len(valid_inventory),
            source_record_count=inventory_count,
            available=bool(valid_inventory),
            reason=None if valid_inventory else "zero_denominator",
        )
    else:
        for name in (
            "inventory_mismatch_count",
            "inventory_mismatch_rate",
        ):
            metrics[name] = _source_missing_metric(inventory_source["reason"])

    if delivery_source["available"]:
        durations = [
            duration
            for row in delivery
            if (
                duration := _duration_minutes(
                    row.get("assignment_time"),
                    row.get("delivery_time"),
                )
            ) is not None
        ]
        flags = [
            flag
            for row in delivery
            if (
                flag := _boolean_flag(row.get("failed_attempt_flag"))
            ) is not None
        ]
        delivery_count = len(delivery)
        metrics["average_assignment_to_delivery_minutes"] = _metric(
            round(sum(durations) / len(durations), 2)
            if durations else None,
            valid_record_count=len(durations),
            source_record_count=delivery_count,
            available=bool(durations),
            reason=None if durations else "zero_denominator",
        )
        metrics["failed_delivery_attempt_count"] = _metric(
            sum(flags),
            valid_record_count=len(flags),
            source_record_count=delivery_count,
            available=bool(flags),
            reason=None if flags else "zero_denominator",
        )
        metrics["failed_delivery_attempt_rate"] = _metric(
            _rate(sum(flags), len(flags)),
            valid_record_count=len(flags),
            source_record_count=delivery_count,
            available=bool(flags),
            reason=None if flags else "zero_denominator",
        )
    else:
        for name in (
            "average_assignment_to_delivery_minutes",
            "failed_delivery_attempt_count",
            "failed_delivery_attempt_rate",
        ):
            metrics[name] = _source_missing_metric(delivery_source["reason"])

    if exception_source["available"]:
        statuses = [
            status
            for row in exceptions
            if (
                status := _valid_status(row.get("status"))
            ) is not None
        ]
        unresolved = sum(
            status.casefold() not in {"resolved", "resolved/closed"}
            for status in statuses
        )
        exception_count = len(exceptions)
        metrics["unresolved_exceptions"] = _metric(
            unresolved,
            valid_record_count=len(statuses),
            source_record_count=exception_count,
            available=True,
        )
    else:
        metrics["unresolved_exceptions"] = _source_missing_metric(
            exception_source["reason"]
        )

    return metrics


def _normalize_store_ids(
    store_ids: Sequence[str] | str | None,
) -> tuple[list[str], list[str], list[str]]:
    if store_ids is None:
        return [], [], []

    raw_values = [store_ids] if isinstance(store_ids, str) else store_ids
    requested: list[str] = []
    for value in raw_values:
        for item in str(value).split(","):
            normalized = item.strip()
            if normalized:
                requested.append(normalized)

    seen: set[str] = set()
    deduplicated: list[str] = []
    duplicates: list[str] = []
    for store_id in requested:
        key = store_id.casefold()
        if key in seen:
            if store_id not in duplicates:
                duplicates.append(store_id)
            continue
        seen.add(key)
        deduplicated.append(store_id)

    return requested, deduplicated, duplicates


def _store_records(
    datasets: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    status = _source_status(datasets, "stores", {"store_id"})
    if not status["available"]:
        return [], status

    frame = datasets["stores"]
    records = _records(frame)
    return records, status


def _select_stores(
    store_records: Sequence[Mapping[str, Any]],
    *,
    zone: str | None,
    store_ids: Sequence[str] | str | None,
) -> tuple[
    list[dict[str, Any]],
    dict[str, Any],
]:
    requested, deduplicated, duplicates = _normalize_store_ids(store_ids)
    store_by_key = {
        _normalized_key(store.get("store_id")): store
        for store in store_records
        if _normalized_key(store.get("store_id"))
    }

    unknown = [
        store_id
        for store_id in deduplicated
        if store_id.casefold() not in store_by_key
    ]
    zone_filter = _normalized_text(zone)
    selected = list(store_records)

    if store_ids is not None:
        selected = [
            store_by_key[store_id.casefold()]
            for store_id in deduplicated
            if store_id.casefold() in store_by_key
        ]

    if zone_filter:
        selected = [
            store for store in selected
            if _normalized_key(store.get("zone")) == zone_filter.casefold()
        ]

    selected_ids = [
        _normalized_text(store.get("store_id"))
        for store in selected
    ]
    selection = {
        "zone": zone_filter or None,
        "store_id_filter_applied": store_ids is not None,
        "requested_store_ids": requested,
        "deduplicated_store_ids": deduplicated,
        "duplicate_store_ids": duplicates,
        "unknown_store_ids": unknown,
        "selected_store_ids": selected_ids,
        "selected_store_count": len(selected),
        "empty_selection": not selected,
    }
    return selected, selection


def _filter_frame_by_store(
    frame: pd.DataFrame | None,
    store_ids: set[str],
) -> list[dict[str, Any]]:
    if frame is None:
        return []
    records = frame.to_dict(orient="records")
    return [
        record for record in records
        if _normalized_key(record.get("store_id")) in store_ids
    ]


def _filter_activity_by_store(
    frame: pd.DataFrame | None,
    order_store: Mapping[str, str],
) -> list[dict[str, Any]]:
    if frame is None:
        return []
    records = frame.to_dict(orient="records")
    return [
        record for record in records
        if _normalized_key(record.get("order_id")) in order_store
    ]


def _build_store_source_records(
    datasets: Mapping[str, Any],
    exception_records: Sequence[Mapping[str, Any]] | None,
    selected_store_ids: set[str],
) -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[str, dict[str, Any]],
]:
    source_status = {
        "orders": _source_status(
            datasets,
            "orders",
            {"order_id", "store_id", "order_status", "sla_status"},
        ),
        "picking": _source_status(
            datasets,
            "picking",
            {
                "order_id",
                "pick_start",
                "pick_end",
                "mis_pick_flag",
            },
        ),
        "packing": _source_status(
            datasets,
            "packing",
            {
                "order_id",
                "pack_start",
                "pack_end",
                "packing_issue_flag",
            },
        ),
        "delivery_rider": _source_status(
            datasets,
            "delivery_rider",
            {
                "order_id",
                "assignment_time",
                "delivery_time",
                "failed_attempt_flag",
            },
        ),
        "inventory": _source_status(
            datasets,
            "inventory",
            {
                "store_id",
                "system_stock",
                "counted_shelf_stock",
            },
        ),
        "exceptions": _exception_source_status(exception_records),
    }

    orders_frame = (
        datasets.get("orders")
        if source_status["orders"]["available"]
        else None
    )
    orders = _filter_frame_by_store(orders_frame, selected_store_ids)
    order_store = {
        _normalized_key(row.get("order_id")): _normalized_key(
            row.get("store_id")
        )
        for row in orders
        if _normalized_key(row.get("order_id"))
    }

    source_records = {
        "orders": orders,
        "picking": _filter_activity_by_store(
            datasets.get("picking")
            if source_status["picking"]["available"]
            else None,
            order_store,
        ),
        "packing": _filter_activity_by_store(
            datasets.get("packing")
            if source_status["packing"]["available"]
            else None,
            order_store,
        ),
        "delivery_rider": _filter_activity_by_store(
            datasets.get("delivery_rider")
            if source_status["delivery_rider"]["available"]
            else None,
            order_store,
        ),
        "inventory": _filter_frame_by_store(
            datasets.get("inventory")
            if source_status["inventory"]["available"]
            else None,
            selected_store_ids,
        ),
        "exceptions": [
            dict(record)
            for record in (exception_records or [])
            if _normalized_key(record.get("store_id")) in selected_store_ids
        ],
    }
    return source_records, source_status


def build_regional_cross_store(
    datasets: Mapping[str, Any],
    exception_records: Sequence[Mapping[str, Any]] | None,
    *,
    zone: str | None = None,
    store_ids: Sequence[str] | str | None = None,
) -> dict[str, Any]:
    """Build testable regional metrics without mutating source data."""
    store_records, store_source = _store_records(datasets)
    selected_stores, selection = _select_stores(
        store_records,
        zone=zone,
        store_ids=store_ids,
    )
    selected_store_ids = {
        _normalized_key(store.get("store_id"))
        for store in selected_stores
    }

    source_records, source_status = _build_store_source_records(
        datasets,
        exception_records,
        selected_store_ids,
    )
    source_status["stores"] = store_source

    per_store = []
    for store in selected_stores:
        store_id = _normalized_text(store.get("store_id"))
        store_key = store_id.casefold()
        store_source_records, store_source_status = (
            _build_store_source_records(
                datasets,
                exception_records,
                {store_key},
            )
        )
        per_store.append({
            "store_id": store_id,
            "store_name": _normalized_text(store.get("store_name")),
            "zone": _normalized_text(store.get("zone")),
            "status": _normalized_text(store.get("status")),
            "metrics": _calculate_metrics(
                orders=store_source_records["orders"],
                picking=store_source_records["picking"],
                packing=store_source_records["packing"],
                delivery=store_source_records["delivery_rider"],
                inventory=store_source_records["inventory"],
                exceptions=store_source_records["exceptions"],
                source_status=store_source_status,
            ),
        })

    regional_source_status = {
        name: dict(status)
        for name, status in source_status.items()
        if name != "stores"
    }
    if not selected_stores:
        regional_source_status = {
            name: {
                **status,
                "available": False,
                "reason": "no_selected_stores",
            }
            for name, status in regional_source_status.items()
        }

    regional_metrics = _calculate_metrics(
        orders=source_records["orders"],
        picking=source_records["picking"],
        packing=source_records["packing"],
        delivery=source_records["delivery_rider"],
        inventory=source_records["inventory"],
        exceptions=source_records["exceptions"],
        source_status=regional_source_status,
    )

    missing_datasets = [
        name
        for name, status in source_status.items()
        if not status["available"]
    ]
    warnings = []
    if selection["unknown_store_ids"]:
        warnings.append("Unknown store IDs were ignored.")
    if selection["duplicate_store_ids"]:
        warnings.append("Duplicate store IDs were deduplicated.")
    if selection["empty_selection"]:
        warnings.append("No stores matched the requested filters.")
    if missing_datasets:
        warnings.append(
            "Some source datasets are unavailable; affected metrics "
            "are marked unavailable."
        )

    return {
        "data_context": {
            "classification": "synthetic_snapshot",
            "live_operations": False,
        },
        "selection": selection,
        "sources": source_status,
        "metric_definitions": METRIC_DEFINITIONS,
        "stores": per_store,
        "regional": {
            "metrics": regional_metrics,
            "selected_store_count": len(selected_stores),
        },
        "warnings": warnings,
    }
