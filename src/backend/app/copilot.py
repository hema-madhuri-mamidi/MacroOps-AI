from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import pandas as pd

from src.backend.app.kpis import calculate_kpis
from src.backend.app.sla import get_sla_orders, get_sla_summary


EvidenceScope = Literal["network", "store", "order", "exception"]

RUNTIME_DATASETS = (
    "stores",
    "orders",
    "order_items",
    "inventory",
    "picking",
    "packing",
    "delivery_rider",
    "rider_availability",
    "exceptions",
)

OPTIONAL_DATASETS = {"stores", "rider_availability"}

REQUIRED_COLUMNS = {
    "orders": {
        "order_id",
        "store_id",
        "order_status",
        "sla_status",
        "order_time",
        "promised_delivery_time",
        "delivery_time",
        "current_stage",
    },
    "order_items": {
        "order_id",
        "store_id",
        "sku_id",
        "quantity_ordered",
        "quantity_picked",
    },
    "inventory": {
        "store_id",
        "sku_id",
        "system_stock",
        "counted_shelf_stock",
    },
    "picking": {"order_id", "pick_start", "pick_end"},
    "packing": {"order_id", "pack_start", "pack_end"},
    "delivery_rider": {
        "order_id",
        "assignment_time",
        "pickup_time",
        "delivery_time",
        "failed_attempt_flag",
    },
    "exceptions": {
        "exception_id",
        "category",
        "order_id",
        "store_id",
        "sku_id",
        "detected_at",
        "status",
    },
}

RECORD_ID_FIELDS = {
    "orders": ("order_id",),
    "picking": ("order_id",),
    "packing": ("order_id",),
    "delivery_rider": ("order_id",),
    "exceptions": ("exception_id",),
    "inventory": ("store_id", "sku_id"),
    "order_items": ("order_id", "sku_id"),
    "rider_availability": ("store_id", "snapshot_time"),
    "stores": ("store_id",),
    "sop_knowledge": ("document_id", "section"),
}

EVIDENCE_DATASETS = (
    "orders",
    "picking",
    "packing",
    "delivery_rider",
    "exceptions",
    "inventory",
    "order_items",
)

TIMESTAMP_FIELDS = {
    "orders": ("promised_delivery_time", "delivery_time"),
    "picking": ("pick_start", "pick_end"),
    "packing": ("pack_start", "pack_end"),
    "delivery_rider": ("assignment_time", "pickup_time", "delivery_time"),
}

DELAY_EXCEPTION_STAGES = {
    "picking delay": "picking",
    "packing delay": "packing",
    "rider assignment delay": "rider_assignment_wait",
    "delivery delay": "delivery",
}

def build_operational_evidence(
    scope: EvidenceScope = "network",
    scope_id: str | None = None,
    datasets: Mapping[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Build deterministic, traceable evidence from the synthetic snapshot."""
    if scope not in {"network", "store", "order", "exception"}:
        raise ValueError(f"Unsupported evidence scope: {scope}")
    if scope == "network" and scope_id is not None:
        raise ValueError("scope_id must be omitted for network scope")
    if scope != "network" and (scope_id is None or not scope_id.strip()):
        raise ValueError(f"scope_id is required for {scope} scope")

    source_datasets = _resolve_datasets(datasets)
    runtime_datasets = {
        name: frame.copy()
        for name, frame in source_datasets.items()
        if name != "scenario_labels" and isinstance(frame, pd.DataFrame)
    }
    scoped_datasets, scope_found = _scope_datasets(
        runtime_datasets,
        scope,
        scope_id,
    )

    invalid_record_ids, identifier_limitations = (
        _inspect_record_identifiers(scoped_datasets)
    )
    schema_gaps = _find_schema_gaps(scoped_datasets)
    missing_datasets = [
        name
        for name in RUNTIME_DATASETS
        if name not in runtime_datasets and name not in OPTIONAL_DATASETS
    ]
    order_records = [
        record
        for record in _load_order_records(scoped_datasets)
        if _is_referenceable("orders", record, invalid_record_ids)
    ]
    orders_by_id = {
        _key(record.get("order_id")): record
        for record in order_records
        if _key(record.get("order_id"))
    }
    stage_rows_by_id = {
        name: _index_records(
            scoped_datasets.get(name),
            "order_id",
            invalid_record_ids.get(name, set()),
        )
        for name in ("picking", "packing", "delivery_rider")
    }
    parsed_timestamps = _index_timestamps(
        scoped_datasets,
        invalid_record_ids,
    )

    stage_durations, duration_gaps = _build_stage_durations(
        order_records,
        stage_rows_by_id,
        parsed_timestamps,
        scoped_datasets,
        invalid_record_ids,
    )
    observed_facts, possible_explanations = _build_findings(
        scoped_datasets,
        order_records,
        orders_by_id,
        stage_durations,
        parsed_timestamps,
        invalid_record_ids,
    )

    insufficient_evidence: list[dict[str, Any]] = []
    if not scope_found:
        entity_dataset = {
            "store": "stores",
            "order": "orders",
            "exception": "exceptions",
        }[scope]
        id_field = {
            "store": "store_id",
            "order": "order_id",
            "exception": "exception_id",
        }[scope]
        insufficient_evidence.append({
            "type": "insufficient_evidence",
            "message": f"No matching {scope} record was found.",
            "evidence": [],
            "missing_records": [{
                "dataset": entity_dataset,
                "record_id": scope_id,
                "record_exists": False,
                "fields": {id_field: scope_id},
            }],
        })

    if missing_datasets:
        insufficient_evidence.append({
            "type": "insufficient_evidence",
            "code": "missing_datasets",
            "message": "Some operational datasets are unavailable.",
            "evidence": [],
            "missing_datasets": missing_datasets,
        })

    for gap in schema_gaps:
        insufficient_evidence.append({
            "type": "insufficient_evidence",
            "code": "missing_required_columns",
            "message": (
                f"The {gap['dataset']} dataset is missing required columns."
            ),
            "evidence": [],
            "schema_gaps": [gap],
        })

    insufficient_evidence.extend(identifier_limitations)

    if scope in {"order", "exception"}:
        for gap in duration_gaps:
            insufficient_evidence.append({
                "type": "insufficient_evidence",
                "code": gap["code"],
                "message": (
                    f"The {gap['stage']} duration is unavailable: "
                    f"{gap['reason']} No duration was inferred."
                ),
                "evidence": gap["evidence"],
                "missing_records": gap["missing_records"],
                "missing_values": gap["missing_values"],
                "missing_datasets": gap.get("missing_datasets", []),
                "missing_columns": gap.get("missing_columns", []),
                "unidentified_datasets": gap.get(
                    "unidentified_datasets",
                    [],
                ),
            })

    if scope in {"order", "exception"}:
        for record in order_records:
            status = _key(record.get("sla_status"))
            if status in {"at risk", "breached"} and not any(
                item.get("order_id") == record.get("order_id")
                for item in possible_explanations
            ):
                order_id = _display(record.get("order_id"))
                order_ref = _evidence_ref(
                    "orders",
                    record,
                    (
                        "order_id",
                        "sla_status",
                        "order_status",
                        "current_stage",
                    ),
                    invalid_record_ids,
                )
                if order_ref is None:
                    continue
                insufficient_evidence.append({
                    "type": "insufficient_evidence",
                    "code": "explanation_not_established",
                    "message": (
                        "The SLA state is observed, but available records "
                        "do not support a specific contributing explanation."
                    ),
                    "evidence": [order_ref],
                    **_order_evidence_gaps(
                        order_id,
                        scoped_datasets,
                        stage_rows_by_id,
                        parsed_timestamps,
                        invalid_record_ids,
                    ),
                })

    return {
        "scope": {"type": scope, "id": scope_id},
        "data_context": {
            "classification": "synthetic_snapshot",
            "live_operations": False,
        },
        "summary": _build_summary(scoped_datasets, invalid_record_ids),
        "stage_durations": stage_durations,
        "observed_facts": observed_facts,
        "possible_explanations": possible_explanations,
        "insufficient_evidence": insufficient_evidence,
        "recommendations": [],
        "state_changes": [],
    }


def _resolve_datasets(
    datasets: Mapping[str, pd.DataFrame] | None,
) -> Mapping[str, pd.DataFrame]:
    if datasets is not None:
        return datasets

    # Import lazily so main.py can later import this module without a cycle.
    from src.backend.app.main import get_datasets

    return get_datasets()


def _scope_datasets(
    datasets: dict[str, pd.DataFrame],
    scope: EvidenceScope,
    scope_id: str | None,
) -> tuple[dict[str, pd.DataFrame], bool]:
    if scope == "network":
        return datasets, True

    if scope == "store":
        store_id = scope_id or ""
        store_records = _select(datasets.get("stores"), {"store_id": store_id})
        order_rows = _select(datasets.get("orders"), {"store_id": store_id})
        found = bool(store_records or order_rows)
        order_ids = {
            _key(row.get("order_id"))
            for row in order_rows
            if _key(row.get("order_id"))
        }
        scoped = _scope_by_store(datasets, store_id, order_ids)
        return scoped, found

    if scope == "order":
        order_id = scope_id or ""
        order_rows = _select(datasets.get("orders"), {"order_id": order_id})
        scoped = _scope_by_order(datasets, order_id, order_rows)
        return scoped, bool(order_rows)

    exception_id = scope_id or ""
    exception_rows = _select(
        datasets.get("exceptions"),
        {"exception_id": exception_id},
    )
    if not exception_rows:
        return {
            name: frame.iloc[0:0].copy() for name, frame in datasets.items()
        }, False

    exception = exception_rows[0]
    order_id = _key(exception.get("order_id"))
    if order_id:
        order_rows = _select(datasets.get("orders"), {"order_id": order_id})
        scoped = _scope_by_order(datasets, order_id, order_rows)
    else:
        store_id = _key(exception.get("store_id"))
        sku_id = _key(exception.get("sku_id"))
        scoped = _scope_by_store_sku(datasets, store_id, sku_id)
    return scoped, True


def _scope_by_store(
    datasets: dict[str, pd.DataFrame],
    store_id: str,
    order_ids: set[str],
) -> dict[str, pd.DataFrame]:
    scoped: dict[str, pd.DataFrame] = {}
    for name, frame in datasets.items():
        if "store_id" in frame.columns:
            scoped[name] = _select(frame, {"store_id": store_id}, empty=True)
        elif "order_id" in frame.columns:
            scoped[name] = _select_values(frame, "order_id", order_ids)
        else:
            scoped[name] = frame.copy()
    return scoped


def _scope_by_order(
    datasets: dict[str, pd.DataFrame],
    order_id: str,
    order_rows: list[dict[str, Any]],
) -> dict[str, pd.DataFrame]:
    store_id = _key(order_rows[0].get("store_id")) if order_rows else ""
    scoped: dict[str, pd.DataFrame] = {}
    for name, frame in datasets.items():
        if name in {
            "orders",
            "order_items",
            "picking",
            "packing",
            "delivery_rider",
            "exceptions",
        }:
            scoped[name] = _select(frame, {"order_id": order_id}, empty=True)
        elif name == "inventory":
            items = _select(
                datasets.get("order_items"),
                {"order_id": order_id},
                empty=True,
            )
            pairs = {
                (_key(row.get("store_id")), _key(row.get("sku_id")))
                for row in _records(items)
                if _key(row.get("store_id")) and _key(row.get("sku_id"))
            }
            scoped[name] = _select_store_sku_pairs(frame, pairs)
        elif name in {"stores", "rider_availability"} and store_id:
            scoped[name] = _select(frame, {"store_id": store_id}, empty=True)
        else:
            scoped[name] = frame.copy()
    return scoped


def _scope_by_store_sku(
    datasets: dict[str, pd.DataFrame],
    store_id: str,
    sku_id: str,
) -> dict[str, pd.DataFrame]:
    items = _select(
        datasets.get("order_items"),
        {"store_id": store_id, "sku_id": sku_id},
        empty=True,
    )
    order_ids = {
        _key(row.get("order_id"))
        for row in _records(items)
        if _key(row.get("order_id"))
    }
    scoped: dict[str, pd.DataFrame] = {}
    for name, frame in datasets.items():
        if name == "inventory":
            scoped[name] = _select(
                frame,
                {"store_id": store_id, "sku_id": sku_id},
                empty=True,
            )
        elif name in {"order_items"}:
            scoped[name] = _select(
                frame,
                {"store_id": store_id, "sku_id": sku_id},
                empty=True,
            )
        elif name in {"orders", "picking", "packing", "delivery_rider"}:
            scoped[name] = _select_values(frame, "order_id", order_ids)
        elif name == "exceptions":
            scoped[name] = _select(
                frame,
                {"store_id": store_id, "sku_id": sku_id},
                empty=True,
            )
        elif name in {"stores", "rider_availability"}:
            scoped[name] = _select(frame, {"store_id": store_id}, empty=True)
        else:
            scoped[name] = frame.copy()
    return scoped


def _select(
    frame: pd.DataFrame | None,
    filters: Mapping[str, str],
    empty: bool = False,
) -> list[dict[str, Any]] | pd.DataFrame:
    if frame is None:
        return [] if not empty else pd.DataFrame()
    if any(column not in frame.columns for column in filters):
        return frame.iloc[0:0].copy() if empty else []
    mask = pd.Series(True, index=frame.index)
    for column, value in filters.items():
        expected = _key(value)
        mask &= frame[column].map(_key) == expected
    selected = frame.loc[mask]
    if empty:
        return selected.copy()
    return selected.to_dict(orient="records")


def _select_values(
    frame: pd.DataFrame,
    column: str,
    values: set[str],
) -> pd.DataFrame:
    if column not in frame.columns or not values:
        return frame.iloc[0:0].copy()
    keys = {_key(value) for value in values}
    return frame.loc[frame[column].map(_key).isin(keys)].copy()


def _select_store_sku_pairs(
    frame: pd.DataFrame,
    pairs: set[tuple[str, str]],
) -> pd.DataFrame:
    if not {"store_id", "sku_id"}.issubset(frame.columns) or not pairs:
        return frame.iloc[0:0].copy()
    keys = zip(frame["store_id"].map(_key), frame["sku_id"].map(_key))
    mask = pd.Series(
        [pair in pairs for pair in keys],
        index=frame.index,
    )
    return frame.loc[mask].copy()


def _index_records(
    frame: pd.DataFrame | None,
    field: str,
    invalid_ids: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    invalid_ids = invalid_ids or set()
    return {
        _key(record.get(field)): record
        for record in _records(frame)
        if _key(record.get(field)) and _key(record.get(field)) not in invalid_ids
    }


def _load_order_records(
    datasets: dict[str, pd.DataFrame],
) -> list[dict[str, Any]]:
    orders = datasets.get("orders")
    if orders is None or "order_id" not in orders.columns:
        return []
    return get_sla_orders(datasets)


def _build_summary(
    datasets: dict[str, pd.DataFrame],
    invalid_record_ids: Mapping[str, set[str]],
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "kpis": None,
        "sla": None,
        "sources": {},
    }

    kpi_columns = {
        "orders": {"order_status", "sla_status", "order_time", "promised_delivery_time"},
        "picking": {"pick_start", "pick_end"},
        "packing": {"pack_start", "pack_end"},
        "inventory": {"system_stock", "counted_shelf_stock"},
        "exceptions": {"status"},
    }
    if _has_columns(datasets, kpi_columns):
        kpi_datasets = dict(datasets)
        for name, fields in (
            ("orders", ("order_time", "promised_delivery_time")),
            ("picking", ("pick_start", "pick_end")),
            ("packing", ("pack_start", "pack_end")),
        ):
            frame = datasets[name].copy()
            for field in fields:
                frame[field] = pd.to_datetime(
                    frame[field],
                    errors="coerce",
                    utc=True,
                )
            kpi_datasets[name] = frame
        summary["kpis"] = _json_safe(calculate_kpis(kpi_datasets))
        summary["sources"]["kpis"] = _summary_sources(
            datasets,
            kpi_columns,
            invalid_record_ids,
        )

    sla_columns = {"orders": {"order_status", "sla_status"}}
    if _has_columns(datasets, sla_columns):
        summary["sla"] = _json_safe(get_sla_summary(datasets))
        summary["sources"]["sla"] = _summary_sources(
            datasets,
            sla_columns,
            invalid_record_ids,
        )

    return summary


def _has_columns(
    datasets: dict[str, pd.DataFrame],
    required: Mapping[str, set[str]],
) -> bool:
    return all(
        name in datasets and columns.issubset(datasets[name].columns)
        for name, columns in required.items()
    )


def _find_schema_gaps(
    datasets: Mapping[str, pd.DataFrame],
) -> list[dict[str, Any]]:
    gaps = []
    for name, required_columns in REQUIRED_COLUMNS.items():
        frame = datasets.get(name)
        if frame is None:
            continue
        missing_columns = sorted(required_columns - set(frame.columns))
        if missing_columns:
            gaps.append({
                "dataset": name,
                "missing_columns": missing_columns,
            })
    return gaps


def _inspect_record_identifiers(
    datasets: Mapping[str, pd.DataFrame],
) -> tuple[dict[str, set[str]], list[dict[str, Any]]]:
    invalid_ids: dict[str, set[str]] = {}
    limitations = []
    for name in EVIDENCE_DATASETS:
        frame = datasets.get(name)
        key_fields = RECORD_ID_FIELDS[name]
        if frame is None or not set(key_fields).issubset(frame.columns):
            continue

        rows = _records(frame)
        identifiers = [_record_id(name, row) for row in rows]
        normalized_ids = [
            _key(identifier) if identifier is not None else ""
            for identifier in identifiers
        ]
        counts = Counter(identifier for identifier in normalized_ids if identifier)
        duplicate_ids = {
            identifier for identifier, count in counts.items() if count > 1
        }
        if duplicate_ids:
            invalid_ids[name] = duplicate_ids

        unidentified = []
        for row, identifier, normalized_id in zip(
            rows,
            identifiers,
            normalized_ids,
        ):
            if identifier is None or not normalized_id:
                unidentified.append({
                    "dataset": name,
                    "record_id": None,
                    "reason": "required_identifier_value_missing",
                    "fields": {
                        field: _json_safe(row.get(field))
                        for field in key_fields
                    },
                })
        for duplicate_key in sorted(duplicate_ids):
            row_position = normalized_ids.index(duplicate_key)
            duplicate_row = rows[row_position]
            candidate_id = identifiers[row_position]
            unidentified.append({
                "dataset": name,
                "record_id": None,
                "candidate_record_id": candidate_id,
                "reason": "identifier_is_not_unique",
                "record_count": counts[duplicate_key],
                "fields": {
                    field: _json_safe(duplicate_row.get(field))
                    for field in key_fields
                },
            })
        if unidentified:
            limitations.append({
                "type": "insufficient_evidence",
                "code": "record_identifier_unavailable",
                "message": (
                    f"Some {name} rows cannot be uniquely identified and "
                    "were excluded from traceable findings."
                ),
                "evidence": [],
                "unidentified_records": unidentified,
            })
    return invalid_ids, limitations


def _is_referenceable(
    dataset: str,
    row: Mapping[str, Any],
    invalid_record_ids: Mapping[str, set[str]],
) -> bool:
    record_id = _record_id(dataset, row)
    return (
        record_id is not None
        and _key(record_id) not in invalid_record_ids.get(dataset, set())
    )


def _identified_records(
    frame: pd.DataFrame | None,
    dataset: str,
    invalid_record_ids: Mapping[str, set[str]],
) -> list[dict[str, Any]]:
    return [
        row
        for row in _records(frame)
        if _is_referenceable(dataset, row, invalid_record_ids)
    ]


def _summary_sources(
    datasets: dict[str, pd.DataFrame],
    required: Mapping[str, set[str]],
    invalid_record_ids: Mapping[str, set[str]],
) -> list[dict[str, Any]]:
    sources = []
    for name, columns in required.items():
        frame = datasets[name]
        record_ids = []
        for row in frame.to_dict(orient="records"):
            record_id = _record_id(name, row)
            if (
                record_id is not None
                and _key(record_id) not in invalid_record_ids.get(name, set())
            ):
                record_ids.append(record_id)
        sources.append({
            "dataset": name,
            "record_ids": record_ids,
            "fields": sorted(columns),
        })
    return sources


def _index_timestamps(
    datasets: Mapping[str, pd.DataFrame],
    invalid_record_ids: Mapping[str, set[str]],
) -> dict[str, dict[str, dict[str, pd.Timestamp | None]]]:
    indexes: dict[str, dict[str, dict[str, pd.Timestamp | None]]] = {}
    for name, fields in TIMESTAMP_FIELDS.items():
        frame = datasets.get(name)
        if frame is None or "order_id" not in frame.columns:
            continue

        parsed_fields = {
            field: (
                pd.to_datetime(frame[field], errors="coerce", utc=True).tolist()
                if field in frame.columns
                else [None] * len(frame)
            )
            for field in fields
        }
        invalid_ids = invalid_record_ids.get(name, set())
        by_order: dict[str, dict[str, pd.Timestamp | None]] = {}
        for position, raw_order_id in enumerate(frame["order_id"].tolist()):
            order_id = _key(raw_order_id)
            if not order_id or order_id in invalid_ids:
                continue
            by_order[order_id] = {
                field: (
                    value
                    if value is not None and not pd.isna(value)
                    else None
                )
                for field, values in parsed_fields.items()
                for value in (values[position],)
            }
        indexes[name] = by_order
    return indexes


def _timestamp_for(
    timestamps: Mapping[str, Mapping[str, Mapping[str, pd.Timestamp | None]]],
    dataset: str,
    order_id: str,
    field: str,
) -> pd.Timestamp | None:
    return (
        timestamps.get(dataset, {})
        .get(_key(order_id), {})
        .get(field)
    )


def _order_evidence_gaps(
    order_id: str,
    datasets: Mapping[str, pd.DataFrame],
    stage_rows_by_id: Mapping[str, Mapping[str, dict[str, Any]]],
    parsed_timestamps: Mapping[
        str, Mapping[str, Mapping[str, pd.Timestamp | None]]
    ],
    invalid_record_ids: Mapping[str, set[str]],
) -> dict[str, list[dict[str, Any]]]:
    missing_records = []
    missing_values = []
    order_id_key = _key(order_id)
    required_fields = {
        "picking": ("pick_start", "pick_end"),
        "packing": ("pack_start", "pack_end"),
        "delivery_rider": ("assignment_time", "pickup_time", "delivery_time"),
    }

    for dataset, fields in required_fields.items():
        if (
            dataset not in datasets
            or "order_id" not in datasets[dataset].columns
            or order_id_key in invalid_record_ids.get(dataset, set())
        ):
            continue
        row = stage_rows_by_id.get(dataset, {}).get(order_id_key)
        if row is None:
            missing_records.append({
                "dataset": dataset,
                "record_id": order_id,
                "record_exists": False,
                "fields": {field: None for field in fields},
            })
            continue
        for field in fields:
            if _timestamp_for(parsed_timestamps, dataset, order_id, field) is None:
                missing_values.append({
                    "dataset": dataset,
                    "record_id": order_id,
                    "record_exists": True,
                    "fields": {field: _json_safe(row.get(field))},
                })

    gaps: dict[str, list[dict[str, Any]]] = {}
    if missing_records:
        gaps["missing_records"] = missing_records
    if missing_values:
        gaps["missing_values"] = missing_values
    return gaps


def _build_stage_durations(
    order_records: Sequence[dict[str, Any]],
    stage_rows_by_id: Mapping[str, Mapping[str, dict[str, Any]]],
    parsed_timestamps: Mapping[
        str, Mapping[str, Mapping[str, pd.Timestamp | None]]
    ],
    datasets: Mapping[str, pd.DataFrame],
    invalid_record_ids: Mapping[str, set[str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    durations: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []

    for order in order_records:
        order_id_key = _key(order.get("order_id"))
        order_id = _display(order.get("order_id"))
        if not order_id_key:
            continue

        stage_rows = {
            name: records.get(order_id_key)
            for name, records in stage_rows_by_id.items()
        }
        stage_specs = [
            ("picking", [("picking", "pick_start"), ("picking", "pick_end")]),
            ("packing", [("packing", "pack_start"), ("packing", "pack_end")]),
            (
                "rider_assignment_wait",
                [
                    ("packing", "pack_end"),
                    ("delivery_rider", "assignment_time"),
                ],
            ),
            (
                "delivery",
                [
                    ("delivery_rider", "pickup_time"),
                    ("delivery_rider", "delivery_time"),
                ],
            ),
        ]
        for stage, endpoints in stage_specs:
            duration, gap = _measure_duration(
                order_id,
                stage,
                endpoints,
                stage_rows,
                parsed_timestamps,
                datasets,
                invalid_record_ids,
            )
            durations.append(duration)
            if gap is not None:
                gaps.append(gap)
    return durations, gaps


def _measure_duration(
    order_id: str,
    stage: str,
    endpoints: Sequence[tuple[str, str]],
    stage_rows: Mapping[str, dict[str, Any] | None],
    parsed_timestamps: Mapping[
        str, Mapping[str, Mapping[str, pd.Timestamp | None]]
    ],
    datasets: Mapping[str, pd.DataFrame],
    invalid_record_ids: Mapping[str, set[str]],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    endpoint_values: list[Any] = []
    evidence: list[dict[str, Any]] = []
    missing_record_fields: dict[tuple[str, str], dict[str, Any]] = {}
    missing_values: list[dict[str, Any]] = []
    missing_datasets: set[str] = set()
    missing_join_columns: set[str] = set()
    ambiguous_datasets: set[str] = set()
    seen_evidence: set[tuple[str, str]] = set()
    parsed_values: list[pd.Timestamp | None] = []

    for dataset_name, field in endpoints:
        row = stage_rows.get(dataset_name)
        if row is None:
            if dataset_name not in datasets:
                missing_datasets.add(dataset_name)
            elif "order_id" not in datasets[dataset_name].columns:
                missing_join_columns.add(dataset_name)
            elif _key(order_id) in invalid_record_ids.get(dataset_name, set()):
                ambiguous_datasets.add(dataset_name)
            else:
                missing_record = missing_record_fields.setdefault(
                    (dataset_name, order_id),
                    {
                        "dataset": dataset_name,
                        "record_id": order_id,
                        "record_exists": False,
                        "fields": {},
                    },
                )
                missing_record["fields"][field] = None
            endpoint_values.append(None)
            parsed_values.append(None)
            continue

        raw_value = row.get(field)
        endpoint_values.append(raw_value)
        parsed_value = _timestamp_for(
            parsed_timestamps,
            dataset_name,
            order_id,
            field,
        )
        parsed_values.append(parsed_value)
        column_exists = (
            dataset_name in datasets
            and field in datasets[dataset_name].columns
        )
        if parsed_value is None and column_exists:
            missing_values.append({
                "dataset": dataset_name,
                "record_id": order_id,
                "record_exists": True,
                "fields": {field: _json_safe(raw_value)},
            })
        ref_fields = [
            name for name in (item[1] for item in endpoints)
            if name in row
        ]
        reference = _evidence_ref(dataset_name, row, ref_fields or [field])
        if reference is not None:
            reference_key = (dataset_name, reference["record_id"])
            if reference_key not in seen_evidence:
                evidence.append(reference)
                seen_evidence.add(reference_key)

    if (
        missing_record_fields
        or missing_datasets
        or missing_join_columns
        or ambiguous_datasets
    ):
        missing_records = list(missing_record_fields.values())
        gap_code = (
            "missing_dataset" if missing_datasets
            else "missing_required_columns" if missing_join_columns
            else "record_identifier_unavailable" if ambiguous_datasets
            else "missing_stage_record"
        )
        reason = (
            "A required stage dataset is unavailable."
            if missing_datasets
            else "A required stage join column is unavailable."
            if missing_join_columns
            else "A stage record identifier is ambiguous."
            if ambiguous_datasets
            else "A required stage record is missing."
        )
        return ({
            "order_id": order_id,
            "stage": stage,
            "status": "unavailable",
            "duration_minutes": None,
            "reason": reason,
            "evidence": evidence,
        }, {
            "stage": stage,
            "code": gap_code,
            "reason": reason,
            "evidence": evidence,
            "missing_records": missing_records,
            "missing_values": [],
            "missing_datasets": sorted(missing_datasets),
            "missing_columns": (
                [{"dataset": name, "column": "order_id"}
                 for name in sorted(missing_join_columns)]
            ),
            "unidentified_datasets": sorted(ambiguous_datasets),
        })

    duration_minutes, reason = _duration_minutes(
        parsed_values[0],
        parsed_values[1],
    )
    entry = {
        "order_id": order_id,
        "stage": stage,
        "status": "available" if duration_minutes is not None else "unavailable",
        "duration_minutes": duration_minutes,
        "reason": reason,
        "evidence": evidence,
    }
    if reason is None:
        return entry, None

    if parsed_values[0] is None or parsed_values[1] is None:
        if not missing_values:
            return entry, None
        gap_code = "missing_or_invalid_timestamp"
    else:
        gap_code = "invalid_duration_order"
    gap = {
        "stage": stage,
        "code": gap_code,
        "reason": reason,
        "evidence": evidence,
        "missing_records": [],
        "missing_values": missing_values,
    }
    return entry, gap


def _duration_minutes(
    start_time: pd.Timestamp | None,
    end_time: pd.Timestamp | None,
) -> tuple[float | None, str | None]:
    if start_time is None or end_time is None:
        return None, "A start or end timestamp is missing or invalid."

    seconds = (end_time - start_time).total_seconds()
    if seconds < 0:
        return None, "The end timestamp precedes the start timestamp."
    return round(seconds / 60, 2), None


def _build_findings(
    datasets: dict[str, pd.DataFrame],
    order_records: Sequence[dict[str, Any]],
    orders_by_id: Mapping[str, dict[str, Any]],
    stage_durations: Sequence[dict[str, Any]],
    parsed_timestamps: Mapping[
        str, Mapping[str, Mapping[str, pd.Timestamp | None]]
    ],
    invalid_record_ids: Mapping[str, set[str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    facts: list[dict[str, Any]] = []
    explanations: list[dict[str, Any]] = []
    duration_by_order_stage = {
        (item["order_id"], item["stage"]): item
        for item in stage_durations
    }

    for order in order_records:
        order_id_key = _key(order.get("order_id"))
        order_id = _display(order.get("order_id"))
        if not order_id_key:
            continue
        order_ref = _evidence_ref(
            "orders",
            order,
            (
                "order_id",
                "store_id",
                "sla_status",
                "order_status",
                "current_stage",
                "promised_delivery_time",
                "delivery_time",
            ),
            invalid_record_ids,
        )
        if order_ref is None:
            continue
        status = _key(order.get("sla_status"))
        if status in {"at risk", "breached"}:
            facts.append({
                "type": "observed_fact",
                "code": "sla_" + status.replace(" ", "_"),
                "description": (
                    f"Order {order_id} has the recorded SLA status "
                    f"{order.get('sla_status')}."
                ),
                "evidence": [order_ref],
            })

        promised = _timestamp_for(
            parsed_timestamps,
            "orders",
            order_id,
            "promised_delivery_time",
        )
        delivered = _timestamp_for(
            parsed_timestamps,
            "orders",
            order_id,
            "delivery_time",
        )
        if promised is not None and delivered is not None and delivered > promised:
            late_delivery_ref = _evidence_ref(
                "orders",
                order,
                (
                    "order_id",
                    "promised_delivery_time",
                    "delivery_time",
                    "sla_status",
                ),
                invalid_record_ids,
            )
            if late_delivery_ref is None:
                continue
            facts.append({
                "type": "observed_fact",
                "code": "delivery_after_promise",
                "description": f"Order {order_id} was delivered after its recorded promise.",
                "evidence": [late_delivery_ref],
            })

    exception_records = _identified_records(
        datasets.get("exceptions"),
        "exceptions",
        invalid_record_ids,
    )
    for exception in exception_records:
        exception_id = _display(exception.get("exception_id"))
        category = _key(exception.get("category"))
        order_id = _display(exception.get("order_id"))
        exception_ref = _evidence_ref(
            "exceptions",
            exception,
            (
                "exception_id",
                "category",
                "order_id",
                "store_id",
                "sku_id",
                "detected_at",
                "status",
            ),
            invalid_record_ids,
        )
        if exception_ref is None:
            continue
        facts.append({
            "type": "observed_fact",
            "code": "recorded_exception",
            "description": (
                f"Exception {exception_id} is recorded as "
                f"{exception.get('category')}."
            ),
            "evidence": [exception_ref],
        })

        stage = DELAY_EXCEPTION_STAGES.get(category)
        order = orders_by_id.get(_key(order_id))
        if stage is None or order is None:
            continue
        if _key(order.get("sla_status")) not in {"at risk", "breached"}:
            continue

        order_ref = _evidence_ref(
            "orders",
            order,
            ("order_id", "sla_status", "order_status", "current_stage"),
            invalid_record_ids,
        )
        if order_ref is None:
            continue
        evidence = [exception_ref, order_ref]
        duration = duration_by_order_stage.get((order_id, stage))
        if duration and duration["evidence"]:
            evidence.extend(duration["evidence"])
        explanations.append({
            "type": "possible_explanation",
            "code": "recorded_delay_exception",
            "order_id": order_id,
            "description": (
                f"The recorded {exception.get('category')} exception may be "
                f"relevant to the order's {order.get('sla_status')} status; "
                "the records do not establish causation."
            ),
            "evidence": evidence,
            "certainty": "possible",
        })

    inventory_records = _identified_records(
        datasets.get("inventory"),
        "inventory",
        invalid_record_ids,
    )
    inventory_by_key = {
        (_key(row.get("store_id")), _key(row.get("sku_id"))): row
        for row in inventory_records
    }
    for inventory in inventory_records:
        system_stock = _number(inventory.get("system_stock"))
        shelf_stock = _number(inventory.get("counted_shelf_stock"))
        if system_stock is None or shelf_stock is None or system_stock == shelf_stock:
            continue
        inventory_ref = _evidence_ref(
            "inventory",
            inventory,
            (
                "store_id",
                "sku_id",
                "system_stock",
                "counted_shelf_stock",
                "last_updated",
            ),
            invalid_record_ids,
        )
        if inventory_ref is None:
            continue
        facts.append({
            "type": "observed_fact",
            "code": "inventory_mismatch",
            "description": (
                f"System and counted shelf stock differ for "
                f"{inventory.get('store_id')}/{inventory.get('sku_id')}."
            ),
            "evidence": [inventory_ref],
        })

    for item in _identified_records(
        datasets.get("order_items"),
        "order_items",
        invalid_record_ids,
    ):
        ordered = _number(item.get("quantity_ordered"))
        picked = _number(item.get("quantity_picked"))
        if ordered is None or picked is None or picked >= ordered:
            continue

        item_ref = _evidence_ref(
            "order_items",
            item,
            (
                "order_id",
                "store_id",
                "sku_id",
                "quantity_ordered",
                "quantity_picked",
            ),
            invalid_record_ids,
        )
        if item_ref is None:
            continue
        facts.append({
            "type": "observed_fact",
            "code": "short_pick",
            "description": (
                f"Order line {item.get('order_id')}/{item.get('sku_id')} "
                "was picked short."
            ),
            "evidence": [item_ref],
        })

        inventory = inventory_by_key.get(
            (_key(item.get("store_id")), _key(item.get("sku_id")))
        )
        shelf_stock = _number(
            inventory.get("counted_shelf_stock") if inventory else None
        )
        if inventory is not None and shelf_stock is not None and shelf_stock < ordered:
            inventory_ref = _evidence_ref(
                "inventory",
                inventory,
                (
                    "store_id",
                    "sku_id",
                    "counted_shelf_stock",
                    "system_stock",
                ),
                invalid_record_ids,
            )
            if inventory_ref is None:
                continue
            explanations.append({
                "type": "possible_explanation",
                "code": "shelf_stock_below_order_quantity",
                "order_id": _display(item.get("order_id")),
                "description": (
                    "The counted shelf stock is below the ordered quantity "
                    "and may explain the recorded short-pick."
                ),
                "evidence": [item_ref, inventory_ref],
                "certainty": "possible",
            })

    delivery_records = _identified_records(
        datasets.get("delivery_rider"),
        "delivery_rider",
        invalid_record_ids,
    )
    for delivery in delivery_records:
        if not _is_true(delivery.get("failed_attempt_flag")):
            continue
        order_id = _display(delivery.get("order_id"))
        order = orders_by_id.get(_key(order_id))
        if order is None:
            continue
        promised = _timestamp_for(
            parsed_timestamps,
            "orders",
            order_id,
            "promised_delivery_time",
        )
        delivered = _timestamp_for(
            parsed_timestamps,
            "orders",
            order_id,
            "delivery_time",
        )
        if (
            _key(order.get("sla_status")) != "breached"
            and not (
                promised is not None
                and delivered is not None
                and delivered > promised
            )
        ):
            continue
        delivery_ref = _evidence_ref(
            "delivery_rider",
            delivery,
            (
                "order_id",
                "failed_attempt_flag",
                "pickup_time",
                "delivery_time",
                "delivery_status",
            ),
            invalid_record_ids,
        )
        order_ref = _evidence_ref(
            "orders",
            order,
            (
                "order_id",
                "sla_status",
                "promised_delivery_time",
                "delivery_time",
            ),
            invalid_record_ids,
        )
        if delivery_ref is None or order_ref is None:
            continue
        explanations.append({
            "type": "possible_explanation",
            "code": "failed_delivery_attempt",
            "order_id": order_id,
            "description": (
                "A failed delivery attempt is recorded for the same order "
                "as a breached or late delivery; it may have contributed, "
                "but causation is not established."
            ),
            "evidence": [delivery_ref, order_ref],
            "certainty": "possible",
        })

    return facts, explanations


def _records(frame: pd.DataFrame | None) -> list[dict[str, Any]]:
    if frame is None:
        return []
    return frame.to_dict(orient="records")


def _evidence_ref(
    dataset: str,
    row: Mapping[str, Any],
    fields: Sequence[str],
    invalid_record_ids: Mapping[str, set[str]] | None = None,
) -> dict[str, Any] | None:
    record_id = _record_id(dataset, row)
    if (
        record_id is None
        or _key(record_id) in (invalid_record_ids or {}).get(dataset, set())
    ):
        return None
    return {
        "dataset": dataset,
        "record_id": record_id,
        "fields": {field: _json_safe(row.get(field)) for field in fields},
    }


def _record_id(dataset: str, row: Mapping[str, Any]) -> str | None:
    fields = RECORD_ID_FIELDS.get(dataset)
    if fields is None:
        return None
    values = [_display(row.get(field)) for field in fields]
    if any(not value for value in values):
        return None
    return "/".join(values)


def _key(value: Any) -> str:
    return _display(value).casefold()


def _display(value: Any) -> str:
    normalized = _json_safe(value)
    if normalized is None:
        return ""
    return str(normalized).strip()


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        value = value.item()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _number(value: Any) -> float | None:
    normalized = _json_safe(value)
    if normalized is None:
        return None
    try:
        number = float(normalized)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _is_true(value: Any) -> bool:
    normalized = _json_safe(value)
    if isinstance(normalized, bool):
        return normalized
    return isinstance(normalized, str) and normalized.strip().casefold() == "true"
