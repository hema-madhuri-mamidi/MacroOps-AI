from __future__ import annotations

import sqlite3
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from src.backend.app.copilot import build_operational_evidence
from src.backend.app.exceptions import get_exception, list_exceptions


SUPPORTED_ROLES = {
    "picker",
    "packer",
    "delivery_rider",
    "store_manager",
    "fulfillment_manager",
}
SUPPORTED_SCOPES = {"order", "exception", "store"}
MIN_QUESTION_LENGTH = 3
MAX_QUESTION_LENGTH = 1000


class FrontlineAssistantValidationError(ValueError):
    pass


class FrontlineAssistantNotFoundError(ValueError):
    pass


class FrontlineAssistantContextUnavailableError(RuntimeError):
    pass


def _normalized_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _normalized_key(value: Any) -> str:
    return _normalized_text(value).casefold()


def _is_exception_not_found_error(error: ValueError) -> bool:
    return str(error).strip().casefold() == "exception not found"


def _validate_role(role: Any) -> str:
    normalized = _normalized_text(role).casefold()
    if normalized not in SUPPORTED_ROLES:
        raise FrontlineAssistantValidationError(
            "Unsupported frontline role."
        )
    return normalized


def _validate_scope(scope: Any) -> str:
    normalized = _normalized_text(scope).casefold()
    if normalized not in SUPPORTED_SCOPES:
        raise FrontlineAssistantValidationError(
            "Unsupported frontline context scope."
        )
    return normalized


def _validate_scope_id(scope: str, scope_id: Any) -> str:
    normalized = _normalized_text(scope_id)
    if not normalized:
        raise FrontlineAssistantValidationError(
            f"scope_id is required for {scope} scope."
        )
    return normalized


def _validate_question(question: Any) -> str:
    normalized = _normalized_text(question)
    if len(normalized) < MIN_QUESTION_LENGTH:
        raise FrontlineAssistantValidationError(
            "Question must contain at least 3 characters."
        )
    if len(normalized) > MAX_QUESTION_LENGTH:
        raise FrontlineAssistantValidationError(
            "Question must not exceed 1000 characters."
        )
    return normalized


def _resolve_datasets(
    datasets: Mapping[str, pd.DataFrame] | None,
) -> dict[str, pd.DataFrame]:
    if datasets is not None:
        return {
            name: frame.copy()
            for name, frame in datasets.items()
            if isinstance(frame, pd.DataFrame)
        }

    from src.backend.app.main import get_datasets

    return {
        name: frame.copy()
        for name, frame in get_datasets().items()
        if isinstance(frame, pd.DataFrame)
    }


def _exception_frame(
    source_datasets: Mapping[str, pd.DataFrame],
    records: Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    source = source_datasets.get("exceptions")
    columns = list(source.columns) if isinstance(source, pd.DataFrame) else []
    if not columns:
        columns = [
            "exception_id",
            "category",
            "order_id",
            "store_id",
            "sku_id",
            "detected_at",
            "status",
            "assigned_to",
            "approval_applicable",
            "approver",
            "approval_decision",
            "approved_at",
            "resolution",
            "resolved_at",
        ]
    return pd.DataFrame(
        [dict(record) for record in records],
        columns=columns,
    )


def _dataset_has_id(
    datasets: Mapping[str, pd.DataFrame],
    dataset_name: str,
    id_column: str,
    scope_id: str,
) -> bool:
    frame = datasets.get(dataset_name)
    if not isinstance(frame, pd.DataFrame) or id_column not in frame.columns:
        return False
    return any(
        _normalized_key(value) == scope_id.casefold()
        for value in frame[id_column].tolist()
    )


def _validate_scope_exists(
    scope: str,
    scope_id: str,
    datasets: Mapping[str, pd.DataFrame],
) -> None:
    dataset_name, id_column = {
        "order": ("orders", "order_id"),
        "store": ("stores", "store_id"),
    }[scope]
    if not _dataset_has_id(
        datasets,
        dataset_name,
        id_column,
        scope_id,
    ):
        raise FrontlineAssistantNotFoundError(
            f"No matching {scope} record was found."
        )


def _current_exception_context(
    scope: str,
    scope_id: str,
) -> tuple[
    list[dict[str, Any]],
    dict[str, Any] | None,
    list[dict[str, Any]],
]:
    try:
        if scope == "exception":
            record = get_exception(scope_id)
            return [record], record, []

        filter_name = "store_id" if scope == "store" else "order_id"
        records = list_exceptions(**{filter_name: scope_id})
        return records, None, []
    except ValueError as error:
        if _is_exception_not_found_error(error):
            raise FrontlineAssistantNotFoundError(
                "No matching exception record was found."
            ) from error
        raise FrontlineAssistantContextUnavailableError(
            "Current exception state could not be resolved."
        ) from error
    except (sqlite3.Error, OSError) as error:
        raise FrontlineAssistantContextUnavailableError(
            "Current exception state could not be resolved."
        ) from error


def _insufficient_context(
    code: str,
    message: str,
    *,
    exception_id: str | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "type": "insufficient_context",
        "code": code,
        "message": message,
    }
    if exception_id:
        item["exception_id"] = exception_id
    return item


def build_frontline_context(
    role: Any,
    scope: Any,
    scope_id: Any,
    question: Any,
    *,
    datasets: Mapping[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Prepare validated, traceable context without generating guidance."""
    validated_role = _validate_role(role)
    validated_scope = _validate_scope(scope)
    validated_scope_id = _validate_scope_id(
        validated_scope,
        scope_id,
    )
    validated_question = _validate_question(question)
    source_datasets = _resolve_datasets(datasets)

    if validated_scope != "exception":
        _validate_scope_exists(
            validated_scope,
            validated_scope_id,
            source_datasets,
        )

    insufficient_context: list[dict[str, Any]] = []
    current_exception_records: list[dict[str, Any]] = []
    current_exception_state: dict[str, Any] | None = None

    try:
        (
            current_exception_records,
            current_exception_state,
            _,
        ) = _current_exception_context(
            validated_scope,
            validated_scope_id,
        )
    except FrontlineAssistantContextUnavailableError as error:
        context_message = str(error)
        if validated_scope != "exception":
            context_message = (
                f"{context_message} "
                "Exception-dependent evidence is incomplete."
            )
        insufficient_context.append(
            _insufficient_context(
                "current_exception_state_unavailable",
                context_message,
                exception_id=(
                    validated_scope_id
                    if validated_scope == "exception"
                    else None
                ),
            )
        )

    source_datasets["exceptions"] = _exception_frame(
        source_datasets,
        current_exception_records,
    )

    operational_evidence = build_operational_evidence(
        scope=validated_scope,
        scope_id=validated_scope_id,
        datasets=source_datasets,
    )

    if validated_scope == "exception" and current_exception_state is None:
        if not any(
            item["code"] == "current_exception_state_unavailable"
            for item in insufficient_context
        ):
            insufficient_context.append(
                _insufficient_context(
                    "exception_state_unavailable",
                    "Current exception state is unavailable.",
                    exception_id=validated_scope_id,
                )
            )

    return {
        "request_context": {
            "role": validated_role,
            "question": validated_question,
            "scope": {
                "type": validated_scope,
                "id": validated_scope_id,
            },
        },
        "operational_evidence": operational_evidence,
        "current_exception_state": current_exception_state,
        "current_exception_records": current_exception_records,
        "data_context": {
            "classification": "synthetic_snapshot",
            "live_operations": False,
        },
        "insufficient_context": insufficient_context,
    }
