from copy import deepcopy
import sqlite3

import pandas as pd
import pytest

from src.backend.app import exceptions, frontline_assistant
from src.backend.app.data_loader import load_all_datasets


@pytest.fixture
def datasets():
    return load_all_datasets()


@pytest.fixture
def exception_database(tmp_path, monkeypatch):
    monkeypatch.setattr(
        exceptions,
        "DB_PATH",
        tmp_path / "exceptions.db",
    )
    data = load_all_datasets()
    exceptions.initialize_exception_store(data)
    return data


@pytest.mark.parametrize(
    "role",
    [
        "picker",
        "packer",
        "delivery_rider",
        "store_manager",
        "fulfillment_manager",
    ],
)
def test_supported_roles_are_preserved_as_context_only(
    datasets,
    exception_database,
    role,
):
    result = frontline_assistant.build_frontline_context(
        role,
        "order",
        "ORD_000001",
        "What should I do next?",
        datasets=datasets,
    )

    assert result["request_context"]["role"] == role
    assert result["request_context"]["question"] == (
        "What should I do next?"
    )
    assert "role" not in result["operational_evidence"]
    assert "question" not in result["operational_evidence"]
    assert result["data_context"] == {
        "classification": "synthetic_snapshot",
        "live_operations": False,
    }


@pytest.mark.parametrize(
    ("role", "scope", "scope_id", "question"),
    [
        ("manager", "order", "ORD_000001", "What next?"),
        ("picker", "network", None, "What next?"),
        ("picker", "order", "", "What next?"),
        ("picker", "order", "ORD_000001", ""),
        ("picker", "order", "ORD_000001", "x" * 1001),
    ],
)
def test_invalid_role_scope_or_question_is_rejected(
    datasets,
    role,
    scope,
    scope_id,
    question,
):
    with pytest.raises(
        frontline_assistant.FrontlineAssistantValidationError
    ):
        frontline_assistant.build_frontline_context(
            role,
            scope,
            scope_id,
            question,
            datasets=datasets,
        )


@pytest.mark.parametrize(
    ("scope", "scope_id"),
    [
        ("order", "ORD_UNKNOWN"),
        ("store", "ST999"),
    ],
)
def test_unknown_order_and_store_ids_raise_not_found(
    datasets,
    exception_database,
    scope,
    scope_id,
):
    with pytest.raises(
        frontline_assistant.FrontlineAssistantNotFoundError
    ):
        frontline_assistant.build_frontline_context(
            "picker",
            scope,
            scope_id,
            "What next?",
            datasets=datasets,
        )


def test_order_context_reuses_operational_evidence(
    datasets,
    exception_database,
):
    result = frontline_assistant.build_frontline_context(
        "picker",
        "order",
        "ORD_000001",
        "What should I do next?",
        datasets=datasets,
    )

    assert result["request_context"]["scope"] == {
        "type": "order",
        "id": "ORD_000001",
    }
    assert result["operational_evidence"]["scope"] == {
        "type": "order",
        "id": "ORD_000001",
    }
    assert result["operational_evidence"]["data_context"] == {
        "classification": "synthetic_snapshot",
        "live_operations": False,
    }


def test_store_context_is_scoped_to_store(
    datasets,
    exception_database,
):
    result = frontline_assistant.build_frontline_context(
        "store_manager",
        "store",
        "ST001",
        "What should we address first?",
        datasets=datasets,
    )

    assert result["operational_evidence"]["scope"] == {
        "type": "store",
        "id": "ST001",
    }


def test_exception_context_uses_current_sqlite_state(
    datasets,
    exception_database,
):
    exceptions.assign_exception(
        "EXC_000001",
        "MG-ST003-02",
    )
    stale = datasets["exceptions"].copy()
    stale.loc[
        stale["exception_id"] == "EXC_000001",
        "assigned_to",
    ] = "STALE-ASSIGNEE"

    result = frontline_assistant.build_frontline_context(
        "store_manager",
        "exception",
        "EXC_000001",
        "What should happen next?",
        datasets={**datasets, "exceptions": stale},
    )

    assert result["current_exception_state"]["assigned_to"] == (
        "MG-ST003-02"
    )
    assert result["current_exception_state"]["assigned_to"] != (
        "STALE-ASSIGNEE"
    )
    assert result["operational_evidence"]["scope"] == {
        "type": "exception",
        "id": "EXC_000001",
    }


def test_unknown_exception_id_raises_not_found(
    datasets,
    exception_database,
):
    with pytest.raises(
        frontline_assistant.FrontlineAssistantNotFoundError
    ):
        frontline_assistant.build_frontline_context(
            "store_manager",
            "exception",
            "EXC_UNKNOWN",
            "What should happen next?",
            datasets=datasets,
        )


def test_unavailable_exception_store_returns_insufficient_context(
    datasets,
    monkeypatch,
):
    def unavailable(*args, **kwargs):
        raise sqlite3.OperationalError("exception database unavailable")

    monkeypatch.setattr(
        frontline_assistant,
        "get_exception",
        unavailable,
    )

    result = frontline_assistant.build_frontline_context(
        "store_manager",
        "exception",
        "EXC_000001",
        "What should happen next?",
        datasets=datasets,
    )

    assert result["current_exception_state"] is None
    assert result["current_exception_records"] == []
    assert result["insufficient_context"][0]["code"] == (
        "current_exception_state_unavailable"
    )
    assert result["operational_evidence"]["scope"] == {
        "type": "exception",
        "id": "EXC_000001",
    }


def test_unexpected_value_error_is_not_treated_as_not_found(
    datasets,
    monkeypatch,
):
    def unexpected_value_error(*args, **kwargs):
        raise ValueError("Unexpected validation failure")

    monkeypatch.setattr(
        frontline_assistant,
        "get_exception",
        unexpected_value_error,
    )

    result = frontline_assistant.build_frontline_context(
        "store_manager",
        "exception",
        "EXC_000001",
        "What should happen next?",
        datasets=datasets,
    )

    assert result["current_exception_state"] is None
    assert result["insufficient_context"][0]["code"] == (
        "current_exception_state_unavailable"
    )


@pytest.mark.parametrize(
    ("scope", "scope_id"),
    [
        ("order", "ORD_000002"),
        ("store", "ST003"),
    ],
)
def test_unavailable_exception_state_excludes_stale_csv_evidence(
    datasets,
    monkeypatch,
    scope,
    scope_id,
):
    def unavailable(*args, **kwargs):
        raise sqlite3.OperationalError("exception database unavailable")

    monkeypatch.setattr(
        frontline_assistant,
        "list_exceptions",
        unavailable,
    )

    result = frontline_assistant.build_frontline_context(
        "fulfillment_manager",
        scope,
        scope_id,
        "What should happen next?",
        datasets=datasets,
    )

    assert result["current_exception_records"] == []
    assert result["insufficient_context"][0]["code"] == (
        "current_exception_state_unavailable"
    )
    assert "Exception-dependent evidence is incomplete." in (
        result["insufficient_context"][0]["message"]
    )
    assert all(
        reference["dataset"] != "exceptions"
        for item in result["operational_evidence"]["observed_facts"]
        for reference in item.get("evidence", [])
    )


def test_unexpected_list_exceptions_value_error_is_not_not_found(
    datasets,
    monkeypatch,
):
    def unexpected_value_error(*args, **kwargs):
        raise ValueError("Unexpected filter failure")

    monkeypatch.setattr(
        frontline_assistant,
        "list_exceptions",
        unexpected_value_error,
    )

    result = frontline_assistant.build_frontline_context(
        "fulfillment_manager",
        "order",
        "ORD_000002",
        "What should happen next?",
        datasets=datasets,
    )

    assert result["current_exception_records"] == []
    assert result["insufficient_context"][0]["code"] == (
        "current_exception_state_unavailable"
    )


def test_no_network_wide_fallback(
    datasets,
    exception_database,
):
    with pytest.raises(
        frontline_assistant.FrontlineAssistantValidationError
    ):
        frontline_assistant.build_frontline_context(
            "fulfillment_manager",
            "network",
            None,
            "What is happening across the network?",
            datasets=datasets,
        )


def test_context_build_does_not_mutate_datasets_or_exception_store(
    datasets,
    exception_database,
):
    before = {
        name: frame.copy(deep=True)
        for name, frame in datasets.items()
    }
    before_records = exceptions.list_exceptions()

    frontline_assistant.build_frontline_context(
        "fulfillment_manager",
        "order",
        "ORD_000001",
        "What should happen next?",
        datasets=datasets,
    )

    for name, frame in datasets.items():
        pd.testing.assert_frame_equal(frame, before[name])
    assert exceptions.list_exceptions() == before_records
