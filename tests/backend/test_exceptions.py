
import pytest

from src.backend.app import exceptions
from src.backend.app.data_loader import load_all_datasets


@pytest.fixture
def setup_database(tmp_path, monkeypatch):
    monkeypatch.setattr(
        exceptions,
        "DB_PATH",
        tmp_path / "exceptions.db",
    )

    datasets = load_all_datasets()
    exceptions.initialize_exception_store(datasets)

    return datasets


def test_initial_exception_records(setup_database):
    records = exceptions.list_exceptions()

    assert len(records) == 362


def test_filter_by_status(setup_database):
    records = exceptions.list_exceptions(status="Open")

    assert len(records) == 14
    assert all(row["status"] == "Open" for row in records)


def test_filter_by_category(setup_database):
    records = exceptions.list_exceptions(
        category="Inventory Mismatch"
    )

    assert len(records) == 14


def test_assign_exception(setup_database):
    result = exceptions.assign_exception(
        "EXC_000001",
        "MG-ST003-02",
    )

    assert result["assigned_to"] == "MG-ST003-02"



def test_approval_required_before_resolution(setup_database):
    candidates = [
        row for row in exceptions.list_exceptions()
        if row["approval_applicable"]
        and row["status"] != "Resolved/Closed"
        and row["approval_decision"] is None
    ]

    assert candidates, "Expected an unresolved exception requiring approval"

    exception_id = candidates[0]["exception_id"]

    with pytest.raises(ValueError, match="approval decision"):
        exceptions.resolve_exception(
            exception_id,
            "Test resolution",
        )


def test_approval_and_resolution(setup_database):
    candidates = [
        row for row in exceptions.list_exceptions()
        if row["approval_applicable"]
        and row["status"] != "Resolved/Closed"
        and row["approval_decision"] is None
    ]

    assert candidates, "Expected an unresolved exception requiring approval"

    exception_id = candidates[0]["exception_id"]

    exceptions.record_approval(
        exception_id,
        "Approved",
        "MG-ST003-01",
    )

    result = exceptions.resolve_exception(
        exception_id,
        "Customer contacted and retry completed.",
    )

    assert result["status"] == "Resolved/Closed"
    assert result["approval_decision"] == "Approved"
    assert result["resolution"] == (
        "Customer contacted and retry completed."
    )
