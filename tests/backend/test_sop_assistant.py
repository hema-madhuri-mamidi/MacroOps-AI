
import pytest

from src.backend.app.data_loader import load_all_datasets
from src.backend.app.sop_assistant import search_sop


@pytest.fixture
def datasets():
    return load_all_datasets()


def test_sop_search_returns_results(datasets):
    results = search_sop(
        datasets,
        "delivery delay",
    )

    assert len(results) > 0
    assert "content" in results[0]
    assert "document_id" in results[0]


def test_only_approved_sops_are_returned(datasets):
    results = search_sop(
        datasets,
        "inventory stock mismatch",
    )

    assert all(
        str(row["approval_status"]).casefold() == "approved"
        for _, row in datasets["sop_knowledge"].iterrows()
        if row["document_id"] in {
            result["document_id"] for result in results
        }
    )


def test_top_k_limit(datasets):
    results = search_sop(
        datasets,
        "delivery",
        top_k=2,
    )

    assert len(results) <= 2


def test_empty_query_rejected(datasets):
    with pytest.raises(ValueError, match="empty"):
        search_sop(datasets, "")


def test_invalid_top_k_rejected(datasets):
    with pytest.raises(ValueError, match="top_k"):
        search_sop(datasets, "delivery", top_k=25)
