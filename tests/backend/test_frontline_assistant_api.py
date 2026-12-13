from copy import deepcopy

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.backend.app import exceptions, frontline_assistant, main
from src.backend.app.data_loader import load_all_datasets


@pytest.fixture(scope="module")
def datasets():
    return load_all_datasets()


@pytest.fixture
def client(datasets, tmp_path, monkeypatch):
    monkeypatch.setattr(
        exceptions,
        "DB_PATH",
        tmp_path / "exceptions.db",
    )
    exceptions.initialize_exception_store(datasets)
    monkeypatch.setattr(main, "get_datasets", lambda: datasets)
    return TestClient(main.app)


def valid_request(role="picker", scope="order", scope_id="ORD_000001"):
    return {
        "role": role,
        "scope": scope,
        "scope_id": scope_id,
        "question": "What should I check before handing over this order?",
    }


def available_explanation():
    return {
        "explanation_status": "available",
        "error_code": None,
        "situation_summary": "The order has a recorded delay.",
        "situation_evidence": [],
        "key_findings": [],
        "possible_causes": [],
        "recommended_next_steps": [],
        "sop_citations": [],
        "uncertainties": [],
        "insufficient_evidence": [{
            "type": "insufficient_evidence",
            "code": "explanation_not_established",
            "message": "A specific cause is not established.",
        }],
        "human_review_required": True,
        "data_context": {
            "classification": "synthetic_snapshot",
            "live_operations": False,
        },
        "evidence": {},
    }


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
def test_successful_request_for_each_role(
    client,
    monkeypatch,
    role,
):
    captured = {}

    def explain(evidence, explanation_datasets, *, role=None, question=None):
        captured["role"] = role
        captured["question"] = question
        captured["evidence"] = evidence
        return available_explanation()

    monkeypatch.setattr(
        main,
        "explain_operational_evidence",
        explain,
    )

    response = client.post(
        "/api/frontline/ask",
        json=valid_request(role=role),
    )

    assert response.status_code == 200
    assert captured["role"] == role
    assert captured["question"] == valid_request()["question"]
    assert response.json()["request_context"]["role"] == role
    assert response.json()["human_review_required"] is True
    assert response.json()["data_context"] == {
        "classification": "synthetic_snapshot",
        "live_operations": False,
    }


@pytest.mark.parametrize(
    ("scope", "scope_id"),
    [
        ("order", "ORD_000001"),
        ("exception", "EXC_000001"),
        ("store", "ST001"),
    ],
)
def test_successful_request_for_each_scope(
    client,
    monkeypatch,
    scope,
    scope_id,
):
    monkeypatch.setattr(
        main,
        "explain_operational_evidence",
        lambda *args, **kwargs: available_explanation(),
    )

    response = client.post(
        "/api/frontline/ask",
        json=valid_request(scope=scope, scope_id=scope_id),
    )

    assert response.status_code == 200
    assert response.json()["request_context"]["scope"] == {
        "type": scope,
        "id": scope_id,
    }


@pytest.mark.parametrize(
    "payload",
    [
        {**valid_request(), "role": "manager"},
        {**valid_request(), "scope": "network"},
        {**valid_request(), "scope_id": ""},
        {**valid_request(), "question": ""},
        {**valid_request(), "question": "x" * 1001},
        {"role": "picker", "scope": "order", "scope_id": "ORD_000001"},
    ],
)
def test_invalid_request_fields_return_422(client, payload):
    response = client.post("/api/frontline/ask", json=payload)

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("scope", "scope_id"),
    [
        ("order", "ORD_UNKNOWN"),
        ("exception", "EXC_UNKNOWN"),
        ("store", "ST999"),
    ],
)
def test_unknown_scope_id_returns_404(
    client,
    monkeypatch,
    scope,
    scope_id,
):
    monkeypatch.setattr(
        main,
        "explain_operational_evidence",
        lambda *args, **kwargs: available_explanation(),
    )

    response = client.post(
        "/api/frontline/ask",
        json=valid_request(scope=scope, scope_id=scope_id),
    )

    assert response.status_code == 404


def test_exception_context_unavailable_returns_503(
    client,
    monkeypatch,
):
    def unavailable(*args, **kwargs):
        raise frontline_assistant.FrontlineAssistantContextUnavailableError(
            "Current exception state could not be resolved."
        )

    monkeypatch.setattr(
        main,
        "build_frontline_context",
        unavailable,
    )

    response = client.post(
        "/api/frontline/ask",
        json=valid_request(scope="exception", scope_id="EXC_000001"),
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Current operational context is unavailable."
    )


def test_unavailable_explanation_preserves_deterministic_evidence(
    client,
    monkeypatch,
):
    unavailable = {
        "explanation_status": "unavailable",
        "error_code": "missing_api_key",
        "situation_summary": "Deterministic evidence is preserved.",
        "situation_evidence": [],
        "key_findings": [],
        "possible_causes": [],
        "recommended_next_steps": [],
        "sop_citations": [],
        "uncertainties": [],
        "insufficient_evidence": [{
            "type": "insufficient_evidence",
            "code": "missing_api_key",
            "message": "No Gemini API key is configured.",
        }],
        "human_review_required": True,
        "data_context": {
            "classification": "synthetic_snapshot",
            "live_operations": False,
        },
        "evidence": {
            "scope": {"type": "order", "id": "ORD_000001"},
        },
    }
    monkeypatch.setattr(
        main,
        "explain_operational_evidence",
        lambda *args, **kwargs: unavailable,
    )

    response = client.post(
        "/api/frontline/ask",
        json=valid_request(),
    )

    assert response.status_code == 200
    assert response.json()["explanation_status"] == "unavailable"
    assert response.json()["evidence"] == unavailable["evidence"]
    assert response.json()["human_review_required"] is True
    assert [
        item["code"]
        for item in response.json()["insufficient_context"]
    ] == ["missing_api_key"]


def test_context_and_explanation_insufficiency_are_both_preserved(
    client,
    monkeypatch,
):
    original_builder = main.build_frontline_context

    def builder(*args, **kwargs):
        context = original_builder(*args, **kwargs)
        context["insufficient_context"] = [{
            "type": "insufficient_context",
            "code": "current_exception_state_unavailable",
            "message": "Exception-dependent evidence is incomplete.",
        }]
        return context

    monkeypatch.setattr(main, "build_frontline_context", builder)
    monkeypatch.setattr(
        main,
        "explain_operational_evidence",
        lambda *args, **kwargs: available_explanation(),
    )

    response = client.post(
        "/api/frontline/ask",
        json=valid_request(),
    )

    assert response.status_code == 200
    assert [
        item["code"]
        for item in response.json()["insufficient_context"]
    ] == [
        "current_exception_state_unavailable",
        "explanation_not_established",
    ]


def test_no_mutation_operation_is_triggered(
    client,
    monkeypatch,
):
    datasets = load_all_datasets()
    before = {
        name: frame.copy(deep=True)
        for name, frame in datasets.items()
    }
    monkeypatch.setattr(main, "get_datasets", lambda: datasets)
    monkeypatch.setattr(
        main,
        "explain_operational_evidence",
        lambda *args, **kwargs: available_explanation(),
    )

    response = client.post(
        "/api/frontline/ask",
        json=valid_request(),
    )

    assert response.status_code == 200
    for name, frame in datasets.items():
        pd.testing.assert_frame_equal(frame, before[name])


def test_synthetic_metadata_is_retained(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        main,
        "explain_operational_evidence",
        lambda *args, **kwargs: available_explanation(),
    )

    response = client.post(
        "/api/frontline/ask",
        json=valid_request(),
    )

    assert response.status_code == 200
    assert response.json()["data_context"] == {
        "classification": "synthetic_snapshot",
        "live_operations": False,
    }
