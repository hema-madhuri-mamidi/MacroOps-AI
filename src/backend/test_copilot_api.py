import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.backend.app import main
from src.backend.app.data_loader import load_all_datasets, validate_datasets
from src.backend.app.kpis import calculate_kpis


@pytest.fixture(scope="module")
def operational_datasets():
    datasets = load_all_datasets()
    validate_datasets(datasets)
    return datasets


@pytest.fixture
def client(operational_datasets, monkeypatch):
    monkeypatch.setattr(
        main,
        "get_datasets",
        lambda: operational_datasets,
    )
    return TestClient(main.app)


@pytest.fixture
def scope_ids(operational_datasets):
    return {
        "store": operational_datasets["stores"].iloc[0]["store_id"],
        "order": operational_datasets["orders"].iloc[0]["order_id"],
        "exception": operational_datasets["exceptions"].iloc[0]["exception_id"],
    }


@pytest.mark.parametrize(
    ("scope", "scope_id"),
    [
        ("network", None),
        ("store", "store"),
        ("order", "order"),
        ("exception", "exception"),
    ],
)
def test_analyze_supported_scopes(client, scope_ids, scope, scope_id):
    selected_id = scope_ids[scope_id] if scope_id is not None else None
    response = client.post(
        "/api/copilot/analyze",
        json={"scope": scope, "scope_id": selected_id},
    )

    assert response.status_code == 200
    assert response.json()["scope"] == {"type": scope, "id": selected_id}
    assert response.json()["data_context"] == {
        "classification": "synthetic_snapshot",
        "live_operations": False,
    }


@pytest.mark.parametrize("scope", ["invalid", "", None])
def test_invalid_scope_returns_422(client, scope):
    response = client.post(
        "/api/copilot/analyze",
        json={"scope": scope},
    )

    assert response.status_code == 422


@pytest.mark.parametrize("scope", ["store", "order", "exception"])
def test_missing_scope_id_returns_422(client, scope):
    response = client.post(
        "/api/copilot/analyze",
        json={"scope": scope},
    )

    assert response.status_code == 422


def test_network_scope_with_non_null_scope_id_returns_422(client):
    response = client.post(
        "/api/copilot/analyze",
        json={"scope": "network", "scope_id": "unexpected"},
    )

    assert response.status_code == 422


@pytest.mark.parametrize("scope_id", ["", "   "])
def test_empty_or_whitespace_scope_id_returns_422(client, scope_id):
    response = client.post(
        "/api/copilot/analyze",
        json={"scope": "order", "scope_id": scope_id},
    )

    assert response.status_code == 422


@pytest.mark.parametrize("scope", ["store", "order", "exception"])
def test_scope_ids_match_case_insensitively(client, scope_ids, scope):
    requested_id = scope_ids[scope].swapcase()

    response = client.post(
        "/api/copilot/analyze",
        json={"scope": scope, "scope_id": requested_id},
    )

    assert response.status_code == 200
    assert response.json()["scope"] == {"type": scope, "id": requested_id}


@pytest.mark.parametrize(
    ("scope", "unknown_id"),
    [
        ("store", "unknown-store-id"),
        ("order", "unknown-order-id"),
        ("exception", "unknown-exception-id"),
    ],
)
def test_unknown_scope_id_returns_404(client, scope, unknown_id):
    response = client.post(
        "/api/copilot/analyze",
        json={"scope": scope, "scope_id": unknown_id},
    )

    assert response.status_code == 404


def test_existing_order_with_missing_related_stage_is_not_404(
    operational_datasets,
    monkeypatch,
):
    datasets = dict(operational_datasets)
    order_id = operational_datasets["picking"].iloc[0]["order_id"]
    normalized_order_id = str(order_id).strip().casefold()
    picking = operational_datasets["picking"]
    matching_order = (
        picking["order_id"]
        .astype("string")
        .str.strip()
        .str.casefold()
        == normalized_order_id
    )
    matching_dataset_order = (
        operational_datasets["orders"]["order_id"]
        .astype("string")
        .str.strip()
        .str.casefold()
        .eq(normalized_order_id)
        .fillna(False)
    )
    assert matching_order.any()
    assert matching_dataset_order.any()
    datasets["picking"] = picking.loc[~matching_order].copy()
    monkeypatch.setattr(main, "get_datasets", lambda: datasets)
    client = TestClient(main.app)

    response = client.post(
        "/api/copilot/analyze",
        json={"scope": "order", "scope_id": order_id},
    )

    assert response.status_code == 200
    assert response.json()["scope"]["id"] == order_id


@pytest.mark.parametrize(
    ("scope", "dataset_name"),
    [
        ("store", "stores"),
        ("order", "orders"),
        ("exception", "exceptions"),
    ],
)
def test_missing_scope_dataset_returns_data_integrity_error(
    client,
    operational_datasets,
    monkeypatch,
    scope,
    dataset_name,
):
    datasets = dict(operational_datasets)
    datasets.pop(dataset_name)
    monkeypatch.setattr(main, "get_datasets", lambda: datasets)
    monkeypatch.setattr(
        main,
        "build_operational_evidence",
        lambda **kwargs: pytest.fail("Evidence engine should not be called"),
    )

    response = client.post(
        "/api/copilot/analyze",
        json={"scope": scope, "scope_id": "present-id"},
    )

    assert response.status_code == 500
    assert dataset_name in response.json()["detail"]


@pytest.mark.parametrize(
    ("scope", "dataset_name", "id_column"),
    [
        ("store", "stores", "store_id"),
        ("order", "orders", "order_id"),
        ("exception", "exceptions", "exception_id"),
    ],
)
def test_missing_scope_identifier_column_returns_data_integrity_error(
    client,
    operational_datasets,
    monkeypatch,
    scope,
    dataset_name,
    id_column,
):
    datasets = dict(operational_datasets)
    datasets[dataset_name] = datasets[dataset_name].drop(columns=[id_column])
    monkeypatch.setattr(main, "get_datasets", lambda: datasets)
    monkeypatch.setattr(
        main,
        "build_operational_evidence",
        lambda **kwargs: pytest.fail("Evidence engine should not be called"),
    )

    response = client.post(
        "/api/copilot/analyze",
        json={"scope": scope, "scope_id": "present-id"},
    )

    assert response.status_code == 500
    assert id_column in response.json()["detail"]


def test_network_response_is_strictly_json_serializable(client):
    response = client.post(
        "/api/copilot/analyze",
        json={"scope": "network", "scope_id": None},
    )

    assert response.status_code == 200
    json.dumps(response.json(), allow_nan=False)


def test_analysis_does_not_mutate_operational_datasets(
    client,
    operational_datasets,
    scope_ids,
):
    before = {
        name: frame.copy(deep=True)
        for name, frame in operational_datasets.items()
    }

    response = client.post(
        "/api/copilot/analyze",
        json={"scope": "order", "scope_id": scope_ids["order"]},
    )

    assert response.status_code == 200
    assert response.json()["state_changes"] == []
    assert "scenario_labels" not in response.text
    for name, frame in operational_datasets.items():
        pd.testing.assert_frame_equal(frame, before[name])


def test_existing_health_and_kpi_endpoints_are_unaffected(
    client,
    operational_datasets,
):
    health_response = client.get("/api/health")
    kpi_response = client.get("/api/kpis")

    assert health_response.status_code == 200
    assert health_response.json()["status"] == "healthy"
    assert kpi_response.status_code == 200
    assert kpi_response.json() == calculate_kpis(operational_datasets)
