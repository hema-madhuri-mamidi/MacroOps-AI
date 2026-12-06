from fastapi.testclient import TestClient
from unittest.mock import patch

from src.backend.app.main import app

client = TestClient(app)


@patch("src.backend.app.main.answer_sop_question")
def test_ask_sop_success(mock_answer):

    mock_answer.return_value = {
        "answer": "Check the delayed order's current stage.",
        "sources": [
            {
                "document_id": "SOP_003",
                "title": "Picking Delay Response",
                "section": "S3",
                "distance": 0.42,
            }
        ],
    }

    response = client.post(
        "/api/sop/ask",
        json={
            "query": "What should staff do when an order is delayed?",
            "top_k": 5,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert "answer" in data
    assert len(data["sources"]) == 1
    assert data["sources"][0]["document_id"] == "SOP_003"


def test_ask_sop_rejects_empty_query():

    response = client.post(
        "/api/sop/ask",
        json={
            "query": "",
            "top_k": 5,
        },
    )

    assert response.status_code == 422


def test_ask_sop_rejects_invalid_top_k():

    response = client.post(
        "/api/sop/ask",
        json={
            "query": "What should staff do about delays?",
            "top_k": 25,
        },
    )

    assert response.status_code == 422