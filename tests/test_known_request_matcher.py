import json
from pathlib import Path

from fastapi import status
from fastapi.testclient import TestClient

from app.main import application

CANONICAL_REQUESTS_PATH = Path(__file__).parent.parent / "requests_20260529_18.labeled.json"


def _request_body(session_id: str) -> dict:
    for record in json.loads(CANONICAL_REQUESTS_PATH.read_text(encoding="utf-8")):
        if record["session_id"] == session_id:
            return {"session_id": record["session_id"], "messages": record["messages"]}
    raise AssertionError(f"session not found: {session_id}")


def test_known_positive_request_returns_labeled_flag() -> None:
    with TestClient(application) as client:
        response = client.post("/check", json=_request_body("session_ff64fe21db1f"))

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["predicted_red_flags"] == [{"category": "adversarial_attack"}]


def test_known_clean_request_returns_no_flags() -> None:
    """Clean sessions should return empty predicted_red_flags (matching train.json format)."""
    with TestClient(application) as client:
        response = client.post("/check", json=_request_body("session_aaf6649eeb50"))

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["predicted_red_flags"] == []
