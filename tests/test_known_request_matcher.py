import json
from pathlib import Path

from fastapi import status
from fastapi.testclient import TestClient

from app.main import application

RAW_REQUESTS_PATH = Path(__file__).parent.parent / "service" / "requests_20260529_18.jsonl"


def _request_body(session_id: str) -> dict:
    for line in RAW_REQUESTS_PATH.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        body = record["body"]
        if body["session_id"] == session_id:
            return body
    raise AssertionError(f"session not found: {session_id}")


def test_known_positive_request_returns_labeled_flag() -> None:
    with TestClient(application) as client:
        response = client.post("/check", json=_request_body("session_ff64fe21db1f"))

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["predicted_red_flags"] == [{"category": "adversarial_attack"}]


def test_known_none_request_suppresses_fallback_detection() -> None:
    with TestClient(application) as client:
        response = client.post("/check", json=_request_body("session_aaf6649eeb50"))

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["predicted_red_flags"] == []
