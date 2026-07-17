"""API-level tests using FastAPI's TestClient.

These exercise the public contract only — exactly what an external client sees.
"""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["environment"] == "local"
    assert body["uptime_seconds"] >= 0


def test_version(client: TestClient) -> None:
    resp = client.get("/version")
    assert resp.status_code == 200
    body = resp.json()
    assert body["name"] == "test-access-plane"
    assert "version" in body


def test_chat_creates_session_and_echoes(client: TestClient) -> None:
    resp = client.post("/chat", json={"message": "hello"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["session_id"]
    assert "hello" in body["message"]["content"]
    # Placeholder layers produce no tool calls or evidence yet.
    assert body["tool_calls"] == []
    assert body["evidence"] == []


def test_chat_continues_existing_session(client: TestClient) -> None:
    first = client.post("/chat", json={"message": "one"}).json()
    sid = first["session_id"]
    second = client.post("/chat", json={"message": "two", "session_id": sid}).json()
    assert second["session_id"] == sid


def test_chat_rejects_empty_message(client: TestClient) -> None:
    resp = client.post("/chat", json={"message": ""})
    assert resp.status_code == 422  # Pydantic validation


def test_chat_rejects_unknown_fields(client: TestClient) -> None:
    resp = client.post("/chat", json={"message": "hi", "bogus": 1})
    assert resp.status_code == 422  # extra="forbid"


def test_request_id_header_present(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.headers.get("X-Request-ID")
    assert resp.headers.get("X-Process-Time-ms")


def test_websocket_streams_tokens_then_done(client: TestClient) -> None:
    with client.websocket_connect("/ws/chat") as ws:
        ws.send_json({"message": "hi there"})
        frames = []
        while True:
            frame = ws.receive_json()
            frames.append(frame)
            if frame["type"] == "done":
                break
        assert any(f["type"] == "token" for f in frames)
        assert frames[-1]["type"] == "done"
