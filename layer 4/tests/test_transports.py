"""Transport tests: MCP result parsing, in-memory backend, real HTTP client path."""
from __future__ import annotations

import json

import httpx
import pytest

from src.context import CallContext
from src.transports import (
    StreamableHttpTransport, _parse_mcp_result, InMemoryTransport,
)
from src.backends import make_hr_handler


SESSION = {"employee_id": "E-00042", "grade": "M3"}


def test_parse_mcp_text_content():
    payload = {"result": {"content": [{"type": "text", "text": "hello"}],
                          "isError": False}}
    res = _parse_mcp_result(payload)
    assert res.text == "hello" and not res.is_error


def test_parse_mcp_error():
    res = _parse_mcp_result({"error": {"code": -1, "message": "boom"}})
    assert res.is_error and "boom" in res.text


def test_parse_mcp_structured_only():
    res = _parse_mcp_result({"result": {"content": [], "structuredContent": {"a": 1}}})
    assert res.items and res.raw_meta == {"a": 1}


@pytest.mark.asyncio
async def test_in_memory_transport_drives_layer3():
    tr = InMemoryTransport(make_hr_handler())
    ctx = CallContext(session=SESSION)
    res = await tr.call("get_leave_balance", {"leave_type": "annual"}, ctx)
    assert "balance=12" in res.text


@pytest.mark.asyncio
async def test_streamable_http_real_client_path(monkeypatch):
    """Exercise the real MCP client (initialize + tools/call) over httpx MockTransport."""
    seen = {"methods": []}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen["methods"].append(body.get("method"))
        if body.get("method") == "initialize":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"],
                                             "result": {"protocolVersion": "2025-06-18"}},
                                  headers={"Mcp-Session-Id": "sess-1"})
        if body.get("method") == "tools/call":
            assert request.headers.get("Mcp-Session-Id") == "sess-1"
            return httpx.Response(200, json={
                "jsonrpc": "2.0", "id": body["id"],
                "result": {"content": [{"type": "text", "text": "net-result"}]}})
        return httpx.Response(202)  # notifications

    mock = httpx.MockTransport(handler)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda *a, **k: real_client(transport=mock))

    tr = StreamableHttpTransport("https://server.example/mcp")
    res = await tr.call("vector_search", {"query": "x"}, CallContext(session=SESSION))
    assert res.text == "net-result"
    assert "initialize" in seen["methods"]
    assert "tools/call" in seen["methods"]
    await tr.aclose()
