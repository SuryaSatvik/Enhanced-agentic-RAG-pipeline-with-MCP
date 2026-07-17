"""
Async MCP transports — the wire layer for tool execution.

PURPOSE
-------
Provide a single async ``Transport`` interface with multiple, interchangeable
implementations so the executor never knows (or cares) *how* a tool is reached:

  * ``InMemoryTransport``      — in-process backend (offline demo + tests)
  * ``StreamableHttpTransport``— real MCP streamable-HTTP client (network)
  * ``SseTransport``           — real MCP HTTP+SSE client (network)
  * ``StdioTransport``         — real local subprocess MCP server (newline JSON)

All network transports speak genuine MCP JSON-RPC (``initialize`` →
``tools/call``) and normalise the response into a ``RawToolResult``.

RESPONSIBILITY
--------------
* open/close the connection lifecycle (async)
* perform one ``tools/call`` and parse MCP content/structured output
* translate transport/protocol failures into ``TransportError`` (the executor
  converts these into structured ActionOutcomes — they never reach Claude raw)

INPUTS / OUTPUTS
----------------
Input : tool name, arguments mapping, ``CallContext`` (trusted identity/headers).
Output: ``RawToolResult`` (or raises ``TransportError`` / ``asyncio.TimeoutError``).

INTERACTION WITH OTHER LAYERS
-----------------------------
Constructed by the ToolRegistry from ``TransportConfig``. Trusted identity is
injected from the ``CallContext`` (never from reasoning args), which is how
server-side authorization is enforced at the boundary.

FUTURE EXTENSIBILITY
--------------------
New transports implement ``Transport`` and register in the registry's factory.
``httpx`` is imported lazily so the offline path has zero network dependencies.
"""
from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable, Mapping

from .actions import RawToolResult, ResultItem
from .config import TransportConfig, TransportKind
from .context import CallContext


class TransportError(Exception):
    """Raised on any transport/protocol-level failure (connection, parse, …)."""


# Handler type used by the in-memory transport.
InMemoryHandler = Callable[[str, Mapping[str, Any], CallContext], Awaitable[RawToolResult]]


class Transport(ABC):
    """Abstract async transport. One instance per registered server."""

    kind: TransportKind

    @abstractmethod
    async def call(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        context: CallContext,
    ) -> RawToolResult:
        """Execute a single tool call and return a normalised result."""

    async def aclose(self) -> None:  # pragma: no cover - default no-op
        """Release any resources. Idempotent."""
        return None


# --- In-memory transport ----------------------------------------------------
class InMemoryTransport(Transport):
    """
    Drives an in-process async handler. Used to bind the deterministic Layer 3
    backends (and any future local adapter) without a network hop, keeping the
    demo + tests fully offline and reproducible.
    """

    kind = TransportKind.IN_MEMORY

    def __init__(self, handler: InMemoryHandler, name: str = "in_memory") -> None:
        self._handler = handler
        self._name = name

    async def call(
        self, tool: str, arguments: Mapping[str, Any], context: CallContext
    ) -> RawToolResult:
        return await self._handler(tool, arguments, context)


# --- MCP JSON-RPC parsing shared by network transports ----------------------
def _parse_mcp_result(payload: Mapping[str, Any]) -> RawToolResult:
    """Translate an MCP ``tools/call`` JSON-RPC result into RawToolResult."""
    if "error" in payload:
        err = payload["error"]
        msg = err.get("message", "tool error") if isinstance(err, dict) else str(err)
        return RawToolResult(items=(ResultItem(text=str(msg)),), is_error=True)

    result = payload.get("result", payload)
    content = result.get("content", []) if isinstance(result, dict) else []
    structured = result.get("structuredContent") if isinstance(result, dict) else None
    is_error = bool(result.get("isError", False)) if isinstance(result, dict) else False

    items: list[ResultItem] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            items.append(ResultItem(text=str(block.get("text", "")),
                                    metadata=dict(block.get("annotations", {}) or {})))
        elif block.get("type") in ("resource", "resource_link"):
            res = block.get("resource", block)
            items.append(ResultItem(text=str(res.get("text", res.get("uri", ""))),
                                    metadata=dict(res)))
    if not items and structured:
        items.append(ResultItem(text=json.dumps(structured), metadata=dict(structured)))

    return RawToolResult(items=tuple(items), is_error=is_error,
                         raw_meta=dict(structured or {}))


class _HttpMcpClient:
    """
    Minimal real MCP client over HTTP (shared by streamable-HTTP and SSE).
    Performs the ``initialize`` handshake once, persists the negotiated
    ``Mcp-Session-Id``, then issues ``tools/call`` requests. Uses ``httpx``
    (imported lazily so offline runs never require it).
    """

    def __init__(self, url: str, headers: Mapping[str, str], accept_sse: bool) -> None:
        self._url = url
        self._headers = dict(headers)
        self._accept_sse = accept_sse
        self._client: Any = None
        self._session_id: str | None = None
        self._rpc_id = 0
        self._lock = asyncio.Lock()

    async def _ensure(self) -> None:
        if self._client is not None:
            return
        try:
            import httpx  # lazy: only needed for the network path
        except ImportError as exc:  # pragma: no cover - env guard
            raise TransportError("httpx is required for network MCP transports") from exc
        self._client = httpx.AsyncClient(timeout=None)
        await self._initialize()

    def _next_id(self) -> int:
        self._rpc_id += 1
        return self._rpc_id

    def _base_headers(self) -> dict[str, str]:
        accept = "application/json"
        if self._accept_sse:
            accept += ", text/event-stream"
        h = {"Content-Type": "application/json", "Accept": accept, **self._headers}
        if self._session_id:
            h["Mcp-Session-Id"] = self._session_id
        return h

    async def _post(self, method: str, params: Mapping[str, Any] | None) -> Mapping[str, Any]:
        body = {"jsonrpc": "2.0", "id": self._next_id(), "method": method}
        if params is not None:
            body["params"] = params
        resp = await self._client.post(self._url, json=body, headers=self._base_headers())
        if resp.status_code >= 400:
            raise TransportError(f"HTTP {resp.status_code} from MCP server")
        sid = resp.headers.get("Mcp-Session-Id")
        if sid:
            self._session_id = sid
        ctype = resp.headers.get("Content-Type", "")
        if "text/event-stream" in ctype:
            return self._parse_sse(resp.text)
        return resp.json()

    @staticmethod
    def _parse_sse(text: str) -> Mapping[str, Any]:
        """Pick the last JSON ``data:`` event from an SSE response body."""
        last: Mapping[str, Any] = {}
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("data:"):
                chunk = line[len("data:"):].strip()
                if chunk and chunk != "[DONE]":
                    try:
                        last = json.loads(chunk)
                    except json.JSONDecodeError:
                        continue
        if not last:
            raise TransportError("no JSON data event in SSE response")
        return last

    async def _initialize(self) -> None:
        await self._post(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "agentic-rag-layer4", "version": "1.0.0"},
            },
        )
        # best-effort 'initialized' notification (no id, no response expected)
        try:
            await self._client.post(
                self._url,
                json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                headers=self._base_headers(),
            )
        except Exception:  # pragma: no cover - notification is best-effort
            pass

    async def call_tool(
        self, tool: str, arguments: Mapping[str, Any], context: CallContext
    ) -> RawToolResult:
        async with self._lock:
            await self._ensure()
            # trusted identity is injected as protocol metadata, never as a
            # model-authored argument
            self._headers.update(context.auth_headers)
            payload = await self._post(
                "tools/call", {"name": tool, "arguments": dict(arguments)}
            )
        return _parse_mcp_result(payload)

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


class StreamableHttpTransport(Transport):
    """Real MCP streamable-HTTP client."""

    kind = TransportKind.STREAMABLE_HTTP

    def __init__(self, url: str, headers: Mapping[str, str] | None = None) -> None:
        self._client = _HttpMcpClient(url, headers or {}, accept_sse=True)

    async def call(
        self, tool: str, arguments: Mapping[str, Any], context: CallContext
    ) -> RawToolResult:
        return await self._client.call_tool(tool, arguments, context)

    async def aclose(self) -> None:
        await self._client.aclose()


class SseTransport(Transport):
    """Real MCP HTTP+SSE client (JSON-RPC POST, SSE-framed responses)."""

    kind = TransportKind.SSE

    def __init__(self, url: str, headers: Mapping[str, str] | None = None) -> None:
        self._client = _HttpMcpClient(url, headers or {}, accept_sse=True)

    async def call(
        self, tool: str, arguments: Mapping[str, Any], context: CallContext
    ) -> RawToolResult:
        return await self._client.call_tool(tool, arguments, context)

    async def aclose(self) -> None:
        await self._client.aclose()


class StdioTransport(Transport):
    """
    Real local-subprocess MCP server speaking newline-delimited JSON-RPC over
    stdio. Spawns the process on first use and performs the initialize
    handshake; one request/response pair per ``call``.
    """

    kind = TransportKind.STDIO

    def __init__(self, command: tuple[str, ...]) -> None:
        if not command:
            raise ValueError("stdio transport requires a command")
        self._command = command
        self._proc: asyncio.subprocess.Process | None = None
        self._rpc_id = 0
        self._lock = asyncio.Lock()

    async def _ensure(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            return
        self._proc = await asyncio.create_subprocess_exec(
            *self._command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await self._send({
            "jsonrpc": "2.0", "id": self._next_id(), "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                       "clientInfo": {"name": "agentic-rag-layer4", "version": "1.0.0"}},
        })
        await self._recv()
        await self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _next_id(self) -> int:
        self._rpc_id += 1
        return self._rpc_id

    async def _send(self, message: Mapping[str, Any]) -> None:
        assert self._proc and self._proc.stdin
        self._proc.stdin.write((json.dumps(message) + "\n").encode())
        await self._proc.stdin.drain()

    async def _recv(self) -> Mapping[str, Any]:
        assert self._proc and self._proc.stdout
        line = await self._proc.stdout.readline()
        if not line:
            raise TransportError("stdio MCP server closed the stream")
        try:
            return json.loads(line.decode())
        except json.JSONDecodeError as exc:
            raise TransportError("malformed JSON from stdio MCP server") from exc

    async def call(
        self, tool: str, arguments: Mapping[str, Any], context: CallContext
    ) -> RawToolResult:
        async with self._lock:
            await self._ensure()
            await self._send({
                "jsonrpc": "2.0", "id": self._next_id(), "method": "tools/call",
                "params": {"name": tool, "arguments": dict(arguments)},
            })
            payload = await self._recv()
        return _parse_mcp_result(payload)

    async def aclose(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            try:
                self._proc.terminate()
                await asyncio.wait_for(self._proc.wait(), timeout=2.0)
            except (ProcessLookupError, asyncio.TimeoutError):  # pragma: no cover
                pass
            self._proc = None


def build_transport(
    config: TransportConfig,
    in_memory_handler: InMemoryHandler | None = None,
    server_name: str = "",
) -> Transport:
    """Factory: construct the concrete Transport for a TransportConfig."""
    config.validate()
    if config.kind is TransportKind.IN_MEMORY:
        if in_memory_handler is None:
            raise ValueError(
                f"in_memory transport for {server_name!r} needs a bound handler"
            )
        return InMemoryTransport(in_memory_handler, name=server_name)
    if config.kind is TransportKind.STREAMABLE_HTTP:
        return StreamableHttpTransport(config.url or "", config.headers)
    if config.kind is TransportKind.SSE:
        return SseTransport(config.url or "", config.headers)
    if config.kind is TransportKind.STDIO:
        return StdioTransport(config.command)
    raise ValueError(f"unsupported transport kind: {config.kind}")  # pragma: no cover


__all__ = [
    "Transport",
    "TransportError",
    "InMemoryTransport",
    "StreamableHttpTransport",
    "SseTransport",
    "StdioTransport",
    "build_transport",
    "build_transport",
]
