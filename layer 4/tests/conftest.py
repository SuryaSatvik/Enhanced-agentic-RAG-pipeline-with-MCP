"""
Shared fixtures + lightweight fake transports for the Layer 4 test suite.

These fakes implement the ``Transport`` interface so the executor/registry can
be exercised deterministically (slow, flaky, malformed, empty, error) without
any real network — while the production transports remain the real MCP clients.
"""
from __future__ import annotations

import asyncio
from typing import Any, Mapping

import pytest

from src.actions import RawToolResult, ResultItem
from src.config import (
    LayerConfig,
    ParamSpec,
    ParamType,
    ServerConfig,
    ToolSpec,
    TransportConfig,
    TransportKind,
)
from src.context import CallContext
from src.registry import ToolRegistry
from src.transports import Transport, TransportError


SESSION = {"employee_id": "E-00042", "grade": "M3"}


# --- programmable fake transport -------------------------------------------
class ScriptedTransport(Transport):
    """A transport whose behaviour per tool is supplied as a callable script."""

    kind = TransportKind.IN_MEMORY

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self._scripts: dict[str, Any] = {}

    def script(self, tool: str, behaviour) -> None:
        self._scripts[tool] = behaviour

    async def call(self, tool, arguments, context) -> RawToolResult:
        self.calls.append((tool, dict(arguments)))
        behaviour = self._scripts.get(tool)
        if behaviour is None:
            return RawToolResult.of_text(f"default::{tool}")
        result = behaviour(arguments, context, len(self.calls))
        if asyncio.iscoroutine(result):
            result = await result
        return result


@pytest.fixture
def session() -> dict:
    return dict(SESSION)


@pytest.fixture
def context(session) -> CallContext:
    return CallContext(session=session, correlation_id="test")


def make_registry_with_transport(transport: Transport, tools: list[ToolSpec]) -> ToolRegistry:
    """Build a registry whose single server is the supplied fake transport."""
    server = ServerConfig(
        name="fake",
        transport=TransportConfig(kind=TransportKind.IN_MEMORY, backend="fake"),
        tools=tuple(tools),
    )
    cfg = LayerConfig(servers=(server,))
    # Inject the prebuilt transport directly, bypassing the factory.
    reg = ToolRegistry.__new__(ToolRegistry)
    reg._config = cfg
    reg._handler_factories = {}
    reg._tools = {t.name: t for t in tools}
    reg._tool_server = {t.name: "fake" for t in tools}
    reg._transports = {"fake": transport}
    return reg


@pytest.fixture
def scripted():
    return ScriptedTransport()


@pytest.fixture
def echo_tool() -> ToolSpec:
    return ToolSpec(
        name="echo",
        server="fake",
        source="filesystem",
        authority=40,
        params=(ParamSpec(name="text", type=ParamType.STRING, required=True),),
    )
