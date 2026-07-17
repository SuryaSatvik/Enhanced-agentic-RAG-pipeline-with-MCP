"""
Tool registry — the configuration-driven catalogue of executable tools.

PURPOSE
-------
Turn ``LayerConfig`` into a live, queryable catalogue that maps a tool name to
its spec, owning server, and transport. The executor asks the registry "does
this tool exist, are these arguments valid, please dispatch" — and never knows
which transport (in-memory / HTTP / SSE / stdio) actually serves it. New MCP
servers are added by config; this class needs no edits (open/closed).

RESPONSIBILITY
--------------
* build one Transport per enabled server (via the transport factory)
* index tools by name; expose existence + spec lookup
* validate arguments against the declared schema (types + required)
* dispatch a validated call to the correct transport
* own the transport lifecycle (async close)

INPUTS / OUTPUTS
----------------
Input : a ``LayerConfig`` (+ optional in-memory handler factories).
Output: ``RawToolResult`` from ``dispatch`` (or a typed validation error).

INTERACTION WITH OTHER LAYERS
-----------------------------
Consumed by ``ActionExecutor``. Trusted identity is passed through as a
``CallContext``; the registry itself holds no per-request state, so it is safe
to share across concurrent executions.

FUTURE EXTENSIBILITY
--------------------
Hot-swapping a server: build a new registry from updated config and swap the
reference; in-flight calls finish on the old transports. A future dynamic
``tools/list`` discovery step would populate ``_tools`` at connect time instead
of from static config — call sites are unaffected.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping

from .actions import RawToolResult
from .config import LayerConfig, ParamType, ServerConfig, ToolSpec, TransportKind
from .context import CallContext
from .transports import InMemoryHandler, Transport, build_transport


class UnknownToolError(KeyError):
    """Requested tool is not registered."""


class SchemaValidationError(ValueError):
    """Arguments failed schema validation. Carries structured detail."""

    def __init__(self, tool: str, problems: list[str]) -> None:
        self.tool = tool
        self.problems = problems
        super().__init__(f"invalid arguments for {tool!r}: {'; '.join(problems)}")


# Map ParamType -> python types accepted (bool excluded from int per Python's
# bool-is-int quirk being undesirable here).
_TYPE_CHECKS: dict[ParamType, Callable[[Any], bool]] = {
    ParamType.STRING: lambda v: isinstance(v, str),
    ParamType.INTEGER: lambda v: isinstance(v, int) and not isinstance(v, bool),
    ParamType.NUMBER: lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    ParamType.BOOLEAN: lambda v: isinstance(v, bool),
    ParamType.OBJECT: lambda v: isinstance(v, Mapping),
    ParamType.ARRAY: lambda v: isinstance(v, (list, tuple)),
}


class ToolRegistry:
    """Live catalogue of tools + their transports built from configuration."""

    def __init__(
        self,
        config: LayerConfig,
        handler_factories: Mapping[str, Callable[[], InMemoryHandler]] | None = None,
    ) -> None:
        self._config = config
        self._handler_factories = dict(handler_factories or {})
        self._tools: dict[str, ToolSpec] = {}
        self._tool_server: dict[str, str] = {}
        self._transports: dict[str, Transport] = {}
        self._build()

    # --- construction -------------------------------------------------------
    def _build(self) -> None:
        for server in self._config.servers:
            if not server.enabled:
                continue
            self._transports[server.name] = self._make_transport(server)
            for tool in server.tools:
                if tool.name in self._tools:
                    raise ValueError(
                        f"tool name collision: {tool.name!r} on servers "
                        f"{self._tool_server[tool.name]!r} and {server.name!r}"
                    )
                self._tools[tool.name] = tool
                self._tool_server[tool.name] = server.name

    def _make_transport(self, server: ServerConfig) -> Transport:
        handler = None
        if server.transport.kind is TransportKind.IN_MEMORY:
            backend = server.transport.backend or ""
            factory = self._handler_factories.get(backend)
            if factory is None:
                raise ValueError(
                    f"no in-memory handler factory registered for backend "
                    f"{backend!r} (server {server.name!r})"
                )
            handler = factory()
        return build_transport(server.transport, handler, server.name)

    # --- queries ------------------------------------------------------------
    def has_tool(self, name: str) -> bool:
        return name in self._tools

    def get_spec(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise UnknownToolError(name) from exc

    def specs(self) -> dict[str, ToolSpec]:
        return dict(self._tools)

    def list_tools(self) -> list[str]:
        return sorted(self._tools)

    # --- validation ---------------------------------------------------------
    def validate_arguments(self, name: str, arguments: Mapping[str, Any]) -> None:
        """Raise SchemaValidationError if arguments don't satisfy the spec."""
        spec = self.get_spec(name)
        problems: list[str] = []
        for param in spec.required_params():
            if param.name not in arguments or arguments[param.name] is None:
                problems.append(f"missing required argument {param.name!r}")
        for param in spec.params:
            if param.name in arguments and arguments[param.name] is not None:
                check = _TYPE_CHECKS[param.type]
                if not check(arguments[param.name]):
                    problems.append(
                        f"argument {param.name!r} must be {param.type.value}"
                    )
        if problems:
            raise SchemaValidationError(name, problems)

    # --- dispatch -----------------------------------------------------------
    async def dispatch(
        self, name: str, arguments: Mapping[str, Any], context: CallContext
    ) -> RawToolResult:
        """Validate then route the call to the owning server's transport."""
        self.validate_arguments(name, arguments)
        transport = self._transports[self._tool_server[name]]
        return await transport.call(name, arguments, context)

    def transport_kind(self, name: str) -> str:
        return self._transports[self._tool_server[name]].kind.value

    # --- lifecycle ----------------------------------------------------------
    async def aclose(self) -> None:
        for transport in self._transports.values():
            await transport.aclose()


__all__ = ["ToolRegistry", "UnknownToolError", "SchemaValidationError"]
