"""
Configuration model for the Action Execution & Observation layer.

PURPOSE
-------
Make the layer *configuration driven*. Which MCP servers exist, how they are
reached (transport), which tools they expose, each tool's argument schema, its
source label, trust authority, timeout and retry budget — all of this is data,
never hard-coded branching in the executor. Adding a new MCP server is a config
change, not a code change (open/closed principle).

RESPONSIBILITY
--------------
* Define immutable, strongly-typed configuration dataclasses.
* Provide schema-level validation of the configuration itself.
* Provide a ``default_config()`` describing the six in-process MCP servers used
  by the offline demo + test harness.

INPUTS / OUTPUTS
----------------
Input : a plain ``dict`` (e.g. parsed from YAML/JSON/env) or the built-in
        default.
Output: a frozen ``LayerConfig`` consumed by the ToolRegistry and the
        ActionExecutor.

INTERACTION WITH OTHER LAYERS
-----------------------------
Read by ``registry.ToolRegistry`` (to build adapters/transports) and by
``executor.ActionExecutor`` (for default timeout/retry/parallelism/budgets).
Nothing here reasons about queries — it only describes capability.

FUTURE EXTENSIBILITY
--------------------
New transport kinds (gRPC, websocket) extend ``TransportKind`` + the registry's
transport factory. Distributed execution adds fields here (e.g. a worker pool
endpoint) without touching call sites.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Mapping


class TransportKind(str, enum.Enum):
    """How a registered MCP server is reached."""

    IN_MEMORY = "in_memory"          # in-process adapter (tests / offline demo)
    STREAMABLE_HTTP = "streamable_http"  # MCP streamable-HTTP (real network)
    SSE = "sse"                      # MCP HTTP+SSE transport (real network)
    STDIO = "stdio"                  # local subprocess MCP server


class ParamType(str, enum.Enum):
    """Supported argument value types for lightweight schema validation."""

    STRING = "string"
    INTEGER = "integer"
    NUMBER = "number"
    BOOLEAN = "boolean"
    OBJECT = "object"
    ARRAY = "array"


@dataclass(frozen=True)
class ParamSpec:
    """A single tool argument definition (a minimal JSON-schema subset)."""

    name: str
    type: ParamType
    required: bool = True
    description: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ParamSpec":
        return cls(
            name=str(data["name"]),
            type=ParamType(data.get("type", "string")),
            required=bool(data.get("required", True)),
            description=str(data.get("description", "")),
        )


@dataclass(frozen=True)
class ToolSpec:
    """
    Declarative description of one tool exposed by a server.

    ``source`` and ``authority`` feed the trust model: every observation this
    tool returns is tagged with them, so the ObservationProcessor and Layer 3's
    reconciliation logic can rank evidence consistently.
    """

    name: str
    server: str
    description: str = ""
    params: tuple[ParamSpec, ...] = ()
    source: str = "unknown"
    authority: int = 0
    timeout_s: float | None = None      # overrides server/global default
    max_retries: int | None = None      # overrides server/global default

    @classmethod
    def from_dict(cls, server: str, data: Mapping[str, Any]) -> "ToolSpec":
        return cls(
            name=str(data["name"]),
            server=server,
            description=str(data.get("description", "")),
            params=tuple(ParamSpec.from_dict(p) for p in data.get("params", [])),
            source=str(data.get("source", "unknown")),
            authority=int(data.get("authority", 0)),
            timeout_s=(float(data["timeout_s"]) if "timeout_s" in data else None),
            max_retries=(int(data["max_retries"]) if "max_retries" in data else None),
        )

    def required_params(self) -> tuple[ParamSpec, ...]:
        return tuple(p for p in self.params if p.required)


@dataclass(frozen=True)
class TransportConfig:
    """Connection details for a server's transport."""

    kind: TransportKind
    # network transports
    url: str | None = None
    headers: Mapping[str, str] = field(default_factory=dict)
    # stdio transport
    command: tuple[str, ...] = ()
    # in-memory transport: name of the backend factory to bind (see registry)
    backend: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TransportConfig":
        kind = TransportKind(data["kind"])
        return cls(
            kind=kind,
            url=data.get("url"),
            headers=dict(data.get("headers", {})),
            command=tuple(data.get("command", ())),
            backend=data.get("backend"),
        )

    def validate(self) -> None:
        if self.kind in (TransportKind.STREAMABLE_HTTP, TransportKind.SSE):
            if not self.url:
                raise ValueError(f"{self.kind.value} transport requires a url")
        elif self.kind is TransportKind.STDIO:
            if not self.command:
                raise ValueError("stdio transport requires a command")
        elif self.kind is TransportKind.IN_MEMORY:
            if not self.backend:
                raise ValueError("in_memory transport requires a backend name")


@dataclass(frozen=True)
class ServerConfig:
    """One registered MCP server and the tools it exposes."""

    name: str
    transport: TransportConfig
    tools: tuple[ToolSpec, ...] = ()
    enabled: bool = True

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ServerConfig":
        name = str(data["name"])
        return cls(
            name=name,
            transport=TransportConfig.from_dict(data["transport"]),
            tools=tuple(ToolSpec.from_dict(name, t) for t in data.get("tools", [])),
            enabled=bool(data.get("enabled", True)),
        )

    def validate(self) -> None:
        self.transport.validate()
        seen: set[str] = set()
        for tool in self.tools:
            if tool.name in seen:
                raise ValueError(f"duplicate tool {tool.name!r} on server {self.name!r}")
            seen.add(tool.name)


@dataclass(frozen=True)
class ExecutionConfig:
    """Global execution defaults and resource budgets."""

    default_timeout_s: float = 15.0
    default_max_retries: int = 2
    retry_base_delay_s: float = 0.05
    retry_max_delay_s: float = 2.0
    max_parallelism: int = 8
    # continuation budgets
    max_iterations: int = 8
    token_budget: int = 200_000
    cost_budget_usd: float = 1.0
    empty_observation_limit: int = 2

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExecutionConfig":
        known = {f: data[f] for f in cls.__dataclass_fields__ if f in data}  # type: ignore[attr-defined]
        return cls(**known)


@dataclass(frozen=True)
class LayerConfig:
    """Top-level configuration aggregate for the layer."""

    servers: tuple[ServerConfig, ...]
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LayerConfig":
        cfg = cls(
            servers=tuple(ServerConfig.from_dict(s) for s in data.get("servers", [])),
            execution=ExecutionConfig.from_dict(data.get("execution", {})),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        seen: set[str] = set()
        for server in self.servers:
            if server.name in seen:
                raise ValueError(f"duplicate server name {server.name!r}")
            seen.add(server.name)
            server.validate()

    def iter_tools(self):
        """Yield (server, tool) pairs for every enabled server."""
        for server in self.servers:
            if not server.enabled:
                continue
            for tool in server.tools:
                yield server, tool


def default_config() -> LayerConfig:
    """
    The six MCP servers defined in the architecture spec (Agentic RAG, §5):
    Filesystem, Vector DB (HNSW), Employee DB, HRIS/Calendar, Web Search,
    Python exec. Tool names + argument schemas mirror the document's
    JSON-Schema fragments. Each tool is bound to the in-process HR backends
    through the ``in_memory`` transport so the demo + tests are offline and
    reproducible.

    Authorities encode the spec's per-source trust weighting (§7.1): the signed
    policy corpus (100) outranks the employee DB (90) / Python (90) / HRIS (80)
    / filesystem (40) / open web (10). Swapping any ``transport`` block to
    ``streamable_http`` / ``sse`` / ``stdio`` turns it into a real network MCP
    client with no executor changes (§6 hot-swap).
    """
    return LayerConfig.from_dict(
        {
            "execution": {
                "default_timeout_s": 10.0,
                "default_max_retries": 2,
                "max_parallelism": 8,
                "max_iterations": 8,
            },
            "servers": [
                # 5.1 Filesystem MCP — sandboxed read of the policy doc root.
                {
                    "name": "filesystem",
                    "transport": {"kind": "in_memory", "backend": "hr"},
                    "tools": [
                        {"name": "list_files", "source": "filesystem", "authority": 40,
                         "description": "List files under the whitelisted doc root.",
                         "params": []},
                        {"name": "read_file", "source": "filesystem", "authority": 40,
                         "description": "Read a file under the doc root (path-traversal hardened).",
                         "params": [
                             {"name": "path", "type": "string"},
                             {"name": "max_bytes", "type": "integer", "required": False},
                         ]},
                        {"name": "search_files", "source": "filesystem", "authority": 40,
                         "description": "Filename/content search under the doc root.",
                         "params": [{"name": "query", "type": "string"}]},
                    ],
                },
                # 5.2 Vector DB MCP (HNSW) — semantic retrieval, per-query efSearch.
                {
                    "name": "vector_db",
                    "transport": {"kind": "in_memory", "backend": "hr"},
                    "tools": [
                        {"name": "vector_search", "source": "signed_policy", "authority": 100,
                         "description": "HNSW semantic search with efSearch + metadata filter.",
                         "params": [
                             {"name": "query", "type": "string"},
                             {"name": "k", "type": "integer", "required": False},
                             {"name": "ef", "type": "integer", "required": False},
                             {"name": "filter", "type": "object", "required": False},
                         ]},
                        {"name": "get_by_id", "source": "signed_policy", "authority": 100,
                         "description": "Fetch a single indexed chunk by id.",
                         "params": [{"name": "id", "type": "string"}]},
                    ],
                },
                # 5.3 Employee DB MCP — personalization (session-bound identity).
                {
                    "name": "employee_db",
                    "transport": {"kind": "in_memory", "backend": "hr"},
                    "tools": [
                        {"name": "get_my_profile", "source": "employee_db", "authority": 90,
                         "description": "Caller's HR profile (id bound from session).",
                         "params": []},
                        {"name": "get_leave_balance", "source": "employee_db", "authority": 90,
                         "description": "Caller's leave balance (id bound from session).",
                         "params": [
                             {"name": "leave_type", "type": "string", "required": False},
                             {"name": "as_of", "type": "string", "required": False},
                         ]},
                        {"name": "check_eligibility", "source": "employee_db", "authority": 90,
                         "description": "Eligibility check for a benefit (id bound from session).",
                         "params": [{"name": "kind", "type": "string", "required": False}]},
                    ],
                },
                # 5.4 HRIS / Calendar MCP — action server (write = HITL-gated).
                {
                    "name": "hris_calendar",
                    "transport": {"kind": "in_memory", "backend": "hr"},
                    "tools": [
                        {"name": "check_calendar", "source": "hris", "authority": 80,
                         "description": "Read team-calendar conflicts for a date range.",
                         "params": [
                             {"name": "start_date", "type": "string"},
                             {"name": "end_date", "type": "string"},
                         ]},
                        {"name": "submit_leave_request", "source": "hris", "authority": 80,
                         "description": "Prepare a leave-request DRAFT (commits only after HITL).",
                         "params": [
                             {"name": "leave_type", "type": "string"},
                             {"name": "start_date", "type": "string"},
                             {"name": "end_date", "type": "string"},
                             {"name": "reason", "type": "string", "required": False},
                         ]},
                    ],
                },
                # 5.5 Web Search MCP — outside-corpus / recency (highest risk).
                {
                    "name": "web_search",
                    "transport": {"kind": "in_memory", "backend": "hr"},
                    "tools": [
                        {"name": "web_search", "source": "web_search", "authority": 10,
                         "description": "Allow-listed open-web search (untrusted).",
                         "params": [
                             {"name": "query", "type": "string"},
                             {"name": "max_results", "type": "integer", "required": False},
                             {"name": "recency_days", "type": "integer", "required": False},
                         ]},
                        {"name": "fetch_url", "source": "web_search", "authority": 10,
                         "description": "Fetch an allow-listed URL, stripped to text (untrusted).",
                         "params": [{"name": "url", "type": "string"}]},
                    ],
                },
                # 5.6 Python execution MCP — deterministic sandboxed compute.
                {
                    "name": "python_exec",
                    "transport": {"kind": "in_memory", "backend": "hr"},
                    "tools": [
                        {"name": "run_python", "source": "run_python", "authority": 90,
                         "description": "Execute sandboxed Python (no net, resource caps).",
                         "params": [
                             {"name": "code", "type": "string"},
                             {"name": "timeout_s", "type": "integer", "required": False},
                         ]},
                    ],
                },
            ],
        }
    )


__all__ = [
    "TransportKind",
    "ParamType",
    "ParamSpec",
    "ToolSpec",
    "TransportConfig",
    "ServerConfig",
    "ExecutionConfig",
    "LayerConfig",
    "default_config",
]
