"""
Execution metrics and provenance value objects.

PURPOSE
-------
Give every tool execution a precise, immutable record of *how it ran* (latency,
attempts, status) and *where its data came from* (provenance). These objects are
embedded into every Evidence instance and into the structured logs, so the layer
is observable end-to-end without leaking secrets.

RESPONSIBILITY
--------------
* ``ExecutionMetrics`` — timing, attempt count, status, byte size, token/cost
  estimates for one tool call.
* ``Provenance`` — the audit trail of a single observation: server, tool,
  transport, source label, trust authority, request id and timestamp.

INPUTS / OUTPUTS
----------------
Constructed by the ActionExecutor (metrics) and the ObservationProcessor
(provenance is finalised when DATA is sealed). Consumed by Evidence, the logger,
and the continuation checker (which reads metrics to enforce budgets).

FUTURE EXTENSIBILITY
--------------------
Add fields (e.g. ``worker_id`` for distributed execution, ``cache_hit``) without
breaking callers — every consumer reads fields by name.
"""
from __future__ import annotations

import enum
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any


class ExecutionStatus(str, enum.Enum):
    """Terminal status of a single tool execution."""

    SUCCESS = "success"
    EMPTY = "empty"                 # call succeeded but returned no content
    TIMEOUT = "timeout"
    TOOL_ERROR = "tool_error"       # server returned an error payload
    TRANSPORT_ERROR = "transport_error"
    INVALID_REQUEST = "invalid_request"  # failed validation before dispatch
    MALFORMED_RESPONSE = "malformed_response"
    RETRY_EXHAUSTED = "retry_exhausted"

    @property
    def ok(self) -> bool:
        return self in (ExecutionStatus.SUCCESS, ExecutionStatus.EMPTY)


class TrustLevel(str, enum.Enum):
    """
    Coarse trust classification. Per the architecture, only COMMAND is
    executable; every tool observation is DATA.
    """

    COMMAND = "command"   # system prompt + authenticated user query only
    DATA = "data"         # everything returned by a tool
    QUARANTINED = "quarantined"  # DATA that contained injection-like content


@dataclass(frozen=True)
class ExecutionMetrics:
    """Immutable timing/outcome record for one tool execution."""

    tool: str
    server: str
    status: ExecutionStatus
    latency_ms: float
    attempts: int
    started_at: float
    finished_at: float
    observation_bytes: int = 0
    approx_tokens: int = 0
    approx_cost_usd: float = 0.0

    @classmethod
    def start(cls) -> float:
        """Monotonic clock reading for latency measurement."""
        return time.perf_counter()

    def to_log(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d


@dataclass(frozen=True)
class Provenance:
    """Immutable audit trail describing where one observation originated."""

    request_id: str
    server: str
    tool: str
    transport: str
    source: str
    authority: int
    timestamp: float = field(default_factory=time.time)

    @staticmethod
    def new_request_id() -> str:
        return uuid.uuid4().hex

    def to_log(self) -> dict[str, Any]:
        return asdict(self)


def estimate_tokens(text: str) -> int:
    """Cheap, dependency-free token estimate (~4 chars/token)."""
    return max(0, (len(text) + 3) // 4)


def estimate_cost_usd(tokens: int, per_1k: float = 0.0) -> float:
    """Cost estimate hook; defaults to zero for offline/local execution."""
    return (tokens / 1000.0) * per_1k


__all__ = [
    "ExecutionStatus",
    "TrustLevel",
    "ExecutionMetrics",
    "Provenance",
    "estimate_tokens",
    "estimate_cost_usd",
]
