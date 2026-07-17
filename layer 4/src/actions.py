"""
Structured action request/response value objects.

PURPOSE
-------
Define the immutable contracts that cross the boundary *into* the executor
(``ActionRequest`` — what the Reasoning layer decided) and *out* of the
transport (``RawToolResult`` — what a server returned), plus the executor's
structured ``ActionOutcome``. The golden rule of this layer is that *no raw
exception or raw server payload reaches Claude* — everything becomes one of
these typed objects.

RESPONSIBILITY
--------------
* ``ActionRequest``  — a single tool invocation extracted from
  ``state['next_actions']`` (tool name + arguments + correlation id).
* ``RawToolResult``  — normalised transport output (content items + error flag).
* ``ActionOutcome``  — the executor's verdict for one request: status, raw
  result (if any), error message (sanitised), metrics, provenance.

INPUTS / OUTPUTS
----------------
``ActionRequest`` is built by ``nodes.action_node`` from reasoning output.
``ActionOutcome`` is produced by ``executor.ActionExecutor`` and consumed by the
``observation.ObservationProcessor`` which turns it into Evidence.

INTERACTION WITH OTHER LAYERS
-----------------------------
The Reasoning layer (Layer 3) decides *what* actions to run and emits
``next_actions``; this layer never authors an ActionRequest's intent — it only
executes the ones handed to it.

FUTURE EXTENSIBILITY
--------------------
``ActionRequest`` carries an open ``metadata`` dict so the reasoning layer can
attach hints (e.g. priority, cache key) without changing the executor signature.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from .metrics import ExecutionMetrics, ExecutionStatus, Provenance


@dataclass(frozen=True)
class ActionRequest:
    """One independent tool invocation decided by the reasoning layer."""

    tool: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    call_id: str = ""
    # optional link back to the plan step this action serves (provenance only)
    step: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "ActionRequest":
        """
        Build from a loosely-typed dict as emitted by the reasoning layer.
        Accepts both ``arguments`` and the common alias ``args``.
        """
        tool = data.get("tool") or data.get("name")
        if not tool:
            raise ValueError("action is missing a 'tool' field")
        return cls(
            tool=str(tool),
            arguments=dict(data.get("arguments", data.get("args", {})) or {}),
            call_id=str(data.get("call_id", "")),
            step=data.get("step"),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class ResultItem:
    """
    One document/record inside a tool result. A single tool call (e.g. a vector
    search) may return many items of *differing* source authority; keeping them
    separate preserves per-document provenance so Layer 3's reconciliation can
    rank them. ``source``/``authority`` override the ToolSpec defaults when the
    server attributes an item to a specific origin.
    """

    text: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    source: str | None = None
    authority: int | None = None


@dataclass(frozen=True)
class RawToolResult:
    """
    Normalised transport-level result (mirrors the MCP ``tools/call`` shape).
    ``items`` is the list of returned documents/records; ``is_error`` marks a
    server-reported failure.
    """

    items: tuple[ResultItem, ...] = ()
    is_error: bool = False
    raw_meta: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def of_text(cls, text: str, **kw: Any) -> "RawToolResult":
        """Convenience for single-item text results."""
        return cls(items=(ResultItem(text=text, metadata=dict(kw)),))

    @property
    def text(self) -> str:
        return "\n".join(i.text for i in self.items)

    @property
    def is_empty(self) -> bool:
        return not any(i.text.strip() for i in self.items)


@dataclass(frozen=True)
class ActionOutcome:
    """
    The executor's structured verdict for a single ActionRequest. Always
    well-formed regardless of how the underlying call went — failures are
    represented as data, never raised.
    """

    request: ActionRequest
    status: ExecutionStatus
    metrics: ExecutionMetrics
    provenance: Provenance
    result: RawToolResult | None = None
    error: str | None = None   # human-readable, secret-free failure summary

    @property
    def succeeded(self) -> bool:
        return self.status.ok and self.result is not None

    def to_log(self) -> dict[str, Any]:
        return {
            "tool": self.request.tool,
            "call_id": self.request.call_id,
            "status": self.status.value,
            "error": self.error,
            "metrics": self.metrics.to_log(),
            "provenance": self.provenance.to_log(),
        }


__all__ = ["ActionRequest", "ResultItem", "RawToolResult", "ActionOutcome"]
