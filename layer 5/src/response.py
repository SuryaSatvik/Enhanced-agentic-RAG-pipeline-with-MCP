"""
The final structured response object — the only thing this layer returns.

PURPOSE
-------
Give the caller (UI, API handler, another service) one well-defined,
serialisable object that answers "what can we safely tell the user?" without
exposing internal reasoning, planning, or raw tool payloads.

RESPONSIBILITY
--------------
Hold: final answer text, supporting evidence references, citations,
confidence + rationale, sources used, memory-update record, execution
summary, errors, warnings, and completion status.

INTERACTION WITH OTHER LAYERS
------------------------------
Built exclusively by ``nodes.finalize_node``. ``to_dict``/``to_public_dict``
are the only serialisation paths — ``to_public_dict`` is what should ever
reach a user-facing surface (it omits anything that could leak internal
state).
"""
from __future__ import annotations

import enum
from dataclasses import asdict, dataclass, field
from typing import Any


class CompletionStatus(str, enum.Enum):
    """Terminal status of the response-generation pipeline."""

    COMPLETE = "complete"                      # fully evidenced, no conflicts
    PARTIAL = "partial"                         # some evidence missing/failed
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    BLOCKED = "blocked"                         # egress guard intervened
    ERROR = "error"                             # a node degraded on exception


@dataclass(frozen=True)
class Citation:
    """A single, de-duplicated, provenance-preserving citation."""

    source: str
    tool: str | None = None
    server: str | None = None
    doc: str | None = None
    url: str | None = None
    ref_id: str | None = None
    authority: int = 0
    evidence_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExecutionSummary:
    """Production-quality observability record for one turn."""

    duration_ms: float = 0.0
    nodes_executed: tuple[str, ...] = ()
    tools_executed: tuple[str, ...] = ()
    iterations: int = 0
    tokens_used: int = 0
    cost_used: float = 0.0
    failures: tuple[str, ...] = ()
    retries: int = 0
    retrieval_hits: int = 0
    retrieval_misses: int = 0
    citation_count: int = 0
    confidence: float = 0.0
    termination_reason: str = ""
    memory_operations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FinalResponse:
    """The single object this layer produces. Immutable once built."""

    answer: str
    citations: tuple[Citation, ...]
    confidence: float
    confidence_rationale: dict[str, Any]
    sources_used: tuple[str, ...]
    supporting_evidence_ids: tuple[str, ...]
    memory_updates: tuple[dict[str, Any], ...]
    execution_summary: ExecutionSummary
    completion_status: CompletionStatus
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Full internal representation (safe to log; contains no raw tool
        payloads or secrets, but includes evidence ids/provenance)."""
        return {
            "answer": self.answer,
            "citations": [c.to_dict() for c in self.citations],
            "confidence": self.confidence,
            "confidence_rationale": self.confidence_rationale,
            "sources_used": list(self.sources_used),
            "supporting_evidence_ids": list(self.supporting_evidence_ids),
            "memory_updates": list(self.memory_updates),
            "execution_summary": self.execution_summary.to_dict(),
            "completion_status": self.completion_status.value,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    def to_public_dict(self) -> dict[str, Any]:
        """Minimal, user-facing view — the only form that should ever be
        rendered directly to an end user or external API response."""
        return {
            "answer": self.answer,
            "citations": [
                {k: v for k, v in c.to_dict().items() if k != "evidence_ids"}
                for c in self.citations
            ],
            "confidence": self.confidence,
            "completion_status": self.completion_status.value,
            "warnings": list(self.warnings),
        }


__all__ = ["CompletionStatus", "Citation", "ExecutionSummary", "FinalResponse"]
