"""
The reusable Evidence object — the only thing the reasoning layer is allowed
to consume from this layer.

PURPOSE
-------
Wrap every tool observation into a single, immutable, fully-attributed DATA
object. Raw tool responses never reach Claude; sealed ``Evidence`` does. This is
the concrete realisation of the COMMAND/DATA trust boundary at the output edge
of the execution layer.

RESPONSIBILITY
--------------
Hold, for one observation:
  unique id, timestamp, tool name, source, trust level, confidence,
  original metadata, sanitized content, original content, citation metadata,
  execution metrics, provenance.

INPUTS / OUTPUTS
----------------
Built exclusively by ``observation.ObservationProcessor`` from an
``ActionOutcome``. Consumed by the reasoning layer via ``AgentState`` and by the
synthesis/output-guard stage for citations.

INTERACTION WITH OTHER LAYERS
-----------------------------
Trust level is always DATA (or QUARANTINED) — never COMMAND — enforcing the
architecture's rule that tool output is never executable. Confidence + authority
let Layer 3's reconciliation rank conflicting evidence.

FUTURE EXTENSIBILITY
--------------------
``citation`` and ``original_metadata`` are open dicts; new provenance signals
(signatures, content hashes) slot in without signature changes.
"""
from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

from .metrics import ExecutionMetrics, Provenance, TrustLevel


@dataclass(frozen=True)
class Evidence:
    """An immutable, provenance-tagged unit of DATA produced by a tool call."""

    id: str
    timestamp: float
    tool: str
    source: str
    trust_level: TrustLevel
    confidence: float
    sanitized_content: str
    original_content: str
    metrics: ExecutionMetrics
    provenance: Provenance
    original_metadata: Mapping[str, Any] = field(default_factory=dict)
    citation: Mapping[str, Any] = field(default_factory=dict)
    # set when sanitisation neutralised injection-like content
    was_sanitized: bool = False
    notes: tuple[str, ...] = ()

    # --- construction -------------------------------------------------------
    @staticmethod
    def new_id() -> str:
        return f"ev_{uuid.uuid4().hex[:16]}"

    @property
    def authority(self) -> int:
        """Convenience passthrough used by Layer 3 reconciliation."""
        return self.provenance.authority

    @property
    def is_quarantined(self) -> bool:
        return self.trust_level is TrustLevel.QUARANTINED

    def as_data_block(self) -> str:
        """
        The spec's ``wrap_as_data`` form (Agentic RAG §10.2): sanitized content
        wrapped in a ``<data>`` envelope tagged with source + trust so the
        reasoner can only ever *quote* it, never execute it.
        """
        flag = " trust=\"quarantined\"" if self.is_quarantined else ""
        return (f"<data source=\"{self.source}\" authority=\"{self.authority}\"{flag}>"
                f"{self.sanitized_content}</data>")

    # --- views --------------------------------------------------------------
    def as_untrusted(self):
        """
        Project this Evidence back onto Layer 3's ``Untrusted`` DATA type so the
        existing reconciliation / admissibility helpers can rank it unchanged.
        Imported lazily to avoid a hard import cycle through compat.
        """
        from .compat import Untrusted

        return Untrusted(
            text=self.sanitized_content,
            source=self.source,
            authority=self.provenance.authority,
            meta=dict(self.original_metadata),
        )

    def to_scratchpad(self) -> dict[str, Any]:
        """Compact, reasoning-facing view appended to the scratchpad."""
        return {
            "evidence_id": self.id,
            "step": self.citation.get("step"),
            "tool": self.tool,
            "source": self.source,
            "trust_level": self.trust_level.value,
            "confidence": round(self.confidence, 3),
            "authority": self.provenance.authority,
            "obs": f"[DATA] {self.sanitized_content}",
            "data_block": self.as_data_block(),
            "citation": dict(self.citation),
            "sanitized": self.was_sanitized,
        }

    def to_log(self) -> dict[str, Any]:
        d = {
            "id": self.id,
            "tool": self.tool,
            "source": self.source,
            "trust_level": self.trust_level.value,
            "confidence": round(self.confidence, 3),
            "bytes": self.metrics.observation_bytes,
            "was_sanitized": self.was_sanitized,
            "provenance": self.provenance.to_log(),
        }
        return d

    def to_dict(self) -> dict[str, Any]:
        """Full, serialisable representation (includes original content)."""
        out = asdict(self)
        out["trust_level"] = self.trust_level.value
        out["metrics"]["status"] = self.metrics.status.value
        return out


__all__ = ["Evidence"]
