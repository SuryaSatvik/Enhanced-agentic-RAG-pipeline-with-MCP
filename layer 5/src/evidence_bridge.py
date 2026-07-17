"""
Evidence bridge — the ONLY seam through which this layer touches Layer 4.

PURPOSE
-------
Layer 4 seals tool observations into ``Evidence`` objects (see
``layer 4/src/evidence.py``). This module reads that object (or any
structurally-equivalent object/dict — kept duck-typed on purpose so this layer
never hard-imports Layer 4's classes and can be unit-tested with plain
fixtures) and produces an internal, validated ``NormalizedEvidence`` value.

Malformed or structurally invalid entries are rejected here, not later —
nothing downstream should ever have to defend against a broken evidence
object.

RESPONSIBILITY
--------------
* accept a heterogeneous "Evidence-like" input (dataclass, namespace, or dict)
* validate required fields exist and have sane types
* normalize provenance (server/tool/source/authority) into a plain dict
* reject (with a reason) anything that fails structural validation
* never read ``original_content`` onward — only ``sanitized_content`` crosses
  this boundary, preserving the DATA/COMMAND trust boundary Layer 4 built

INPUTS / OUTPUTS
----------------
Input : ``state["evidence"]`` from a Layer-4-shaped ``AgentState`` (or any
        iterable of Evidence-like objects).
Output: ``(list[NormalizedEvidence], list[str] rejected_reasons)``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


def _get(obj: Any, name: str, default: Any = None) -> Any:
    """Read an attribute from a dataclass/namespace OR a key from a mapping."""
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _enum_value(value: Any) -> str:
    """Normalize an Enum or plain string into its string value."""
    return getattr(value, "value", value)


@dataclass(frozen=True)
class NormalizedEvidence:
    """The only evidence representation the rest of Layer 5 is allowed to see."""

    id: str
    tool: str
    source: str
    server: str
    trust_level: str            # "data" | "quarantined" | "command" (rejected if command)
    confidence: float
    authority: int
    sanitized_content: str
    citation: dict[str, Any]
    was_sanitized: bool
    notes: tuple[str, ...]

    @property
    def is_quarantined(self) -> bool:
        return self.trust_level == "quarantined"

    @property
    def is_admissible(self) -> bool:
        return not self.is_quarantined and self.confidence > 0.0

    @property
    def step(self) -> Any:
        return self.citation.get("step")


class EvidenceBridge:
    """Stateless adapter: Layer-4 Evidence-like objects -> NormalizedEvidence."""

    def normalize(
        self, raw_evidence: Any
    ) -> tuple[list[NormalizedEvidence], list[dict[str, Any]]]:
        """Returns (normalized, rejections). ``rejections`` entries are
        ``{"reason": str, "raw_id": Any}`` so validators/logging can surface
        them as warnings without ever re-deriving trust from rejected data."""
        normalized: list[NormalizedEvidence] = []
        rejections: list[dict[str, Any]] = []

        for item in raw_evidence or []:
            try:
                ne = self._normalize_one(item)
            except _RejectEvidence as exc:
                rejections.append({
                    "reason": exc.reason,
                    "raw_id": _get(item, "id", "<unknown>"),
                })
                continue
            if ne.trust_level == "command":
                # A COMMAND-trust "observation" is a structural impossibility
                # per the architecture's trust model — reject, never trust.
                rejections.append({
                    "reason": "command_trust_evidence_rejected",
                    "raw_id": ne.id,
                })
                continue
            normalized.append(ne)

        return normalized, rejections

    # --- internals -----------------------------------------------------------
    def _normalize_one(self, item: Any) -> NormalizedEvidence:
        eid = _get(item, "id")
        tool = _get(item, "tool")
        source = _get(item, "source")
        content = _get(item, "sanitized_content")

        if not eid or not isinstance(eid, str):
            raise _RejectEvidence("missing_or_invalid_id")
        if not tool or not isinstance(tool, str):
            raise _RejectEvidence("missing_or_invalid_tool")
        if not isinstance(source, str) or not source:
            raise _RejectEvidence("missing_or_invalid_source")
        if not isinstance(content, str):
            raise _RejectEvidence("missing_or_invalid_sanitized_content")

        confidence = _get(item, "confidence", 0.0)
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            raise _RejectEvidence("invalid_confidence")
        confidence = max(0.0, min(1.0, confidence))

        provenance = _get(item, "provenance")
        server = _get(provenance, "server", "") if provenance is not None else ""
        authority = _get(provenance, "authority", None)
        if authority is None:
            authority = _get(item, "authority", 0)
        try:
            authority = int(authority)
        except (TypeError, ValueError):
            authority = 0

        trust_level = _enum_value(_get(item, "trust_level", "data"))
        if trust_level not in ("data", "quarantined", "command"):
            raise _RejectEvidence("unrecognized_trust_level")

        citation = dict(_get(item, "citation", {}) or {})
        notes = tuple(_get(item, "notes", ()) or ())
        was_sanitized = bool(_get(item, "was_sanitized", False))

        return NormalizedEvidence(
            id=eid,
            tool=tool,
            source=source,
            server=str(server or ""),
            trust_level=trust_level,
            confidence=confidence,
            authority=authority,
            sanitized_content=content,
            citation=citation,
            was_sanitized=was_sanitized,
            notes=notes,
        )


class _RejectEvidence(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


__all__ = ["NormalizedEvidence", "EvidenceBridge"]
