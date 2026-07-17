"""
Evidence validation — sufficiency, provenance, and conflict checks.

PURPOSE
-------
Before any answer text is produced, decide *whether we are allowed to answer
at all*, and if so, with what caveats. This is the structural gate that makes
hallucination impossible-by-construction downstream: the synthesizer only
ever sees the ``ValidationReport`` + admissible evidence, never raw/rejected
evidence.

RESPONSIBILITY
--------------
* sufficiency: is there at least one admissible evidence item per required
  plan step (or, with no plan, at least one admissible item overall)?
* provenance verification: every admissible item must carry a resolvable
  source/tool/server triple (already partially enforced by EvidenceBridge;
  this pass checks the *plan-relevant* subset).
* conflict detection: group admissible evidence by citation key and flag
  groups whose sanitized content disagrees.
* malformed-evidence bookkeeping: surface bridge rejections as warnings.

INPUTS / OUTPUTS
----------------
Input : ``list[NormalizedEvidence]`` + the plan (``list[dict]``) + bridge
        rejections.
Output: a single immutable ``ValidationReport``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .evidence_bridge import NormalizedEvidence


@dataclass(frozen=True)
class ConflictGroup:
    """Two or more admissible evidence items disagreeing on the same claim."""

    key: str
    evidence_ids: tuple[str, ...]
    contents: tuple[str, ...]
    sources: tuple[str, ...]


@dataclass(frozen=True)
class ValidationReport:
    """The structural gate output — everything downstream reads this, not
    raw evidence, to decide what may be claimed."""

    sufficient: bool
    covered_steps: tuple[Any, ...]
    missing_steps: tuple[Any, ...]
    conflicts: tuple[ConflictGroup, ...]
    provenance_ok: bool
    quarantined_count: int
    admissible: tuple[NormalizedEvidence, ...]
    rejected: tuple[dict[str, Any], ...]

    @property
    def has_conflicts(self) -> bool:
        return len(self.conflicts) > 0

    @property
    def is_empty(self) -> bool:
        return len(self.admissible) == 0


class EvidenceValidator:
    """Stateless validator. Pure function of (evidence, plan, rejections)."""

    def validate(
        self,
        evidence: list[NormalizedEvidence],
        plan: list[dict] | None,
        rejected: list[dict[str, Any]] | None = None,
    ) -> ValidationReport:
        plan = plan or []
        rejected = rejected or []

        admissible = [e for e in evidence if e.is_admissible]
        quarantined_count = sum(1 for e in evidence if e.is_quarantined)

        covered = {e.step for e in admissible if e.step is not None}
        required = {s.get("id") for s in plan if s.get("id") is not None}
        missing = tuple(sorted(required - covered, key=str))

        if plan:
            sufficient = not missing
        else:
            sufficient = len(admissible) > 0

        provenance_ok = all(e.source and e.tool for e in admissible)

        conflicts = self._detect_conflicts(admissible)

        return ValidationReport(
            sufficient=sufficient,
            covered_steps=tuple(sorted(covered, key=str)),
            missing_steps=missing,
            conflicts=conflicts,
            provenance_ok=provenance_ok,
            quarantined_count=quarantined_count,
            admissible=tuple(admissible),
            rejected=tuple(rejected),
        )

    # --- internals -----------------------------------------------------------
    @staticmethod
    def _detect_conflicts(admissible: list[NormalizedEvidence]) -> tuple[ConflictGroup, ...]:
        """Flag a genuine contradiction, not ordinary multi-passage retrieval.

        A single semantic search legitimately returns several *different*
        passages from the *same* signed document; that is corroboration /
        breadth, not disagreement, and must not surface a "the sources
        disagree" caveat to the user. We therefore only treat a step as
        conflicting when it draws on **two or more distinct sources** whose
        content differs — e.g. the signed policy corpus says one thing and an
        untrusted web result says another. Same-source multiplicity is
        collapsed by the synthesizer instead.
        """
        groups: dict[Any, list[NormalizedEvidence]] = {}
        for e in admissible:
            key = e.step if e.step is not None else f"tool:{e.tool}"
            groups.setdefault(key, []).append(e)

        conflicts: list[ConflictGroup] = []
        for key, items in groups.items():
            distinct_sources = {i.source for i in items}
            if len(distinct_sources) < 2:
                continue  # one document returning many passages is not a conflict
            distinct = {_normalize_for_compare(i.sanitized_content) for i in items}
            if len(distinct) > 1:
                conflicts.append(ConflictGroup(
                    key=str(key),
                    evidence_ids=tuple(i.id for i in items),
                    contents=tuple(i.sanitized_content for i in items),
                    sources=tuple(i.source for i in items),
                ))
        return tuple(conflicts)


def _normalize_for_compare(text: str) -> str:
    return " ".join(text.split()).strip().lower()


__all__ = ["ConflictGroup", "ValidationReport", "EvidenceValidator"]
