"""
Citation builder — merges admissible evidence into de-duplicated citations.

PURPOSE
-------
Every factual claim in the final answer must be traceable back to evidence.
This module turns the admissible ``NormalizedEvidence`` set into a compact
list of ``Citation`` objects: multiple evidence items from the same
source/doc/url collapse into one citation that preserves all contributing
evidence ids (no metadata is lost, just presentation-deduplicated).

RESPONSIBILITY
--------------
* build one ``Citation`` per distinct dedupe-key
* merge duplicates, keeping the highest-authority server/tool label
* cap the number of citations per ``CitationPolicy.max_citations``

INPUTS / OUTPUTS
----------------
Input : ``list[NormalizedEvidence]`` (already filtered to admissible by the
        validator) + ``CitationPolicy``.
Output: ``tuple[Citation, ...]``, ordered by descending authority.
"""
from __future__ import annotations

from typing import Any

from .config import CitationPolicy
from .evidence_bridge import NormalizedEvidence
from .response import Citation


class CitationBuilder:
    """Stateless. Pure function of (evidence, policy)."""

    def build(
        self, evidence: list[NormalizedEvidence], policy: CitationPolicy
    ) -> tuple[Citation, ...]:
        groups: dict[tuple[Any, ...], list[NormalizedEvidence]] = {}
        for e in evidence:
            key = self._dedupe_key(e, policy)
            groups.setdefault(key, []).append(e)

        citations: list[Citation] = []
        for items in groups.values():
            items_sorted = sorted(items, key=lambda i: i.authority, reverse=True)
            best = items_sorted[0]
            citations.append(Citation(
                source=best.source,
                tool=best.tool,
                server=best.server or None,
                doc=best.citation.get("doc"),
                url=best.citation.get("url"),
                ref_id=best.citation.get("id"),
                authority=best.authority,
                evidence_ids=tuple(i.id for i in items_sorted),
            ))

        citations.sort(key=lambda c: c.authority, reverse=True)
        return tuple(citations[: policy.max_citations])

    @staticmethod
    def _dedupe_key(e: NormalizedEvidence, policy: CitationPolicy) -> tuple[Any, ...]:
        if not policy.merge_duplicate_sources:
            return (e.id,)
        values = []
        for k in policy.dedupe_keys:
            if k == "source":
                values.append(e.source)
            elif k == "id":
                values.append(e.citation.get("id"))
            else:
                values.append(e.citation.get(k))
        return tuple(values)


__all__ = ["CitationBuilder"]
