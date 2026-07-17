from __future__ import annotations

from src.citations import CitationBuilder
from src.config import CitationPolicy
from src.evidence_bridge import EvidenceBridge


def _normalized(items):
    normalized, _ = EvidenceBridge().normalize(items)
    return normalized


def test_merges_duplicate_sources(evidence_factory):
    ev1 = evidence_factory(source="policy-doc", citation={"doc": "Policy_2026.pdf"})
    ev2 = evidence_factory(source="policy-doc", citation={"doc": "Policy_2026.pdf"})
    normalized = _normalized([ev1, ev2])
    citations = CitationBuilder().build(normalized, CitationPolicy())
    assert len(citations) == 1
    assert set(citations[0].evidence_ids) == {ev1.id, ev2.id}


def test_distinct_sources_produce_distinct_citations(evidence_factory):
    ev1 = evidence_factory(source="policy-doc", citation={"doc": "A.pdf"})
    ev2 = evidence_factory(source="policy-doc", citation={"doc": "B.pdf"})
    normalized = _normalized([ev1, ev2])
    citations = CitationBuilder().build(normalized, CitationPolicy())
    assert len(citations) == 2


def test_empty_evidence_produces_no_citations():
    citations = CitationBuilder().build([], CitationPolicy())
    assert citations == ()


def test_max_citations_cap(evidence_factory):
    items = [evidence_factory(source=f"src-{i}") for i in range(5)]
    normalized = _normalized(items)
    policy = CitationPolicy(max_citations=2)
    citations = CitationBuilder().build(normalized, policy)
    assert len(citations) == 2


def test_ordered_by_authority_descending(evidence_factory):
    from tests.conftest import FakeProvenance

    low = evidence_factory(source="low", provenance=FakeProvenance(authority=10))
    high = evidence_factory(source="high", provenance=FakeProvenance(authority=99))
    normalized = _normalized([low, high])
    citations = CitationBuilder().build(normalized, CitationPolicy())
    assert citations[0].source == "high"
