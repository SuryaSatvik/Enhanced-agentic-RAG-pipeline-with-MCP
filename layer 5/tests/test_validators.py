from __future__ import annotations

from src.evidence_bridge import EvidenceBridge
from src.validators import EvidenceValidator


def _normalized(evidence_factory, items):
    normalized, rejected = EvidenceBridge().normalize(items)
    return normalized, rejected


def test_no_plan_sufficient_with_any_admissible_evidence(evidence_factory):
    ev = evidence_factory(citation={"step": None})
    normalized, rejected = _normalized(evidence_factory, [ev])
    report = EvidenceValidator().validate(normalized, plan=[], rejected=rejected)
    assert report.sufficient
    assert not report.is_empty


def test_no_evidence_is_insufficient():
    report = EvidenceValidator().validate([], plan=[{"id": "balance"}], rejected=[])
    assert not report.sufficient
    assert report.is_empty
    assert report.missing_steps == ("balance",)


def test_plan_fully_covered(evidence_factory):
    ev1 = evidence_factory(citation={"step": "balance"})
    ev2 = evidence_factory(citation={"step": "policy"})
    normalized, _ = _normalized(evidence_factory, [ev1, ev2])
    plan = [{"id": "balance"}, {"id": "policy"}]
    report = EvidenceValidator().validate(normalized, plan=plan, rejected=[])
    assert report.sufficient
    assert set(report.covered_steps) == {"balance", "policy"}
    assert report.missing_steps == ()


def test_plan_partially_covered(evidence_factory):
    ev1 = evidence_factory(citation={"step": "balance"})
    normalized, _ = _normalized(evidence_factory, [ev1])
    plan = [{"id": "balance"}, {"id": "policy"}]
    report = EvidenceValidator().validate(normalized, plan=plan, rejected=[])
    assert not report.sufficient
    assert report.missing_steps == ("policy",)


def test_conflict_detection(evidence_factory):
    ev1 = evidence_factory(citation={"step": "balance"}, sanitized_content="12 days left")
    ev2 = evidence_factory(citation={"step": "balance"}, sanitized_content="20 days left",
                           source="other-source")
    normalized, _ = _normalized(evidence_factory, [ev1, ev2])
    report = EvidenceValidator().validate(normalized, plan=[{"id": "balance"}], rejected=[])
    assert report.has_conflicts
    assert report.conflicts[0].key == "balance"


def test_identical_content_is_not_a_conflict(evidence_factory):
    ev1 = evidence_factory(citation={"step": "balance"}, sanitized_content="12 days left")
    ev2 = evidence_factory(citation={"step": "balance"}, sanitized_content="12   days left  ",
                           source="other-source")
    normalized, _ = _normalized(evidence_factory, [ev1, ev2])
    report = EvidenceValidator().validate(normalized, plan=[{"id": "balance"}], rejected=[])
    assert not report.has_conflicts


def test_quarantined_evidence_excluded_from_admissible(evidence_factory):
    ev = evidence_factory(trust_level="quarantined", citation={"step": "balance"})
    normalized, _ = _normalized(evidence_factory, [ev])
    report = EvidenceValidator().validate(normalized, plan=[{"id": "balance"}], rejected=[])
    assert report.is_empty
    assert report.quarantined_count == 1


def test_zero_confidence_evidence_excluded_from_admissible(evidence_factory):
    ev = evidence_factory(confidence=0.0, citation={"step": "balance"})
    normalized, _ = _normalized(evidence_factory, [ev])
    report = EvidenceValidator().validate(normalized, plan=[{"id": "balance"}], rejected=[])
    assert report.is_empty
