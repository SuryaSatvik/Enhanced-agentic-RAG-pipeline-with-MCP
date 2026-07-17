from __future__ import annotations

from src.confidence import ConfidenceEstimator
from src.config import ConfidencePolicy
from src.evidence_bridge import EvidenceBridge
from src.validators import EvidenceValidator


def _report(items, plan=None):
    normalized, rejected = EvidenceBridge().normalize(items)
    return EvidenceValidator().validate(normalized, plan or [], rejected)


def test_zero_evidence_gives_zero_confidence():
    report = _report([])
    score, rationale = ConfidenceEstimator().estimate(report, ConfidencePolicy())
    assert score == 0.0
    assert rationale["reason"] == "no_admissible_evidence"


def test_full_coverage_high_confidence(evidence_factory):
    ev1 = evidence_factory(citation={"step": "a"}, confidence=0.9)
    ev2 = evidence_factory(citation={"step": "b"}, confidence=0.9)
    report = _report([ev1, ev2], plan=[{"id": "a"}, {"id": "b"}])
    score, rationale = ConfidenceEstimator().estimate(report, ConfidencePolicy())
    assert score > 0.7
    assert rationale["band"] == "high"


def test_partial_coverage_lower_than_full(evidence_factory):
    ev1 = evidence_factory(citation={"step": "a"}, confidence=0.9)
    full_report = _report([ev1, evidence_factory(citation={"step": "b"}, confidence=0.9)],
                          plan=[{"id": "a"}, {"id": "b"}])
    partial_report = _report([ev1], plan=[{"id": "a"}, {"id": "b"}])
    policy = ConfidencePolicy()
    full_score, _ = ConfidenceEstimator().estimate(full_report, policy)
    partial_score, _ = ConfidenceEstimator().estimate(partial_report, policy)
    assert partial_score < full_score


def test_conflict_penalizes_confidence(evidence_factory):
    ev1 = evidence_factory(citation={"step": "a"}, sanitized_content="X", confidence=0.9)
    ev2 = evidence_factory(citation={"step": "a"}, sanitized_content="Y", confidence=0.9,
                           source="other")
    conflicting = _report([ev1, ev2], plan=[{"id": "a"}])
    clean = _report([ev1], plan=[{"id": "a"}])
    policy = ConfidencePolicy()
    conflicting_score, _ = ConfidenceEstimator().estimate(conflicting, policy)
    clean_score, _ = ConfidenceEstimator().estimate(clean, policy)
    assert conflicting_score < clean_score


def test_score_bounded_between_zero_and_one(evidence_factory):
    ev = evidence_factory(citation={"step": "a"}, confidence=1.0)
    report = _report([ev], plan=[{"id": "a"}])
    score, _ = ConfidenceEstimator().estimate(report, ConfidencePolicy())
    assert 0.0 <= score <= 1.0
