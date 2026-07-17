from __future__ import annotations

from src.config import SynthesisPolicy
from src.evidence_bridge import EvidenceBridge
from src.synthesizer import GenericFallbackStrategy, ResponseSynthesizer
from src.validators import EvidenceValidator


def _report(items, plan=None):
    normalized, rejected = EvidenceBridge().normalize(items)
    return EvidenceValidator().validate(normalized, plan or [], rejected)


def test_no_evidence_states_uncertainty():
    report = _report([])
    result = GenericFallbackStrategy().synthesize(report, {}, SynthesisPolicy())
    assert "enough verified evidence" in result.answer
    assert "no_admissible_evidence" in result.warnings


def test_quarantined_only_explains_exclusion(evidence_factory):
    ev = evidence_factory(trust_level="quarantined")
    report = _report([ev])
    result = GenericFallbackStrategy().synthesize(report, {}, SynthesisPolicy())
    assert "prompt injection" in result.answer
    assert "quarantined_evidence_only" in result.warnings


def test_answers_only_from_admissible_content(evidence_factory):
    ev = evidence_factory(sanitized_content="Balance is 12 days", citation={"step": "a"})
    report = _report([ev])
    result = GenericFallbackStrategy().synthesize(report, {}, SynthesisPolicy())
    assert "Balance is 12 days" in result.answer
    assert result.claim_evidence_map  # every claim traceable to an evidence id


def test_conflict_language_present(evidence_factory):
    ev1 = evidence_factory(citation={"step": "a"}, sanitized_content="12 days", source="s1")
    ev2 = evidence_factory(citation={"step": "a"}, sanitized_content="20 days", source="s2")
    report = _report([ev1, ev2], plan=[{"id": "a"}])
    result = GenericFallbackStrategy().synthesize(report, {}, SynthesisPolicy())
    assert "disagree" in result.answer
    assert "conflicting_evidence_present" in result.warnings


def test_missing_plan_steps_noted(evidence_factory):
    ev = evidence_factory(citation={"step": "a"})
    report = _report([ev], plan=[{"id": "a"}, {"id": "b"}])
    result = GenericFallbackStrategy().synthesize(report, {}, SynthesisPolicy())
    assert "b" in result.answer
    assert "incomplete_plan_coverage" in result.warnings


def test_dispatcher_uses_registered_strategy_for_intent(evidence_factory):
    class AlwaysSame:
        def synthesize(self, report, session, policy):
            from src.synthesizer import SynthesisResult
            return SynthesisResult(answer="custom", claim_evidence_map={})

    synth = ResponseSynthesizer(strategies={"my_intent": AlwaysSame()})
    report = _report([])
    result = synth.synthesize("my_intent", report, {}, SynthesisPolicy())
    assert result.answer == "custom"


def test_dispatcher_falls_back_for_unknown_intent(evidence_factory):
    ev = evidence_factory(sanitized_content="fact", citation={"step": "a"})
    report = _report([ev])
    synth = ResponseSynthesizer()
    result = synth.synthesize("totally_unknown_intent", report, {}, SynthesisPolicy())
    assert "fact" in result.answer


def test_answer_truncated_when_too_long(evidence_factory):
    long_text = "x" * 50
    ev = evidence_factory(sanitized_content=long_text, citation={"step": "a"})
    report = _report([ev])
    policy = SynthesisPolicy(max_answer_chars=10)
    result = GenericFallbackStrategy().synthesize(report, {}, policy)
    assert len(result.answer) <= 10
    assert "answer_truncated" in result.warnings
