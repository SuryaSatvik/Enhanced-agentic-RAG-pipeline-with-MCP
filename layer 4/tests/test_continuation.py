"""ContinuationChecker decision tests."""
from __future__ import annotations

from src.continuation import ContinuationChecker, GraphDecision
from src.evidence import Evidence
from src.metrics import ExecutionMetrics, ExecutionStatus, Provenance, TrustLevel


def _ev(step, *, status=ExecutionStatus.SUCCESS, quarantined=False, confidence=0.9):
    prov = Provenance(request_id="r", server="s", tool="t", transport="x",
                      source="employee_db", authority=90)
    m = ExecutionMetrics(tool="t", server="s", status=status, latency_ms=1,
                         attempts=1, started_at=0, finished_at=0, approx_tokens=10)
    return Evidence(
        id="e", timestamp=0.0, tool="t", source="employee_db",
        trust_level=TrustLevel.QUARANTINED if quarantined else TrustLevel.DATA,
        confidence=confidence, sanitized_content="x", original_content="x",
        metrics=m, provenance=prov, citation={"step": step})


def _state(**kw):
    base = dict(plan=[{"id": "a"}, {"id": "b"}], evidence=[], iteration=1,
                max_iterations=8, tokens_used=0, token_budget=1000,
                cost_used=0.0, cost_budget=1.0, empty_streak=0, fixtures={})
    base.update(kw)
    return base


def test_continue_when_plan_incomplete():
    d = ContinuationChecker().evaluate(_state(evidence=[_ev("a")]))
    assert d.decision is GraphDecision.CONTINUE


def test_stop_when_all_steps_covered():
    d = ContinuationChecker().evaluate(_state(evidence=[_ev("a"), _ev("b")]))
    assert d.decision is GraphDecision.STOP
    assert d.reason == "plan_satisfied"


def test_quarantined_success_still_covers_step():
    # A successfully-read-but-quarantined doc covers its step (no pointless retry);
    # admissibility for *grounding* is a separate concern.
    d = ContinuationChecker().evaluate(
        _state(evidence=[_ev("a"), _ev("b", quarantined=True)]))
    assert d.decision is GraphDecision.STOP


def test_failed_call_does_not_cover_step():
    # A timeout leaves the step uncovered -> loop continues (retry allowed).
    d = ContinuationChecker().evaluate(
        _state(evidence=[_ev("a"), _ev("b", status=ExecutionStatus.TIMEOUT)]))
    assert d.decision is GraphDecision.CONTINUE


def test_stop_on_iteration_limit():
    d = ContinuationChecker().evaluate(_state(iteration=8, max_iterations=8))
    assert d.reason == "iteration_limit_reached"


def test_stop_on_token_budget():
    d = ContinuationChecker().evaluate(_state(tokens_used=1000, token_budget=1000))
    assert d.reason == "token_budget_exceeded"


def test_stop_on_cost_budget():
    d = ContinuationChecker().evaluate(_state(cost_used=1.0, cost_budget=1.0))
    assert d.reason == "cost_budget_exceeded"


def test_stop_on_repeated_empty():
    d = ContinuationChecker().evaluate(_state(empty_streak=2))
    assert d.reason == "repeated_empty_observations"


def test_empty_plan_is_complete():
    d = ContinuationChecker().evaluate(_state(plan=[]))
    assert d.decision is GraphDecision.STOP
