"""
LangGraph nodes for the Response Synthesis & Egress layer.

PURPOSE
-------
Wire this layer's components into discrete graph nodes:

    validate -> synthesize -> cite -> confidence -> guard -> memory -> finalize

Each node is a pure-ish function of ``ResponseState -> dict patch`` (the same
"controlled transition" discipline as Layer 4). Every node wraps its body in
try/except: an unexpected exception degrades the state (records an error,
lets a safe default value flow forward) rather than raising past the graph.
The graph always reaches ``finalize`` and terminates at ``END`` exactly once.

RESPONSIBILITY (per node)
--------------------------
* ``validate_node``    — EvidenceBridge.normalize + EvidenceValidator.validate
* ``synthesize_node``  — ResponseSynthesizer.synthesize (admissible-only)
* ``cite_node``        — CitationBuilder.build
* ``confidence_node``  — ConfidenceEstimator.estimate
* ``guard_node``       — EgressGuard.scan (final egress gate)
* ``memory_node``      — MemoryInterface updates (best-effort, never fatal)
* ``finalize_node``    — assemble ``FinalResponse`` + ``ExecutionSummary``

INPUTS / OUTPUTS
----------------
Dependencies (bridge, validator, synthesizer, citation builder, confidence
estimator, guard, memory, config, logger) are injected once through
``ResponseNodes.__init__`` (dependency injection), mirroring Layer 4's
``ExecutionNodes``.
"""
from __future__ import annotations

import time
from typing import Any

from .citations import CitationBuilder
from .confidence import ConfidenceEstimator
from .config import ResponseConfig
from .evidence_bridge import EvidenceBridge
from .memory import MemoryInterface
from .observability import ExecutionSummaryBuilder, ResponseLogger, default_logger
from .response import CompletionStatus, FinalResponse
from .security_guard import EgressGuard
from .state import ResponseState, StateTransition
from .synthesizer import ResponseSynthesizer
from .validators import EvidenceValidator, ValidationReport


class ResponseNodes:
    """Holds injected dependencies and exposes the graph node callables."""

    def __init__(
        self,
        config: ResponseConfig,
        bridge: EvidenceBridge | None = None,
        validator: EvidenceValidator | None = None,
        synthesizer: ResponseSynthesizer | None = None,
        citation_builder: CitationBuilder | None = None,
        confidence_estimator: ConfidenceEstimator | None = None,
        guard: EgressGuard | None = None,
        memory: MemoryInterface | None = None,
        logger: ResponseLogger | None = None,
    ) -> None:
        self._config = config
        self._bridge = bridge or EvidenceBridge()
        self._validator = validator or EvidenceValidator()
        self._synthesizer = synthesizer or ResponseSynthesizer()
        self._citations = citation_builder or CitationBuilder()
        self._confidence = confidence_estimator or ConfidenceEstimator()
        self._guard = guard or EgressGuard()
        self._memory = memory
        self._log = logger or default_logger
        self._summary_builder = ExecutionSummaryBuilder()

    # --- VALIDATE -------------------------------------------------------------
    def validate_node(self, state: ResponseState) -> dict:
        patch = StateTransition.mark_node(state, "validate")
        try:
            normalized, rejected = self._bridge.normalize(state.get("evidence", []))
            report = self._validator.validate(normalized, state.get("plan", []), rejected)
            self._log.info(
                "validate", sufficient=report.sufficient,
                admissible=len(report.admissible), rejected=len(rejected),
                conflicts=len(report.conflicts), quarantined=report.quarantined_count,
            )
            patch.update({
                "validation_report": report,
                "rejected_evidence": rejected,
            })
            if rejected:
                patch.update(StateTransition.merge_warnings(
                    state, [f"rejected_evidence:{r['reason']}" for r in rejected]))
        except Exception as exc:  # defensive: never abort the graph
            self._log.error("validate_failed", error=str(exc))
            empty_report = ValidationReport(
                sufficient=False, covered_steps=(), missing_steps=(),
                conflicts=(), provenance_ok=False, quarantined_count=0,
                admissible=(), rejected=(),
            )
            patch.update({"validation_report": empty_report, "rejected_evidence": []})
            patch.update(StateTransition.add_error(state, f"validate_node_error: {exc}"))
        return patch

    # --- SYNTHESIZE -------------------------------------------------------------
    def synthesize_node(self, state: ResponseState) -> dict:
        patch = StateTransition.mark_node(state, "synthesize")
        report: ValidationReport = state["validation_report"]
        # Honour a direct answer decided upstream (disclosure refusal, scope
        # notice, smalltalk clarification) instead of manufacturing a generic
        # "insufficient evidence" reply from an intentionally empty plan.
        upstream = (state.get("upstream_answer") or "").strip()
        if upstream and (report is None or report.is_empty):
            patch.update({
                "draft_answer": upstream,
                "claim_evidence_map": {},
                "synthesis_warnings": ["upstream_direct_answer"],
            })
            return patch
        try:
            result = self._synthesizer.synthesize(
                state.get("intent"), report, state.get("session", {}), self._config.synthesis)
            self._log.info("synthesize", warnings=list(result.warnings),
                           answer_len=len(result.answer))
            patch.update({
                "draft_answer": result.answer,
                "claim_evidence_map": result.claim_evidence_map,
                "synthesis_warnings": list(result.warnings),
            })
        except Exception as exc:
            self._log.error("synthesize_failed", error=str(exc))
            patch.update({
                "draft_answer": self._config.synthesis.empty_response_fallback,
                "claim_evidence_map": {},
                "synthesis_warnings": ["synthesis_error"],
            })
            patch.update(StateTransition.add_error(state, f"synthesize_node_error: {exc}"))
        return patch

    # --- CITE -------------------------------------------------------------------
    def cite_node(self, state: ResponseState) -> dict:
        patch = StateTransition.mark_node(state, "cite")
        report: ValidationReport = state["validation_report"]
        try:
            citations = self._citations.build(list(report.admissible), self._config.citation)
            patch["citations"] = list(citations)
            self._log.info("cite", citation_count=len(citations))
        except Exception as exc:
            self._log.error("cite_failed", error=str(exc))
            patch["citations"] = []
            patch.update(StateTransition.add_error(state, f"cite_node_error: {exc}"))
        return patch

    # --- CONFIDENCE ---------------------------------------------------------------
    def confidence_node(self, state: ResponseState) -> dict:
        patch = StateTransition.mark_node(state, "confidence")
        report: ValidationReport = state["validation_report"]
        try:
            score, rationale = self._confidence.estimate(report, self._config.confidence)
            patch.update({"confidence": score, "confidence_rationale": rationale})
            self._log.info("confidence", score=score, band=rationale.get("band"))
        except Exception as exc:
            self._log.error("confidence_failed", error=str(exc))
            patch.update({"confidence": 0.0, "confidence_rationale": {"error": str(exc)}})
            patch.update(StateTransition.add_error(state, f"confidence_node_error: {exc}"))
        return patch

    # --- GUARD (egress) ------------------------------------------------------------
    def guard_node(self, state: ResponseState) -> dict:
        patch = StateTransition.mark_node(state, "guard")
        text = state.get("draft_answer", "")
        try:
            verdict = self._guard.scan(text, self._config.security)
            events = list(verdict.events)
            patch.update({"final_answer": verdict.safe_text, "guard_events": events})
            for e in events:
                self._log.warning("egress_event", **e)
        except Exception as exc:
            self._log.error("guard_failed", error=str(exc))
            # Fail closed: an exception in the guard must not leak raw text.
            patch.update({
                "final_answer": self._config.security.refusal_message,
                "guard_events": [{"event": "egress_blocked", "reason": "guard_exception"}],
            })
            patch.update(StateTransition.add_error(state, f"guard_node_error: {exc}"))
        return patch

    # --- MEMORY (best-effort) -------------------------------------------------------
    def memory_node(self, state: ResponseState) -> dict:
        patch = StateTransition.mark_node(state, "memory")
        ops: list[dict] = []
        if not self._config.memory.enabled or self._memory is None:
            patch["memory_updates"] = ops
            return patch

        session_id = str(state.get("session", {}).get("session_id")
                          or state.get("session", {}).get("employee_id") or "default")
        try:
            self._memory.append_turn(session_id, {
                "query": state.get("query", ""),
                "answer": state.get("final_answer", ""),
                "confidence": state.get("confidence", 0.0),
                "timestamp": time.time(),
            })
            ops.append({"op": "append_turn", "session_id": session_id})
        except Exception as exc:
            self._log.warning("memory_append_turn_failed", error=str(exc))
            ops.append({"op": "append_turn", "session_id": session_id, "error": str(exc)})

        try:
            self._memory.record_execution_summary(session_id, {
                "iteration": state.get("iteration", 0),
                "tokens_used": state.get("tokens_used", 0),
                "confidence": state.get("confidence", 0.0),
            })
            ops.append({"op": "record_execution_summary", "session_id": session_id})
        except Exception as exc:
            self._log.warning("memory_record_summary_failed", error=str(exc))
            ops.append({"op": "record_execution_summary", "session_id": session_id,
                       "error": str(exc)})

        patch["memory_updates"] = ops
        return patch

    # --- FINALIZE -----------------------------------------------------------------
    def finalize_node(self, state: ResponseState) -> dict:
        patch = StateTransition.mark_node(state, "finalize")
        report: ValidationReport = state.get("validation_report")
        started_at = state.get("_started_at", time.time())
        duration_ms = (time.time() - started_at) * 1000.0

        answer = state.get("final_answer") or self._config.synthesis.empty_response_fallback
        blocked = any(e.get("event") == "egress_blocked" for e in state.get("guard_events", []))

        status = self._completion_status(report, blocked, state.get("errors", []))

        tools_executed = sorted({
            h.get("tool") for h in state.get("execution_history", []) if h.get("tool")
        })
        failures = [
            h.get("status", "unknown") for h in state.get("execution_history", [])
            if h.get("status") not in (None, "success", "empty")
        ]

        summary = self._summary_builder.build(
            duration_ms=duration_ms,
            nodes_executed=state.get("node_trace", []),
            tools_executed=list(tools_executed),
            iterations=state.get("iteration", 0),
            tokens_used=state.get("tokens_used", 0),
            cost_used=state.get("cost_used", 0.0),
            failures=failures,
            retries=sum(m.get("attempts", 1) - 1 for m in state.get("tool_metrics", [])
                       if isinstance(m.get("attempts"), int)),
            retrieval_hits=len(report.admissible) if report else 0,
            retrieval_misses=len(report.missing_steps) if report else 0,
            citation_count=len(state.get("citations", [])),
            confidence=state.get("confidence", 0.0),
            termination_reason=status.value,
            memory_operations=[m.get("op", "") for m in state.get("memory_updates", [])],
        )

        sources_used = tuple(sorted({c.source for c in state.get("citations", [])}))
        supporting_ids = tuple(sorted({
            eid for c in state.get("citations", []) for eid in c.evidence_ids
        }))

        final_response = FinalResponse(
            answer=answer,
            citations=tuple(state.get("citations", [])),
            confidence=state.get("confidence", 0.0),
            confidence_rationale=state.get("confidence_rationale", {}),
            sources_used=sources_used,
            supporting_evidence_ids=supporting_ids,
            memory_updates=tuple(state.get("memory_updates", [])),
            execution_summary=summary,
            completion_status=status,
            errors=tuple(state.get("errors", [])),
            warnings=tuple(state.get("warnings", []) + state.get("synthesis_warnings", [])),
        )

        self._log.info("finalize", status=status.value, confidence=final_response.confidence,
                       duration_ms=round(duration_ms, 2))

        patch.update({"final_response": final_response, "done": True})
        return patch

    # --- helpers -------------------------------------------------------------------
    @staticmethod
    def _completion_status(
        report: ValidationReport | None, blocked: bool, errors: list[str]
    ) -> CompletionStatus:
        if blocked:
            return CompletionStatus.BLOCKED
        if errors:
            return CompletionStatus.ERROR
        if report is None or report.is_empty:
            return CompletionStatus.INSUFFICIENT_EVIDENCE
        if report.has_conflicts:
            return CompletionStatus.CONFLICTING_EVIDENCE
        if not report.sufficient:
            return CompletionStatus.PARTIAL
        return CompletionStatus.COMPLETE


__all__ = ["ResponseNodes"]
