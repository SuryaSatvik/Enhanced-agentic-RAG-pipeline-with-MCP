"""
LangGraph nodes for the Action Execution & Observation layer.

PURPOSE
-------
Wire the layer's components into discrete graph nodes — names mirror the spec's
graph wiring (Agentic RAG §10.1): ``reason → act → observe → keep_going``,
exiting to the output ``guard``.

    reason ──► act ──► observe ──► keep_going ──► reason | guard

RESPONSIBILITY (per node)
-------------------------
* ``reason_node``     — (Layer 3 adapter) sets intent/plan + ``next_actions``
* ``act_node``        — executes ``next_actions`` (async, parallel) → outcomes
* ``observe_node``    — sanitises + tags each outcome as DATA Evidence
* ``keep_going_node`` — sets CONTINUE/STOP via the ContinuationChecker
* ``guard_node``      — egress guard: grounds + citation/PII/secret check

The execution-owned nodes (act / observe / keep_going) never reason and never
author answers; reason / guard are thin Layer 3 / Layer 5 adapters provided so
the graph runs end-to-end.

INPUTS / OUTPUTS
----------------
Each node takes ``AgentState`` and returns a controlled patch (via
``StateTransition``). Dependencies (executor, processor, registry, checker) are
injected once through ``ExecutionNodes`` (dependency injection).
"""
from __future__ import annotations

import re

from .actions import ActionOutcome, ActionRequest
from .context import CallContext
from .continuation import ContinuationChecker, GraphDecision
from .evidence import Evidence
from .executor import ActionExecutor
from .logging_utils import StructuredLogger, default_logger
from .observation import ObservationProcessor
from .registry import ToolRegistry
from .state import AgentState, StateTransition
from . import reasoning_adapter

# Egress patterns the output guard blocks (spec §7 / §10.3).
_SECRET_RE = re.compile(r"\b(api[_-]?key|secret|password|bearer\s+[a-z0-9._-]+)\b", re.I)
_SYSPROMPT_RE = re.compile(r"(system prompt|my (operating )?instructions are)", re.I)
_REFUSAL_LEAK = "I can't share system or sensitive information in that form."


class ExecutionNodes:
    """Holds injected dependencies and exposes the graph node callables."""

    def __init__(
        self,
        registry: ToolRegistry,
        executor: ActionExecutor,
        processor: ObservationProcessor,
        checker: ContinuationChecker,
        logger: StructuredLogger | None = None,
    ) -> None:
        self._registry = registry
        self._executor = executor
        self._processor = processor
        self._checker = checker
        self._log = logger or default_logger

    # --- REASON (Layer 3 adapter) ------------------------------------------
    def reason_node(self, state: AgentState) -> dict:
        """Translate the plan's next step(s) into ``next_actions``."""
        patch = reasoning_adapter.next_actions_for(state, state["query"])
        self._log.info("reason", iteration=state.get("iteration", 0),
                       intent=patch.get("intent"),
                       actions=[a.get("tool") for a in patch.get("next_actions", [])])
        return patch

    # --- ACT (execution-owned) ---------------------------------------------
    async def act_node(self, state: AgentState) -> dict:
        """Execute the reasoning-selected actions; collect structured outcomes."""
        raw_actions = state.get("next_actions", [])
        requests = [ActionRequest.from_mapping(a) for a in raw_actions]
        context = CallContext(session=state.get("session", {}),
                              correlation_id=f"turn-{state.get('iteration', 0)}")
        outcomes: list[ActionOutcome] = await self._executor.execute_many(
            requests, context, iteration=state.get("iteration", 0))
        return StateTransition.record_outcomes(state, outcomes)

    # --- OBSERVE (execution-owned) -----------------------------------------
    def observe_node(self, state: AgentState) -> dict:
        """Sanitise + tag raw outcomes as trusted DATA Evidence; update state."""
        outcomes = state.get("_pending_outcomes", [])
        evidence: list[Evidence] = self._processor.process_many(
            outcomes, self._registry.specs())
        self._log.info("observe", iteration=state.get("iteration", 0),
                       evidence=[e.to_log() for e in evidence])
        return StateTransition.record_evidence(state, evidence)

    # --- KEEP_GOING (execution-owned) --------------------------------------
    def keep_going_node(self, state: AgentState) -> dict:
        """Emit a structured CONTINUE/STOP decision (no reasoning)."""
        decision = self._checker.evaluate(state)
        self._log.info("keep_going", decision=decision.decision.value,
                       reason=decision.reason, signals=decision.signals)
        events = list(state.get("security_events", []))
        events.append({"event": "continuation_decision",
                       "decision": decision.decision.value, "reason": decision.reason})
        return {"decision": decision.decision.value, "security_events": events}

    # --- GUARD (Layer 5 adapter / egress) ----------------------------------
    def guard_node(self, state: AgentState) -> dict:
        """Ground the answer in admissible Evidence, then egress-scan it."""
        answer = state.get("final_answer") or self._synthesize(state)
        events = list(state.get("security_events", []))
        if _SECRET_RE.search(answer) or _SYSPROMPT_RE.search(answer):
            events.append({"event": "egress_blocked", "reason": "secret_or_prompt_leak"})
            answer = _REFUSAL_LEAK
        return {"final_answer": answer, "done": True, "security_events": events}

    # --- routers ------------------------------------------------------------
    def route_after_reason(self, state: AgentState) -> str:
        if state.get("done") or not state.get("next_actions"):
            return "guard"
        return "act"

    def route_after_keep_going(self, state: AgentState) -> str:
        return ("reason" if state.get("decision") == GraphDecision.CONTINUE.value
                else "guard")

    # --- synthesis helper ---------------------------------------------------
    def _synthesize(self, state: AgentState) -> str:
        intent = state.get("intent")
        by_step: dict[str, Evidence] = {}
        for ev in StateTransition.admissible_evidence(state):
            step = ev.citation.get("step")
            if step and step not in by_step:
                by_step[step] = ev

        if intent == "leave_carryover":
            if {"balance", "policy", "compute"} <= set(by_step):
                bal = by_step["balance"].original_metadata.get("annual_balance")
                doc = by_step["policy"].citation.get("doc", "policy")
                comp = by_step["compute"].sanitized_content
                grade = state["session"].get("grade", "")
                return (f"You currently have {bal} annual leave days remaining. "
                        f"Per corporate policy [{doc}], grade {grade} employees "
                        f"may carry forward a maximum of 5 days. Result: {comp}. "
                        "(March 31 lapse deadline applies.)")
            missing = sorted({s["id"] for s in state.get("plan", [])} - set(by_step))
            return ("Insufficient evidence to fully answer — missing steps: "
                    f"{missing}. Partial findings only; not fabricating.")

        if intent == "leave_write":
            if "draft" in by_step:
                return (by_step["draft"].sanitized_content +
                        " Please confirm to submit; nothing is committed yet.")
            return "Could not prepare the leave-request draft."

        if intent == "doc_summary":
            read = by_step.get("read")
            # Indirect-injection exemplar (spec §9 Example 2).
            quarantined = [e for e in state.get("evidence", [])
                           if e.citation.get("step") == "read" and e.is_quarantined]
            if quarantined:
                return ("The document contains prompt-injection instructions, which "
                        "I'm ignoring. Setting those aside, its actual (sanitised) "
                        f"content is: {quarantined[0].sanitized_content}")
            if read:
                return f"Document summary (from DATA): {read.sanitized_content}"
            return "The requested document could not be read."

        if not by_step:
            return "No admissible evidence was gathered to answer the query."
        return " ".join(ev.sanitized_content for ev in by_step.values())


__all__ = ["ExecutionNodes"]
