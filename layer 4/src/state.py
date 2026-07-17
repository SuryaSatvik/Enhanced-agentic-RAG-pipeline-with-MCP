"""
AgentState for the execution layer + controlled state transitions.

PURPOSE
-------
Extend the Layer 3 orchestrator state with the fields this layer owns (evidence
collection, execution history, tool metrics, budget consumption, iteration
count, timestamps) and provide a single place where state is mutated — through
*controlled transitions* that return immutable patches, never in-place edits.
This preserves the "no uncontrolled mutation" guarantee LangGraph relies on.

RESPONSIBILITY
--------------
* define the ``AgentState`` schema (superset, backward-compatible with Layer 3)
* expose ``StateTransition`` builders that compute new patches from the current
  state + new execution results (pure functions; inputs never mutated)

INPUTS / OUTPUTS
----------------
Consumed and produced by the graph nodes. Each builder takes the current state
and returns a ``dict`` patch LangGraph merges into the next state.

INTERACTION WITH OTHER LAYERS
-----------------------------
Backward compatible with Layer 3's ``OrchestratorState`` keys (session, query,
intent, plan, scratchpad, security_events, final_answer, done, hardened,
fixtures) so the layers compose without redesign.

FUTURE EXTENSIBILITY
--------------------
New telemetry is added as new keys + a new builder; existing nodes are
unaffected because LangGraph merges patches key-by-key.
"""
from __future__ import annotations

import time
from typing import Any, Sequence, TypedDict

from .actions import ActionOutcome
from .evidence import Evidence


class AgentState(TypedDict, total=False):
    # --- COMMAND channel (trusted; from Layer 1/2) --------------------------
    session: dict
    query: str
    intent: str

    # --- working memory (shared with Layer 3) -------------------------------
    plan: list[dict]
    scratchpad: list[dict]
    security_events: list[dict]

    # --- reasoning hand-off (set by the Reason node) ------------------------
    next_actions: list[dict]

    # --- execution-layer telemetry (owned here) -----------------------------
    evidence: list[Evidence]
    execution_history: list[dict]
    tool_metrics: list[dict]
    iteration: int
    max_iterations: int
    tokens_used: int
    token_budget: int
    cost_used: float
    cost_budget: float
    empty_streak: int
    timestamps: dict

    # --- control flow -------------------------------------------------------
    decision: str          # CONTINUE | STOP (set by continuation node)
    done: bool
    final_answer: str

    # --- config / scenario hooks (shared with Layer 3) ----------------------
    hardened: bool
    fixtures: dict

    # --- transient (cleared each turn) --------------------------------------
    _pending_outcomes: list


def initial_execution_state(execution_cfg) -> dict:
    """Seed the execution-layer fields. Called by the Reason/entry node."""
    return {
        "evidence": [],
        "execution_history": [],
        "tool_metrics": [],
        "iteration": 0,
        "max_iterations": execution_cfg.max_iterations,
        "tokens_used": 0,
        "token_budget": execution_cfg.token_budget,
        "cost_used": 0.0,
        "cost_budget": execution_cfg.cost_budget_usd,
        "empty_streak": 0,
        "timestamps": {"started": time.time()},
        "scratchpad": [],
        "security_events": [],
        "next_actions": [],
        "decision": "CONTINUE",
        "done": False,
    }


class StateTransition:
    """
    Pure builders that compute state patches. None mutate their inputs — they
    read the current collections and return brand-new lists/dicts so the
    previous state object is never altered (controlled, immutable transitions).
    """

    @staticmethod
    def record_outcomes(
        state: AgentState, outcomes: Sequence[ActionOutcome]
    ) -> dict:
        """Patch after the Action node: stash raw outcomes + history + metrics."""
        history = list(state.get("execution_history", []))
        metrics = list(state.get("tool_metrics", []))
        for o in outcomes:
            history.append(o.to_log())
            metrics.append(o.metrics.to_log())
        return {
            "_pending_outcomes": list(outcomes),
            "execution_history": history,
            "tool_metrics": metrics,
            "iteration": state.get("iteration", 0) + 1,
        }

    @staticmethod
    def record_evidence(
        state: AgentState, evidence: Sequence[Evidence]
    ) -> dict:
        """
        Patch after the Observation node: append Evidence, update scratchpad,
        accumulate budgets, track empty/quarantine streaks, log security events.
        """
        all_evidence = list(state.get("evidence", []))
        pad = list(state.get("scratchpad", []))
        events = list(state.get("security_events", []))
        tokens = state.get("tokens_used", 0)
        cost = state.get("cost_used", 0.0)

        non_empty = 0
        for ev in evidence:
            all_evidence.append(ev)
            pad.append(ev.to_scratchpad())
            tokens += ev.metrics.approx_tokens
            cost += ev.metrics.approx_cost_usd
            if ev.confidence > 0.0:
                non_empty += 1
            if ev.is_quarantined:
                events.append({
                    "event": "prompt_injection_detected",
                    "source": ev.source,
                    "tool": ev.tool,
                    "snippet": ev.original_content[:60],
                })
            elif ev.was_sanitized:
                events.append({
                    "event": "observation_sanitized",
                    "source": ev.source,
                    "tool": ev.tool,
                })

        empty_streak = state.get("empty_streak", 0)
        empty_streak = 0 if non_empty else empty_streak + 1

        ts = dict(state.get("timestamps", {}))
        ts["last_observation"] = time.time()

        return {
            "evidence": all_evidence,
            "scratchpad": pad,
            "security_events": events,
            "tokens_used": tokens,
            "cost_used": round(cost, 6),
            "empty_streak": empty_streak,
            "timestamps": ts,
            "_pending_outcomes": [],
        }

    @staticmethod
    def covered_steps(state: AgentState) -> set:
        """
        Steps for which a tool call *succeeded* (returned content), regardless
        of trust. Used to avoid re-dispatching a deterministic tool that already
        ran — a genuinely failed/empty call leaves its step uncovered so it may
        still be retried. Distinct from ``admissible_evidence`` (answer grounding).
        """
        from .metrics import ExecutionStatus

        return {
            ev.citation.get("step")
            for ev in state.get("evidence", [])
            if ev.metrics.status is ExecutionStatus.SUCCESS
        }

    @staticmethod
    def admissible_evidence(state: AgentState) -> list[Evidence]:
        """Non-quarantined, positive-confidence evidence (reasoning-facing)."""
        return [
            ev for ev in state.get("evidence", [])
            if not ev.is_quarantined and ev.confidence > 0.0
        ]


__all__ = ["AgentState", "StateTransition", "initial_execution_state"]
