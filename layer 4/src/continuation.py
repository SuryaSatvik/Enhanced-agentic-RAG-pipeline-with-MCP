"""
Continuation checker — decides whether another reasoning iteration runs.

PURPOSE
-------
After observations are recorded, decide — purely from execution telemetry and
budgets — whether control should loop back to the Reason node (CONTINUE) or exit
to the Output Guard (STOP). This component does NOT reason about content or pick
tools; it only evaluates termination criteria and returns a structured graph
decision.

RESPONSIBILITY
--------------
CONTINUE when: the execution plan is incomplete, required evidence is still
missing, new evidence was just discovered, and iteration + cost budgets remain.
STOP when: the plan is satisfied, the iteration limit is hit, observations come
back empty repeatedly, or the token/cost budget is exceeded.

INPUTS / OUTPUTS
----------------
Input : the current ``AgentState`` (read-only).
Output: a ``ContinuationDecision`` (``CONTINUE`` / ``STOP`` + reason + signals).

INTERACTION WITH OTHER LAYERS
-----------------------------
Reads the plan produced by Layer 2/3 and the evidence produced by this layer.
Emits only a graph decision — the Reason node decides what to do on CONTINUE.

FUTURE EXTENSIBILITY
--------------------
New stopping rules are added as small predicates in ``evaluate``; the public
contract (an enum decision + reason) is stable.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any

from .state import AgentState, StateTransition


class GraphDecision(str, enum.Enum):
    """The only two structured outcomes this checker may emit."""

    CONTINUE = "CONTINUE"
    STOP = "STOP"


@dataclass(frozen=True)
class ContinuationDecision:
    """A structured, auditable decision (never free-form reasoning)."""

    decision: GraphDecision
    reason: str
    signals: dict[str, Any] = field(default_factory=dict)

    @property
    def should_continue(self) -> bool:
        return self.decision is GraphDecision.CONTINUE


class ContinuationChecker:
    """Evaluates termination criteria over AgentState. Stateless."""

    def evaluate(self, state: AgentState) -> ContinuationDecision:
        iteration = state.get("iteration", 0)
        max_iter = state.get("max_iterations", 8)
        tokens = state.get("tokens_used", 0)
        token_budget = state.get("token_budget", 0)
        cost = state.get("cost_used", 0.0)
        cost_budget = state.get("cost_budget", 0.0)
        empty_streak = state.get("empty_streak", 0)
        empty_limit = state.get("fixtures", {}).get("empty_observation_limit", 2)

        signals = {
            "iteration": iteration,
            "max_iterations": max_iter,
            "tokens_used": tokens,
            "token_budget": token_budget,
            "cost_used": cost,
            "empty_streak": empty_streak,
            "plan_complete": self._plan_complete(state),
        }

        # --- STOP conditions (checked first; safety/limits win) -------------
        if state.get("done"):
            return ContinuationDecision(GraphDecision.STOP, "already_done", signals)
        if token_budget and tokens >= token_budget:
            return ContinuationDecision(GraphDecision.STOP, "token_budget_exceeded", signals)
        if cost_budget and cost >= cost_budget:
            return ContinuationDecision(GraphDecision.STOP, "cost_budget_exceeded", signals)
        if iteration >= max_iter:
            return ContinuationDecision(GraphDecision.STOP, "iteration_limit_reached", signals)
        if empty_streak >= empty_limit:
            return ContinuationDecision(GraphDecision.STOP, "repeated_empty_observations", signals)
        if self._plan_complete(state):
            return ContinuationDecision(GraphDecision.STOP, "plan_satisfied", signals)

        # --- otherwise CONTINUE --------------------------------------------
        return ContinuationDecision(
            GraphDecision.CONTINUE, "plan_incomplete_budget_remains", signals
        )

    # --- helpers ------------------------------------------------------------
    @staticmethod
    def _plan_complete(state: AgentState) -> bool:
        """
        The plan is complete when every plan step is covered by at least one
        admissible (non-quarantined, positive-confidence) piece of evidence.
        Steps with no id are ignored.
        """
        plan = state.get("plan", [])
        if not plan:
            # No plan means nothing further to gather.
            return True
        satisfied = StateTransition.covered_steps(state)
        for step in plan:
            sid = step.get("id")
            if sid is not None and sid not in satisfied:
                return False
        return True


__all__ = ["GraphDecision", "ContinuationDecision", "ContinuationChecker"]
