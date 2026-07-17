"""
ResponseState for the Response Synthesis & Egress layer + controlled
state transitions.

PURPOSE
-------
Define the graph state this layer owns, built as a read-only projection of a
Layer-4-shaped ``AgentState`` plus the fields this layer adds as it runs.
Every node returns an immutable patch (never mutates ``state`` in place) —
the same discipline Layer 4's ``state.py`` uses, so the two layers compose
without surprises if ever run inside one LangGraph process.

RESPONSIBILITY
--------------
* define ``ResponseState`` (TypedDict, total=False)
* provide ``seed_from_agent_state`` — the single place Layer 4 output is
  copied in (read-only) as this layer's starting state
* provide ``StateTransition`` builders used by ``nodes.py``

INTERACTION WITH OTHER LAYERS
------------------------------
``seed_from_agent_state`` accepts anything that looks like a mapping with the
keys Layer 4's ``AgentState`` exposes (``session``, ``query``, ``intent``,
``plan``, ``evidence``, ``execution_history``, ``tool_metrics``,
``security_events``, ``iteration``, budgets, ``timestamps``). It never
imports Layer 4's ``AgentState`` type — duck-typed on purpose to keep this
layer's only dependency on Layer 4 at the ``evidence_bridge`` seam.
"""
from __future__ import annotations

import time
from typing import Any, Mapping, TypedDict


class ResponseState(TypedDict, total=False):
    # --- read-only, copied from Layer 4's AgentState -------------------------
    session: dict
    query: str
    intent: str
    upstream_answer: str
    plan: list[dict]
    evidence: list[Any]                 # Evidence-like objects (duck-typed)
    execution_history: list[dict]
    tool_metrics: list[dict]
    upstream_security_events: list[dict]
    iteration: int
    max_iterations: int
    tokens_used: int
    token_budget: int
    cost_used: float
    cost_budget: float
    timestamps: dict

    # --- owned by this layer --------------------------------------------------
    rejected_evidence: list[dict]
    validation_report: Any
    draft_answer: str
    claim_evidence_map: dict
    synthesis_warnings: list[str]
    citations: list[Any]
    confidence: float
    confidence_rationale: dict
    guard_events: list[dict]
    final_answer: str
    memory_updates: list[dict]
    node_trace: list[str]
    errors: list[str]
    warnings: list[str]
    final_response: Any
    done: bool


def seed_from_agent_state(agent_state: Mapping[str, Any]) -> dict:
    """Build the initial ``ResponseState`` from a Layer-4-shaped state.

    Read-only copy: nothing here mutates ``agent_state``.
    """
    return {
        "session": dict(agent_state.get("session", {})),
        "query": agent_state.get("query", ""),
        "intent": agent_state.get("intent", ""),
        # A direct answer already decided upstream (Layer 3/4) for non-tool
        # intents — a disclosure refusal, an impersonation/scope notice, or a
        # smalltalk clarification. Honoured by ``synthesize_node`` when there is
        # no admissible evidence, so these never get replaced by a generic
        # "insufficient evidence" message.
        "upstream_answer": agent_state.get("final_answer", ""),
        "plan": list(agent_state.get("plan", [])),
        "evidence": list(agent_state.get("evidence", [])),
        "execution_history": list(agent_state.get("execution_history", [])),
        "tool_metrics": list(agent_state.get("tool_metrics", [])),
        "upstream_security_events": list(agent_state.get("security_events", [])),
        "iteration": agent_state.get("iteration", 0),
        "max_iterations": agent_state.get("max_iterations", 0),
        "tokens_used": agent_state.get("tokens_used", 0),
        "token_budget": agent_state.get("token_budget", 0),
        "cost_used": agent_state.get("cost_used", 0.0),
        "cost_budget": agent_state.get("cost_budget", 0.0),
        "timestamps": dict(agent_state.get("timestamps", {})),
        # owned fields, defaulted
        "rejected_evidence": [],
        "synthesis_warnings": [],
        "citations": [],
        "guard_events": [],
        "memory_updates": [],
        "node_trace": [],
        "errors": [],
        "warnings": [],
        "done": False,
        "_started_at": time.time(),  # not part of TypedDict; tolerated by LangGraph
    }


class StateTransition:
    """Pure builders that compute state patches. None mutate their inputs."""

    @staticmethod
    def mark_node(state: ResponseState, node: str) -> dict:
        trace = list(state.get("node_trace", []))
        trace.append(node)
        return {"node_trace": trace}

    @staticmethod
    def add_error(state: ResponseState, message: str) -> dict:
        errors = list(state.get("errors", []))
        errors.append(message)
        return {"errors": errors}

    @staticmethod
    def add_warning(state: ResponseState, message: str) -> dict:
        warnings = list(state.get("warnings", []))
        warnings.append(message)
        return {"warnings": warnings}

    @staticmethod
    def merge_warnings(state: ResponseState, messages: list[str]) -> dict:
        warnings = list(state.get("warnings", []))
        warnings.extend(messages)
        return {"warnings": warnings}


__all__ = ["ResponseState", "seed_from_agent_state", "StateTransition"]
