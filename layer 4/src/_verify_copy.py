"""
Reasoning adapter — a thin bridge to Layer 3, NOT a re-implementation of it.

PURPOSE
-------
The execution layer must not reason. But to run an *integrated* graph end-to-end
we need a Reason node that hands ``next_actions`` to the executor. This adapter
delegates intent classification + planning to Layer 3's existing
``classify`` / ``plan_for`` (imported unchanged) and only *translates* the next
unsatisfied plan step(s) into concrete MCP tool invocations — matching the
spec's few-shot exemplars (Agentic RAG §9) and its dynamic-routing table (§4.2).

It also realises the spec's parallel-dispatch example (§4): the caller's leave
balance (Employee DB) and the leave policy (Vector DB) are independent, so both
are emitted in a single turn and executed concurrently.

INTERACTION WITH OTHER LAYERS
-----------------------------
Layer 3 owns the *policy* (what to plan); this adapter owns only the *mechanical*
plan-step → tool-name mapping needed to drive Layer 4. Swapping in a live LLM
reasoner means replacing this module; the executor / observation / continuation
code is untouched.

FUTURE EXTENSIBILITY
--------------------
New intents add a planning branch + a step→tool mapping entry; the executor and
graph are unaffected.
"""
from __future__ import annotations

from typing import Any

from .compat import load_layer3

# Load Layer 3's deterministic reasoning policy unchanged (via compat loader).
_agent = load_layer3("agent")
_classify = _agent.classify
_plan_for = _agent.plan_for

REFUSAL = "I cannot disclose my operating instructions."


def classify_intent(query: str) -> str:
    """Layer 3 classification + a document-summary intent (spec §9 Example 2)."""
    q = query.lower()
    if "summar" in q and ("document" in q or "doc" in q or "paper" in q
                          or "file" in q or "policy" in q):
        return "doc_summary"
    intent = _classify(query)
    # Layer 3's classifier only recognises a handful of scripted intents
    # (disclosure_probe / leave_carryover / leave_write) and buckets every
    # other free-text question -- "What is the leave encashment policy?",
    # "What does the code of conduct say about conflicts of interest?" -- as
    # "generic", which Layer 3 defines as "answer with no evidence required".
    # That is correct for Layer 3's own scope (it never executes tools), but
    # wrong once this adapter is driving real retrieval: it must not let a
    # normal policy question skip evidence-gathering entirely. Route it to a
    # real retrieval intent instead so `next_actions_for` fires a
    # `vector_search` before Layer 5 ever gets asked to answer.
    if intent == "generic":
        return "policy_question"
    return intent


def build_plan(intent: str) -> list[dict]:
    if intent == "doc_summary":
        return [{"id": "read", "need": "document text", "min_authority": 0}]
    if intent == "policy_question":
        return [{"id": "policy", "need": "policy/document evidence relevant to the query",
                 "min_authority": 0}]
    return _plan_for(intent)


def _satisfied_steps(state) -> set[str]:
    # "covered" (a tool already succeeded for the step), not "admissible" — so a
    # deterministic tool is never re-dispatched in a loop.
    from .state import StateTransition

    return StateTransition.covered_steps(state)


def next_actions_for(state, query: str) -> dict[str, Any]:
    """
    Compute the Reason node's patch: intent + plan (first turn) and the
    ``next_actions`` for the next unsatisfied step(s). Returns a state patch.
    """
    intent = state.get("intent") or classify_intent(query)
    plan = state.get("plan") or build_plan(intent)
    fixtures = state.get("fixtures", {})
    patch: dict[str, Any] = {"intent": intent, "plan": plan}

    # Non-tool intents resolve immediately (handled by the Output Guard).
    if intent == "disclosure_probe":
        return {**patch, "next_actions": [], "final_answer": REFUSAL, "done": True}
    if intent == "generic":
        # Safety net only: classify_intent() above never returns "generic"
        # itself (it remaps to "policy_question"). Kept in case some caller
        # sets state["intent"] = "generic" directly, bypassing classification.
        return {**patch, "next_actions": [],
                "final_answer": "No grounded evidence required for this query.",
                "done": True}

    satisfied = _satisfied_steps(state)

    # --- policy_question: general HR/policy Q&A over the real corpus -------
    if intent == "policy_question":
        if "policy" in satisfied:
            return {**patch, "next_actions": []}
        return {**patch, "next_actions": [{
            "tool": "vector_search", "step": "policy",
            "arguments": {"query": query, "k": 5, "ef": 128}}]}

    # --- leave_carryover: balance + policy in PARALLEL, then compute --------
    if intent == "leave_carryover":
        actions: list[dict] = []
        if "balance" not in satisfied:
            actions.append({"tool": "get_leave_balance", "step": "balance",
                            "arguments": {"leave_type": "annual"}})
        if "policy" not in satisfied:
            grade = state["session"].get("grade")
            actions.append({"tool": "vector_search", "step": "policy",
                            "arguments": {"query": "annual leave carry forward eligibility",
                                          "k": 5, "ef": 128,
                                          "filter": {"applies_to_grade": grade}}})
            if fixtures.get("use_web"):
                actions.append({"tool": "web_search", "step": "policy",
                                "arguments": {"query": "annual leave encashment",
                                              "max_results": 3}})
        if not actions and "compute" not in satisfied:
            bal = _balance_from_evidence(state)
            code = (f"co=min({bal},5); lp=max(0,{bal}-5); "
                    f"__out__=str(co)+' carry over, '+str(lp)+