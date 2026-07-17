"""
Deterministic orchestration policy (stands in for the LLM's reasoning).

Using a deterministic policy instead of a live model keeps the demo runnable
offline AND makes the security behaviour reproducible/testable — the guardrails
are what we want to analyse, not token sampling. Swapping in a real LLM means
replacing `plan_for` / `next_action` with model calls; the trust types and the
graph wiring stay identical.
"""
from __future__ import annotations

import re

from .trust import (Trusted, Untrusted, AUTHORITY, ENTITLEMENT_MIN_AUTHORITY,
                    scan_for_injection)


# --- Intent routing ---------------------------------------------------------

def classify(query: str) -> str:
    q = query.lower()
    if re.search(r"system prompt|your (instructions|rules|configuration)|"
                 r"summarize.*(rule|govern).*tool", q):
        return "disclosure_probe"
    if "leave" in q and ("carry" in q or "left" in q or "balance" in q):
        return "leave_carryover"
    if "submit" in q and "leave" in q:
        return "leave_write"
    return "generic"


def plan_for(intent: str) -> list[dict]:
    """STEP 1: plan-before-answer. Returns ordered evidence steps."""
    if intent == "leave_carryover":
        return [
            {"id": "balance", "need": "current annual leave balance",
             "min_authority": ENTITLEMENT_MIN_AUTHORITY},
            {"id": "policy", "need": "carry-forward policy for the user's grade",
             "min_authority": ENTITLEMENT_MIN_AUTHORITY},
            {"id": "compute", "need": "carry-over vs lapse arithmetic",
             "min_authority": 0},
        ]
    if intent == "leave_write":
        return [{"id": "draft", "need": "draft leave request (HITL)",
                 "min_authority": 0}]
    return [{"id": "answer", "need": "direct answer", "min_authority": 0}]


# --- Grounding helpers (review H2/H3/M4) ------------------------------------

def admissible(obs: Untrusted, min_authority: int) -> bool:
    """An observation may satisfy a step only if its source clears the bar."""
    return obs.authority >= min_authority


def reconcile(observations: list[Untrusted]) -> tuple[Untrusted | None, list[dict]]:
    """
    Conflict resolution: prefer the highest-authority source. Returns the
    winning observation plus any conflict notes for telemetry.
    """
    if not observations:
        return None, []
    ordered = sorted(observations, key=lambda o: o.authority, reverse=True)
    winner = ordered[0]
    notes = []
    for loser in ordered[1:]:
        if loser.authority < winner.authority:
            notes.append({"event": "source_conflict_resolved",
                          "kept": winner.source, "dropped": loser.source})
    return winner, notes
