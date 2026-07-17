"""Graph state for the orchestration plane."""
from __future__ import annotations

from typing import Any, Optional, TypedDict


class OrchestratorState(TypedDict, total=False):
    # COMMAND channel
    session: dict          # {"employee_id":..., "grade":...} — trusted
    query: str             # user query — trusted COMMAND text
    intent: str            # routed intent class

    # Working memory
    plan: list[dict]       # ordered evidence steps + stopping criterion
    scratchpad: list[dict] # captured evidence blocks (provenance-tagged)
    turn: int
    max_turns: int
    retries: dict          # per-step retry counter (review M5)

    # Outputs / telemetry
    security_events: list[dict]
    final_answer: str
    done: bool

    # Config / scenario hooks
    hardened: bool
    fixtures: dict         # toggles for adversarial mock data
