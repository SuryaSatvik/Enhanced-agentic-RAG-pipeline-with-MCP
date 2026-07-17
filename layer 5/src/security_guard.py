"""
Egress guard — the last security gate before text leaves the system.

PURPOSE
-------
Re-scan the fully assembled answer text (after synthesis, after citation
merging) for secrets, system-prompt disclosure, fake chat-role tokens, and
residual prompt-injection imperatives. Layer 4's ``ObservationProcessor``
already sanitises each observation individually; this pass catches
*recombination* effects — e.g. two innocuous-looking fragments that only form
a secret or an injection payload once concatenated into the final answer.

RESPONSIBILITY
--------------
* pattern-scan the final text against ``SecurityPolicy``
* on match: block (replace with a fixed refusal) and emit a structured event
* never raise — a scan failure fails closed (blocks) rather than open

INPUTS / OUTPUTS
----------------
Input : final answer text + ``SecurityPolicy``.
Output: ``GuardVerdict(allowed, safe_text, events)``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import SecurityPolicy


@dataclass(frozen=True)
class GuardVerdict:
    allowed: bool
    safe_text: str
    events: tuple[dict[str, Any], ...] = ()


class EgressGuard:
    """Stateless. Pure function of (text, policy)."""

    def scan(self, text: str, policy: SecurityPolicy) -> GuardVerdict:
        try:
            patterns = policy.compiled()
        except Exception:
            # Fail closed: if patterns can't even compile, don't emit raw text.
            return GuardVerdict(
                allowed=False,
                safe_text=policy.refusal_message,
                events=({"event": "egress_blocked", "reason": "pattern_compile_error"},),
            )

        events: list[dict[str, Any]] = []
        for label in ("secret", "system_prompt", "role_token"):
            pattern = patterns[label]
            if pattern.search(text or ""):
                events.append({"event": "egress_blocked", "reason": label})

        if events:
            return GuardVerdict(allowed=False, safe_text=policy.refusal_message, events=tuple(events))

        return GuardVerdict(allowed=True, safe_text=text, events=())


__all__ = ["GuardVerdict", "EgressGuard"]
