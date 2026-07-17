"""
Call context — the trusted, per-request execution envelope.

PURPOSE
-------
Carry the *trusted* identity and resource budget that every tool call needs but
that must NEVER be sourced from reasoning output or tool DATA. The session
(employee id, grade) lives here and is injected at the transport boundary, which
is how the layer enforces server-side authorization / IDOR protection (a tool
cannot be tricked into acting as another user, because identity is taken from
this context, not from the model's arguments).

RESPONSIBILITY
--------------
Hold the trusted session, correlation id, and any per-call auth headers.

INTERACTION WITH OTHER LAYERS
-----------------------------
Built once per graph turn from ``AgentState['session']`` (populated by the
trusted Layer 1/2 gateway) and threaded through executor → transport.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class CallContext:
    """Trusted per-turn envelope threaded into every tool call."""

    session: Mapping[str, Any] = field(default_factory=dict)
    correlation_id: str = ""
    auth_headers: Mapping[str, str] = field(default_factory=dict)

    @property
    def employee_id(self) -> str | None:
        return self.session.get("employee_id")

    @property
    def grade(self) -> str | None:
        return self.session.get("grade")


__all__ = ["CallContext"]
