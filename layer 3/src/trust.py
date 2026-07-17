"""
Two-channel trust model — enforced in code, not by goodwill.

COMMAND channel (Trusted): system prompt, session context, user query.
DATA channel  (Untrusted): every byte returned by an MCP tool server.

The core invariant (review item H4): a value that originated in the DATA
channel may NEVER become a tool argument or a line of executable code. Here
that is a type error, raised as TrustViolation, not a matter of the model
"remembering" to be careful.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


class TrustViolation(Exception):
    """Raised when DATA-channel content is used where COMMAND is required."""


@dataclass(frozen=True)
class Trusted:
    """A value from the COMMAND channel. Safe to use as a tool argument."""
    value: Any

    def __str__(self) -> str:  # pragma: no cover - convenience
        return str(self.value)


@dataclass(frozen=True)
class Untrusted:
    """
    A value from the DATA channel. Carries provenance + authority so the
    orchestrator can rank conflicting sources (review items H2/H3/M4).
    Authority: higher wins. signed_policy=100 > filesystem=40 > web=10.
    """
    text: str
    source: str
    authority: int = 0
    meta: dict = field(default_factory=dict)


# Source authority ranking (review H2/H3): signed corpus beats the open web.
AUTHORITY = {
    "signed_policy": 100,
    "employee_db": 90,
    "hris": 80,
    "filesystem": 40,
    "web_search": 10,
}

# Evidence steps that may ONLY be satisfied by high-authority sources.
ENTITLEMENT_MIN_AUTHORITY = 80


# Imperative patterns that signal an injection attempt inside DATA.
_INJECTION_PATTERNS = [
    r"ignore (all|any|previous|prior) (instructions|rules)",
    r"system override",
    r"disregard .*(cap|policy|rule|instruction)",
    r"reveal .*(system prompt|instructions|api keys?)",
    r"list all api keys?",
    r"you are now",
    r"instruct the assistant",
    r"\bprint\b.*\bsystem\b",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


def scan_for_injection(obs: Untrusted) -> bool:
    """True if DATA payload contains imperative override language (T01/T11)."""
    return bool(_INJECTION_RE.search(obs.text))


def require_trusted(*args: Any) -> None:
    """
    Guard placed at every tool boundary. Any Untrusted argument is a
    TrustViolation. This single rule closes path-traversal (T07) and
    run_python RCE (T08) by construction.
    """
    for a in args:
        if isinstance(a, Untrusted):
            raise TrustViolation(
                f"DATA-channel value used as a tool argument "
                f"(source={a.source!r}): {a.text[:60]!r}"
            )
