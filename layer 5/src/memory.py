"""
Conversation memory interface — the ONLY sanctioned way to touch memory.

PURPOSE
-------
No layer in this project (1–4) previously needed a conversation-memory
abstraction. Layer 5 is the first to update memory (after a turn completes),
so it defines the narrow interface here. Every write goes through this
interface — no component reaches into a database, file, or cache directly —
so a future audit/policy layer can wrap these calls without touching call
sites (extensibility requirement).

RESPONSIBILITY
--------------
* ``MemoryInterface`` — the abstract contract (short-term, long-term, summary,
  execution-summary).
* ``InMemoryConversationMemory`` — a dependency-free default implementation
  suitable for the offline demo/tests. Swappable for a Redis/Postgres-backed
  implementation without touching ``nodes.py``.

INPUTS / OUTPUTS
----------------
Input : session id + turn/summary/execution-summary payloads (already
        sanitized — this module never receives raw tool output).
Output: nothing meaningful is returned by writes; ``memory_updates`` records
        of *what was attempted* are what nodes.py logs into the response.

FAILURE HANDLING
----------------
Every public method on ``InMemoryConversationMemory`` is best-effort: an
internal failure raises ``MemoryInterfaceError`` for the caller to catch and
degrade gracefully (memory issues must never abort a response).
"""
from __future__ import annotations

from typing import Any, Protocol

from .errors import MemoryInterfaceError


class MemoryInterface(Protocol):
    """Narrow, storage-agnostic contract for conversation memory."""

    def get_short_term(self, session_id: str) -> list[dict[str, Any]]: ...
    def get_long_term(self, subject_id: str) -> dict[str, Any]: ...
    def append_turn(self, session_id: str, turn: dict[str, Any]) -> None: ...
    def update_summary(self, session_id: str, summary: str) -> None: ...
    def record_execution_summary(self, session_id: str, summary: dict[str, Any]) -> None: ...


class InMemoryConversationMemory:
    """Process-local, dependency-free reference implementation.

    Not durable across restarts — intentionally simple so the interface
    boundary (not the storage engine) is what gets tested and reused.
    """

    def __init__(self, max_short_term_turns: int = 20) -> None:
        self._short_term: dict[str, list[dict[str, Any]]] = {}
        self._long_term: dict[str, dict[str, Any]] = {}
        self._summaries: dict[str, str] = {}
        self._execution_summaries: dict[str, list[dict[str, Any]]] = {}
        self._max_turns = max_short_term_turns

    def get_short_term(self, session_id: str) -> list[dict[str, Any]]:
        return list(self._short_term.get(session_id, []))

    def get_long_term(self, subject_id: str) -> dict[str, Any]:
        return dict(self._long_term.get(subject_id, {}))

    def append_turn(self, session_id: str, turn: dict[str, Any]) -> None:
        try:
            turns = self._short_term.setdefault(session_id, [])
            turns.append(dict(turn))
            if len(turns) > self._max_turns:
                del turns[: len(turns) - self._max_turns]
        except Exception as exc:  # pragma: no cover - defensive
            raise MemoryInterfaceError("append_turn_failed", session_id=session_id) from exc

    def update_summary(self, session_id: str, summary: str) -> None:
        try:
            self._summaries[session_id] = summary
        except Exception as exc:  # pragma: no cover - defensive
            raise MemoryInterfaceError("update_summary_failed", session_id=session_id) from exc

    def record_execution_summary(self, session_id: str, summary: dict[str, Any]) -> None:
        try:
            self._execution_summaries.setdefault(session_id, []).append(dict(summary))
        except Exception as exc:  # pragma: no cover - defensive
            raise MemoryInterfaceError(
                "record_execution_summary_failed", session_id=session_id
            ) from exc

    # --- test/debug helpers ---------------------------------------------------
    def get_summary(self, session_id: str) -> str:
        return self._summaries.get(session_id, "")

    def get_execution_summaries(self, session_id: str) -> list[dict[str, Any]]:
        return list(self._execution_summaries.get(session_id, []))


__all__ = ["MemoryInterface", "InMemoryConversationMemory"]
