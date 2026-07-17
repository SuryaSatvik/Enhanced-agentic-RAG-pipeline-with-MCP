"""
Shared fixtures for the Layer 5 test suite.

``FakeEvidence``/``FakeProvenance`` are plain, dependency-free stand-ins for
Layer 4's real ``Evidence``/``Provenance`` dataclasses. Layer 5's
``evidence_bridge`` is duck-typed on purpose (it never imports Layer 4's
classes), so these fakes are structurally sufficient to exercise the whole
layer without importing Layer 4 or LangGraph's async runtime unnecessarily.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

import pytest


@dataclass
class FakeProvenance:
    server: str = "test-server"
    tool: str = "test-tool"
    source: str = "test-source"
    authority: int = 50


@dataclass
class FakeEvidence:
    id: str = field(default_factory=lambda: f"ev_{uuid.uuid4().hex[:8]}")
    tool: str = "test-tool"
    source: str = "test-source"
    trust_level: str = "data"
    confidence: float = 0.8
    sanitized_content: str = "some fact"
    original_content: str = "some fact"
    provenance: FakeProvenance = field(default_factory=FakeProvenance)
    citation: dict = field(default_factory=dict)
    notes: tuple = ()
    was_sanitized: bool = False


def make_evidence(**overrides: Any) -> FakeEvidence:
    return FakeEvidence(**overrides)


@pytest.fixture
def evidence_factory():
    return make_evidence


@pytest.fixture
def session() -> dict:
    return {"employee_id": "E-00042", "grade": "M3", "session_id": "sess-1"}


def agent_state(
    *,
    query: str = "how many leave days do I have?",
    intent: str = "",
    plan: list[dict] | None = None,
    evidence: list[Any] | None = None,
    execution_history: list[dict] | None = None,
    tool_metrics: list[dict] | None = None,
    session_obj: dict | None = None,
    **extra: Any,
) -> dict:
    base = {
        "session": session_obj or {"employee_id": "E-00042", "grade": "M3"},
        "query": query,
        "intent": intent,
        "plan": plan or [],
        "evidence": evidence or [],
        "execution_history": execution_history or [],
        "tool_metrics": tool_metrics or [],
        "security_events": [],
        "iteration": 1,
        "max_iterations": 8,
        "tokens_used": 10,
        "token_budget": 1000,
        "cost_used": 0.0,
        "cost_budget": 1.0,
        "timestamps": {},
    }
    base.update(extra)
    return base


@pytest.fixture
def agent_state_factory():
    return agent_state


__all__ = ["FakeProvenance", "FakeEvidence", "make_evidence", "agent_state"]
