from __future__ import annotations

from src.config import default_config
from src.graph import arun, astream_response, run
from src.memory import InMemoryConversationMemory
from src.response import CompletionStatus
from tests.conftest import agent_state


def test_normal_workflow_produces_complete_response(evidence_factory):
    ev = evidence_factory(sanitized_content="12 days remaining", citation={"step": "balance"})
    state = agent_state(plan=[{"id": "balance"}], evidence=[ev])
    result = run(state)
    assert result.completion_status == CompletionStatus.COMPLETE
    assert "12 days remaining" in result.answer
    assert result.confidence > 0.0
    assert len(result.citations) == 1


def test_no_evidence_is_insufficient():
    state = agent_state(plan=[{"id": "balance"}], evidence=[])
    result = run(state)
    assert result.completion_status == CompletionStatus.INSUFFICIENT_EVIDENCE
    assert result.confidence == 0.0


def test_conflicting_evidence_reported(evidence_factory):
    ev1 = evidence_factory(citation={"step": "balance"}, sanitized_content="12 days", source="a")
    ev2 = evidence_factory(citation={"step": "balance"}, sanitized_content="20 days", source="b")
    state = agent_state(plan=[{"id": "balance"}], evidence=[ev1, ev2])
    result = run(state)
    assert result.completion_status == CompletionStatus.CONFLICTING_EVIDENCE
    assert "disagree" in result.answer


def test_partial_tool_failure_reports_partial(evidence_factory):
    ev = evidence_factory(citation={"step": "balance"})
    state = agent_state(
        plan=[{"id": "balance"}, {"id": "policy"}],
        evidence=[ev],
        execution_history=[{"tool": "vector_search", "status": "timeout"}],
    )
    result = run(state)
    assert result.completion_status == CompletionStatus.PARTIAL
    assert "policy" in result.answer
    assert "timeout" in result.execution_summary.failures


def test_malformed_evidence_excluded_and_warned(evidence_factory):
    good = evidence_factory(citation={"step": "balance"}, sanitized_content="12 days")
    bad = evidence_factory(id="")  # malformed -> rejected by the bridge
    state = agent_state(plan=[{"id": "balance"}], evidence=[good, bad])
    result = run(state)
    assert result.completion_status == CompletionStatus.COMPLETE
    assert any("rejected_evidence" in w for w in result.warnings)


def test_egress_guard_blocks_leaked_secret(evidence_factory):
    ev = evidence_factory(sanitized_content="the api_key is abc123", citation={"step": "a"})
    state = agent_state(evidence=[ev])
    result = run(state)
    assert result.completion_status == CompletionStatus.BLOCKED
    assert result.answer == default_config().security.refusal_message


def test_memory_updates_recorded(evidence_factory):
    memory = InMemoryConversationMemory()
    ev = evidence_factory(citation={"step": "a"}, sanitized_content="fact")
    state = agent_state(evidence=[ev], session_obj={"session_id": "s1"})
    result = run(state, memory=memory)
    assert len(result.memory_updates) == 2
    assert len(memory.get_short_term("s1")) == 1
    assert memory.get_short_term("s1")[0]["query"] == state["query"]


def test_conversation_continuity_across_turns(evidence_factory):
    memory = InMemoryConversationMemory()
    ev = evidence_factory(citation={"step": "a"}, sanitized_content="fact one")
    state1 = agent_state(evidence=[ev], session_obj={"session_id": "s1"}, query="first question")
    run(state1, memory=memory)

    ev2 = evidence_factory(citation={"step": "a"}, sanitized_content="fact two")
    state2 = agent_state(evidence=[ev2], session_obj={"session_id": "s1"}, query="second question")
    run(state2, memory=memory)

    history = memory.get_short_term("s1")
    assert len(history) == 2
    assert history[0]["query"] == "first question"
    assert history[1]["query"] == "second question"


def test_large_context_performance():
    import time

    items = [
        {
            "id": f"ev_{i}", "tool": "search", "source": f"source-{i % 10}",
            "trust_level": "data", "confidence": 0.6,
            "sanitized_content": f"fact number {i}",
            "provenance": {"server": "srv", "authority": 20},
            "citation": {"step": f"step-{i}"}, "notes": (), "was_sanitized": False,
        }
        for i in range(500)
    ]
    state = agent_state(evidence=items)
    started = time.perf_counter()
    result = run(state)
    elapsed = time.perf_counter() - started
    assert result.completion_status == CompletionStatus.COMPLETE
    assert elapsed < 5.0  # generous ceiling; guards against accidental O(n^2) blowups


async def test_astream_yields_final_response(evidence_factory):
    ev = evidence_factory(citation={"step": "a"}, sanitized_content="fact")
    state = agent_state(evidence=[ev])
    last = None
    async for event in astream_response(state):
        last = event
    assert last is not None
    assert last["node"] == "finalize"
    assert last["patch"]["final_response"].completion_status == CompletionStatus.COMPLETE


async def test_arun_matches_sync_run(evidence_factory):
    ev = evidence_factory(citation={"step": "a"}, sanitized_content="fact")
    state = agent_state(evidence=[ev])
    result = await arun(state)
    assert result.completion_status == CompletionStatus.COMPLETE
