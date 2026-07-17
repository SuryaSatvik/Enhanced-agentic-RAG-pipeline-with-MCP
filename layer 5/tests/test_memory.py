from __future__ import annotations

import pytest

from src.memory import InMemoryConversationMemory, MemoryInterfaceError


def test_append_and_get_short_term():
    mem = InMemoryConversationMemory()
    mem.append_turn("s1", {"query": "q1", "answer": "a1"})
    mem.append_turn("s1", {"query": "q2", "answer": "a2"})
    turns = mem.get_short_term("s1")
    assert len(turns) == 2
    assert turns[0]["query"] == "q1"


def test_short_term_capped(monkeypatch=None):
    mem = InMemoryConversationMemory(max_short_term_turns=3)
    for i in range(5):
        mem.append_turn("s1", {"query": f"q{i}"})
    turns = mem.get_short_term("s1")
    assert len(turns) == 3
    assert turns[-1]["query"] == "q4"


def test_isolated_sessions_dont_leak():
    mem = InMemoryConversationMemory()
    mem.append_turn("s1", {"query": "q1"})
    mem.append_turn("s2", {"query": "q2"})
    assert len(mem.get_short_term("s1")) == 1
    assert len(mem.get_short_term("s2")) == 1


def test_update_and_get_summary():
    mem = InMemoryConversationMemory()
    mem.update_summary("s1", "summary text")
    assert mem.get_summary("s1") == "summary text"


def test_record_execution_summary():
    mem = InMemoryConversationMemory()
    mem.record_execution_summary("s1", {"confidence": 0.8})
    summaries = mem.get_execution_summaries("s1")
    assert summaries == [{"confidence": 0.8}]


def test_get_long_term_defaults_empty():
    mem = InMemoryConversationMemory()
    assert mem.get_long_term("unknown-subject") == {}


def test_returned_turns_are_copies_not_references():
    mem = InMemoryConversationMemory()
    mem.append_turn("s1", {"query": "q1"})
    turns = mem.get_short_term("s1")
    turns.append({"query": "sneaky"})
    assert len(mem.get_short_term("s1")) == 1
