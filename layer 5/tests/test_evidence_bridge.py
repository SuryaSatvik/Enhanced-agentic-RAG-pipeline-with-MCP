from __future__ import annotations

from src.evidence_bridge import EvidenceBridge


def test_normalizes_valid_evidence(evidence_factory):
    ev = evidence_factory(sanitized_content="fact A", citation={"step": "balance"})
    normalized, rejected = EvidenceBridge().normalize([ev])
    assert len(normalized) == 1
    assert rejected == []
    assert normalized[0].sanitized_content == "fact A"
    assert normalized[0].step == "balance"


def test_rejects_missing_id(evidence_factory):
    ev = evidence_factory(id="")
    normalized, rejected = EvidenceBridge().normalize([ev])
    assert normalized == []
    assert rejected[0]["reason"] == "missing_or_invalid_id"


def test_rejects_non_string_content(evidence_factory):
    ev = evidence_factory(sanitized_content=None)  # type: ignore[arg-type]
    normalized, rejected = EvidenceBridge().normalize([ev])
    assert normalized == []
    assert rejected[0]["reason"] == "missing_or_invalid_sanitized_content"


def test_rejects_command_trust_level(evidence_factory):
    ev = evidence_factory(trust_level="command")
    normalized, rejected = EvidenceBridge().normalize([ev])
    assert normalized == []
    assert rejected[0]["reason"] == "command_trust_evidence_rejected"


def test_rejects_unrecognized_trust_level(evidence_factory):
    ev = evidence_factory(trust_level="mystery")
    normalized, rejected = EvidenceBridge().normalize([ev])
    assert normalized == []
    assert rejected[0]["reason"] == "unrecognized_trust_level"


def test_handles_dict_shaped_evidence():
    raw = {
        "id": "ev_1", "tool": "search", "source": "wiki",
        "trust_level": "data", "confidence": 0.5,
        "sanitized_content": "text", "provenance": {"server": "s1", "authority": 10},
        "citation": {}, "notes": (), "was_sanitized": False,
    }
    normalized, rejected = EvidenceBridge().normalize([raw])
    assert len(normalized) == 1
    assert rejected == []
    assert normalized[0].authority == 10


def test_empty_input_returns_empty():
    normalized, rejected = EvidenceBridge().normalize([])
    assert normalized == []
    assert rejected == []


def test_confidence_clamped(evidence_factory):
    ev = evidence_factory(confidence=5.0)
    normalized, _ = EvidenceBridge().normalize([ev])
    assert normalized[0].confidence == 1.0
