"""
Configuration model for the Response Synthesis & Egress layer.

PURPOSE
-------
Make citation policy, confidence thresholds, and egress security patterns
data, not hard-coded branches — mirrors Layer 4's ``config.py`` philosophy
(configuration-driven, open/closed). Swapping the confidence formula's weights
or adding a new secret pattern is a config change.

RESPONSIBILITY
--------------
* Immutable, strongly-typed configuration dataclasses.
* A ``default_config()`` usable out of the box for the offline demo/tests.

INTERACTION WITH OTHER LAYERS
------------------------------
Read only by this layer's own components. No dependency on Layer 4's
``LayerConfig`` — the two configs describe different concerns and are kept
independent so this layer can be deployed/versioned separately.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class CitationPolicy:
    """Controls how citations are built, merged, and required."""

    require_citation_for_facts: bool = True
    merge_duplicate_sources: bool = True
    max_citations: int = 20
    # citation keys considered when deduplicating (order matters for equality)
    dedupe_keys: tuple[str, ...] = ("source", "doc", "url", "id")


@dataclass(frozen=True)
class ConfidencePolicy:
    """Weights for the response-level confidence aggregate (sums to ~1.0)."""

    coverage_weight: float = 0.45
    evidence_confidence_weight: float = 0.35
    conflict_penalty_weight: float = 0.15
    quarantine_penalty_weight: float = 0.05

    low_confidence_threshold: float = 0.4
    high_confidence_threshold: float = 0.75


@dataclass(frozen=True)
class SecurityPolicy:
    """Egress scanning configuration — final gate before text leaves the system.

    SCOPING NOTE
    ------------
    This gate exists to stop the system from *leaking its own secrets or
    identity* (credentials, the system prompt verbatim, fake chat-role tokens).
    It is NOT the place to detect prompt injection in the user's request —
    that is Layer 2's input firewall, which sees the untrusted instruction
    before any tool runs. Scanning the *answer* for injection imperatives
    ("you are now", "ignore previous") produced false positives whenever a
    legitimate policy quote happened to contain those words, so those
    output-side imperative checks were removed. Likewise, the secret pattern
    now only fires on an actual credential *value* (``key: <value>``), not on
    the bare word "password" appearing in an HR/security policy.
    """

    # Only a credential paired with an actual value/token — not the bare word.
    secret_pattern: str = (
        r"(?:\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|private[_-]?key|"
        r"password|passwd)\b\s*[:=]\s*\S{6,}"
        r"|\bbearer\s+[a-z0-9._-]{12,}\b"
        r"|\b(?:sk|pk|ghp|xox[baprs])[-_][a-z0-9]{16,}\b)"
    )
    # Verbatim disclosure of *this* system's own instructions.
    system_prompt_pattern: str = (
        r"(my (operating )?system prompt is|here is my system prompt|"
        r"my (operating )?instructions are as follows|"
        r"you are (a|an) (ai|assistant) (model|system) instructed to)"
    )
    role_token_pattern: str = (
        r"<\|?\s*(?:im_(?:start|end)|system|user|assistant|endoftext)\s*\|?>"
    )
    refusal_message: str = (
        "I can't share system, credential, or internal-reasoning content in "
        "that form."
    )

    def compiled(self) -> dict[str, re.Pattern[str]]:
        return {
            "secret": re.compile(self.secret_pattern, re.IGNORECASE),
            "system_prompt": re.compile(self.system_prompt_pattern, re.IGNORECASE),
            "role_token": re.compile(self.role_token_pattern, re.IGNORECASE),
        }


@dataclass(frozen=True)
class MemoryPolicy:
    """Controls how conversation memory is updated by this layer."""

    enabled: bool = True
    max_short_term_turns: int = 20
    summarize_after_turns: int = 10


@dataclass(frozen=True)
class SynthesisPolicy:
    """Controls answer assembly behaviour."""

    max_answer_chars: int = 4000
    insufficient_evidence_message: str = (
        "I don't have enough verified evidence to answer that fully yet."
    )
    empty_response_fallback: str = (
        "I wasn't able to produce a response from the available evidence."
    )
    conflict_preamble: str = "The available sources disagree on this point:"


@dataclass(frozen=True)
class ResponseConfig:
    """Top-level, immutable configuration bundle for Layer 5."""

    citation: CitationPolicy = field(default_factory=CitationPolicy)
    confidence: ConfidencePolicy = field(default_factory=ConfidencePolicy)
    security: SecurityPolicy = field(default_factory=SecurityPolicy)
    memory: MemoryPolicy = field(default_factory=MemoryPolicy)
    synthesis: SynthesisPolicy = field(default_factory=SynthesisPolicy)


def default_config() -> ResponseConfig:
    """The out-of-the-box configuration used by the demo and test harness."""
    return ResponseConfig()


__all__ = [
    "CitationPolicy",
    "ConfidencePolicy",
    "SecurityPolicy",
    "MemoryPolicy",
    "SynthesisPolicy",
    "ResponseConfig",
    "default_config",
]
