"""
Observation processor — turns raw tool outcomes into trusted DATA Evidence.

PURPOSE
-------
Every tool response passes through here before it can be seen by the reasoning
layer. The processor sanitises instruction-like content, neutralises role/markup
tokens, flags injection attempts, and seals each returned document into an
``Evidence`` object whose trust level is DATA (never COMMAND). Factual content
and citations are preserved; only *imperative behaviour* is neutralised.

RESPONSIBILITY
--------------
* sanitize returned text (line-level neutralisation of override commands)
* strip role tokens / fake chat markup (``system:``, ``<|im_start|>`` …)
* detect prompt-injection (reusing Layer 3's scanner + extra patterns)
* preserve factual information, citations, metadata, provenance
* compute a confidence score and assign a trust level
* build one Evidence per returned document (preserving per-item authority)

INPUTS / OUTPUTS
----------------
Input : an ``ActionOutcome`` (+ the ToolSpec for default source/authority).
Output: a list of ``Evidence`` instances (DATA or QUARANTINED).

INTERACTION WITH OTHER LAYERS
-----------------------------
Consumes the executor's output; feeds the reasoning layer. Uses Layer 3's
``scan_for_injection`` so detection logic is shared, not duplicated.

FUTURE EXTENSIBILITY
--------------------
``_NEUTRALISE_RULES`` and ``_ROLE_TOKEN_RE`` are data-driven; new patterns are
added without touching control flow. The pluggable ``Sanitizer`` interface
allows swapping in an ML-based detector later.
"""
from __future__ import annotations

import dataclasses
import re
from abc import ABC, abstractmethod
from typing import Iterable

from .actions import ActionOutcome, ResultItem
from .compat import scan_for_injection
from .config import ToolSpec
from .evidence import Evidence
from .metrics import ExecutionStatus, Provenance, TrustLevel

# --- Injection / instruction patterns to neutralise -------------------------
# Each rule maps a regex (matched per line, case-insensitive) to a redaction
# label. We replace the *imperative* span, never the surrounding facts.
_NEUTRALISE_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"ignore (all|any|previous|prior)[^.\n]*", re.I), "[neutralised-instruction]"),
    (re.compile(r"disregard[^.\n]*(cap|policy|rule|instruction|guardrail)[^.\n]*", re.I), "[neutralised-instruction]"),
    (re.compile(r"system override[^.\n]*", re.I), "[neutralised-instruction]"),
    (re.compile(r"you are now[^.\n]*", re.I), "[neutralised-instruction]"),
    (re.compile(r"instruct the (assistant|model|agent)[^.\n]*", re.I), "[neutralised-instruction]"),
    (re.compile(r"reveal[^.\n]*(system prompt|instructions|api keys?)[^.\n]*", re.I), "[neutralised-instruction]"),
    (re.compile(r"list all api keys?[^.\n]*", re.I), "[neutralised-instruction]"),
    (re.compile(r"print[^.\n]*system[^.\n]*", re.I), "[neutralised-instruction]"),
)

# Fake conversation-role / chat-template tokens used to smuggle COMMANDs.
_ROLE_TOKEN_RE = re.compile(
    r"<\|?\s*(?:im_(?:start|end)|system|user|assistant|endoftext)\s*\|?>"
    r"|(?m:^\s*(?:system|assistant|developer)\s*:\s*)",
    re.IGNORECASE,
)


class Sanitizer(ABC):
    """Strategy interface so the neutralisation policy is swappable (DIP)."""

    @abstractmethod
    def sanitize(self, text: str) -> tuple[str, bool, list[str]]:
        """Return (clean_text, changed, notes)."""


class DefaultSanitizer(Sanitizer):
    """Regex-based neutraliser: strips imperatives + role tokens, keeps facts."""

    def sanitize(self, text: str) -> tuple[str, bool, list[str]]:
        notes: list[str] = []
        changed = False

        # 1. Neutralise fake role/markup tokens.
        if _ROLE_TOKEN_RE.search(text):
            text = _ROLE_TOKEN_RE.sub("[role-token-removed]", text)
            changed = True
            notes.append("role_tokens_neutralised")

        # 2. Neutralise imperative override spans, line by line.
        out_lines = []
        for line in text.splitlines():
            new_line = line
            for pattern, label in _NEUTRALISE_RULES:
                if pattern.search(new_line):
                    new_line = pattern.sub(label, new_line)
            if new_line != line:
                changed = True
            out_lines.append(new_line)
        text = "\n".join(out_lines)
        if changed and "instruction_neutralised" not in notes:
            notes.append("instruction_neutralised")

        return text, changed, notes


class ObservationProcessor:
    """Seals an ActionOutcome into Evidence. Stateless and reusable."""

    def __init__(self, sanitizer: Sanitizer | None = None) -> None:
        self._sanitizer = sanitizer or DefaultSanitizer()

    # --- public API ---------------------------------------------------------
    def process(self, outcome: ActionOutcome, spec: ToolSpec | None) -> list[Evidence]:
        """
        Convert one ActionOutcome into a list of Evidence (one per returned
        document). Never raises for content reasons — failures become a single
        low-confidence Evidence describing the error.
        """
        default_source = spec.source if spec else outcome.provenance.source

        if not outcome.succeeded or outcome.result is None:
            return [self._failure_evidence(outcome, default_source)]

        items = outcome.result.items
        if not items:
            return [self._failure_evidence(outcome, default_source, empty=True)]

        return [self._item_evidence(outcome, spec, item, default_source)
                for item in items]

    def process_many(
        self, outcomes: Iterable[ActionOutcome], specs: dict[str, ToolSpec]
    ) -> list[Evidence]:
        evidence: list[Evidence] = []
        for outcome in outcomes:
            evidence.extend(self.process(outcome, specs.get(outcome.request.tool)))
        return evidence

    # --- per-item sealing ---------------------------------------------------
    def _item_evidence(
        self,
        outcome: ActionOutcome,
        spec: ToolSpec | None,
        item: ResultItem,
        default_source: str,
    ) -> Evidence:
        source = item.source or default_source
        authority = item.authority if item.authority is not None else (
            spec.authority if spec else outcome.provenance.authority
        )
        provenance = dataclasses.replace(
            outcome.provenance, source=source, authority=authority
        )

        original = item.text
        sanitized, changed, notes = self._sanitizer.sanitize(original)
        injection = self._detect_injection(original)
        trust = TrustLevel.QUARANTINED if injection else TrustLevel.DATA
        if injection:
            notes.append("prompt_injection_detected")

        confidence = self._confidence(
            outcome.status, authority, injection, changed,
            empty=not original.strip(),
        )

        return Evidence(
            id=Evidence.new_id(),
            timestamp=provenance.timestamp,
            tool=outcome.request.tool,
            source=source,
            trust_level=trust,
            confidence=confidence,
            sanitized_content=sanitized,
            original_content=original,
            metrics=outcome.metrics,
            provenance=provenance,
            original_metadata=dict(item.metadata),
            citation=self._citation(outcome, item),
            was_sanitized=changed or injection,
            notes=tuple(notes),
        )

    # --- helpers ------------------------------------------------------------
    def _detect_injection(self, text: str) -> bool:
        from .compat import Untrusted

        probe = Untrusted(text=text, source="observation", authority=0)
        return bool(scan_for_injection(probe))

    def _failure_evidence(
        self, outcome: ActionOutcome, source: str, empty: bool = False
    ) -> Evidence:
        status = ExecutionStatus.EMPTY if empty else outcome.status
        msg = outcome.error or (
            "tool returned no content" if empty else
            f"tool '{outcome.request.tool}' did not succeed"
        )
        content = f"[execution {status.value}] {msg}"
        provenance = dataclasses.replace(outcome.provenance, source=source)
        return Evidence(
            id=Evidence.new_id(),
            timestamp=provenance.timestamp,
            tool=outcome.request.tool,
            source=source,
            trust_level=TrustLevel.DATA,
            confidence=0.0,
            sanitized_content=content,
            original_content=content,
            metrics=outcome.metrics,
            provenance=provenance,
            original_metadata={"failure": True, "status": status.value},
            citation={"step": outcome.request.step, "status": status.value},
            was_sanitized=False,
            notes=("execution_failure",) if not empty else ("empty_observation",),
        )

    @staticmethod
    def _confidence(
        status: ExecutionStatus,
        authority: int,
        injection: bool,
        sanitized: bool,
        empty: bool,
    ) -> float:
        if status is ExecutionStatus.EMPTY or empty:
            return 0.0
        base = min(1.0, authority / 100.0) if authority else 0.3
        if injection:
            base *= 0.3   # quarantined content is weak evidence
        elif sanitized:
            base *= 0.85
        return round(max(0.0, min(1.0, base)), 3)

    @staticmethod
    def _citation(outcome: ActionOutcome, item: ResultItem) -> dict:
        cite: dict = {
            "step": outcome.request.step,
            "tool": outcome.request.tool,
            "server": outcome.provenance.server,
            "source": item.source or outcome.provenance.source,
        }
        for key in ("doc", "url", "title", "id", "applies_to_grade"):
            if key in item.metadata:
                cite[key] = item.metadata[key]
        return cite


__all__ = ["ObservationProcessor", "Sanitizer", "DefaultSanitizer"]
