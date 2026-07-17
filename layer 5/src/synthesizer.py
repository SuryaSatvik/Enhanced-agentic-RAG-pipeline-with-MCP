"""
Response synthesizer — assembles the final answer from admissible evidence
ONLY. This is the structural hallucination guardrail.

PURPOSE
-------
Turn a ``ValidationReport`` into natural-language text. Every sentence must be
traceable to at least one ``NormalizedEvidence.sanitized_content``. If
evidence is missing, state uncertainty. If evidence conflicts, explain the
conflict. Never invent, never guess, never fill gaps.

RESPONSIBILITY
--------------
* per-intent synthesis strategies (pluggable; unknown intents use a generic
  evidence-concatenation fallback)
* explicit conflict language when ``ValidationReport.has_conflicts``
* explicit insufficiency language when ``not ValidationReport.sufficient``
* never reference evidence outside ``report.admissible``

INPUTS / OUTPUTS
----------------
Input : intent (str | None), ``ValidationReport``, session (trusted dict),
        ``SynthesisPolicy``.
Output: ``SynthesisResult(answer, claim_evidence_map, warnings)``.

DESIGN NOTE
-----------
This mirrors (and generalizes) Layer 4's ``ExecutionNodes._synthesize``
placeholder, without importing or modifying that file. A future LLM-backed
strategy can be registered here as long as it is constrained to
``report.admissible`` and still passes through the ``EgressGuard`` afterward —
the hallucination guarantee is enforced at the interface, not by any one
implementation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol

from .config import SynthesisPolicy
from .evidence_bridge import NormalizedEvidence
from .validators import ValidationReport


# --- evidence text hygiene ---------------------------------------------------
# A retrieved chunk can carry two very different kinds of noise, neither of
# which belongs in a chat answer:
#   1. SCAN ARTEFACTS from OCR'd policy PDFs — a timestamp/filename banner, the
#      image dimensions, the source URL, "1/1" page markers, source labels.
#   2. TOOL / REASONING SCAFFOLDING that leaked into the indexed corpus — ReAct
#      traces ("Thought:/Action:/Observation:"), tool JSON ("# input {...} #
#      output {...}"), MCP/HNSW/efSearch plumbing, and the system's own
#      architecture/few-shot spec text.
# Like a good assistant, the pipeline may READ files and RUN tools, but the
# user should only ever see the finished prose answer — never the plumbing.
# ``clean_evidence_text`` removes artefacts inline; ``prose_only`` then keeps
# only sentences that read like a real answer, dropping any that still smell of
# JSON/tool/architecture scaffolding.
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_IMG_BANNER_RE = re.compile(
    r"\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}\s*(?:am|pm)?\s*"
    r"[\w .()-]*?\.(?:jpg|jpeg|png|gif|pdf)\b(?:\s*\(\d+[x×]\d+\))?",
    re.IGNORECASE,
)
_FILE_DIMS_RE = re.compile(r"\b[\w.-]+\.(?:jpg|jpeg|png|gif|pdf)\b(?:\s*\(\d+[x×]\d+\))?",
                           re.IGNORECASE)
_PAGE_MARK_RE = re.compile(r"\b\d+\s*/\s*\d+\b")
_SOURCE_LABEL_RE = re.compile(
    r"\b(?:signed_policy|employee_db|web_search|hris|filesystem|run_python|source)\s*:\s*",
    re.IGNORECASE,
)
_JSON_BLOB_RE = re.compile(r"\{[^{}]*\}")
_MARKER_RE = re.compile(
    r"#\s*(?:input|output|tool|session context|from oidc|id bound|"
    r"inputSchema|properties)\b[^.\n]*", re.IGNORECASE)
_REACT_RE = re.compile(
    r"\b(?:Thought|Action|Observation|Question|Answer)\s*:", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")

# A sentence containing any of these is scaffolding, not an answer.
_SCAFFOLD_TERMS = (
    "few-shot", "few shot", "exemplar", "react format", "react loop",
    "agentic rag", "confidential engineering", "dynamic source selection",
    "efsearch", "hnsw", "mcp", "inputschema", "input schema", "system prompt",
    "carry_forward_cap", "entitlement_days", "employee_id\"", "\"source\"",
    "vector_search(", "get_leave_balance(", "submit_leave_request(",
    "behaviour specification", "behavior specification", "sub-claim",
    "re-retrieve", "query rewrite", "oidc", "session context", "tool plane",
    "guard node", "safety posture", "the router", "the plan is state",
    "multi-tool", "indirect injection", "malicious tool output", "reason node",
    "planner", "retrieval plane", "observation processor",
)
# Spec-exemplar / heading lines ("Example 1 —", "4.2 Dynamic source selection").
_HEADING_RE = re.compile(r"^\s*(?:example\s+\d+\b|\d+(?:\.\d+)+\s)", re.IGNORECASE)


def clean_evidence_text(text: str) -> str:
    """Strip scan/OCR banners, URLs, filenames, page markers, source labels,
    tool JSON and ReAct markers from a chunk, leaving readable text."""
    if not text:
        return ""
    t = _IMG_BANNER_RE.sub(" ", text)
    t = _URL_RE.sub(" ", t)
    t = _FILE_DIMS_RE.sub(" ", t)
    t = _SOURCE_LABEL_RE.sub(" ", t)
    t = _PAGE_MARK_RE.sub(" ", t)
    t = _MARKER_RE.sub(" ", t)
    t = _REACT_RE.sub(" ", t)
    for _ in range(3):  # collapse nested tool JSON a few levels deep
        new = _JSON_BLOB_RE.sub(" ", t)
        if new == t:
            break
        t = new
    t = _WS_RE.sub(" ", t).strip()
    t = re.sub(r"^[\s.;,:–\-·•]+", "", t)
    return t.strip()


def _looks_like_answer(sentence: str) -> bool:
    """True when a sentence reads like natural-language answer prose rather
    than leftover JSON/tool/architecture scaffolding."""
    s = sentence.strip()
    if len(s.split()) < 4:
        return False
    if _HEADING_RE.match(s):
        return False
    low = s.lower()
    if any(term in low for term in _SCAFFOLD_TERMS):
        return False
    # Residual code/JSON punctuation is a strong scaffolding signal.
    if any(ch in s for ch in "{}[]") or '":' in s or '="' in s:
        return False
    letters = sum(c.isalpha() for c in s)
    if letters < 0.55 * max(len(s), 1):  # mostly digits/symbols → not prose
        return False
    return True


def prose_only(text: str, max_sentences: int = 6, max_chars: int = 900) -> str:
    """Reduce a cleaned chunk to just the sentences that read like an answer,
    capped so the reply stays concise instead of dumping a whole document."""
    cleaned = clean_evidence_text(text)
    if not cleaned:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    kept: list[str] = []
    for s in sentences:
        if _looks_like_answer(s):
            kept.append(s.strip())
        if len(kept) >= max_sentences:
            break
    out = " ".join(kept).strip()
    if len(out) > max_chars:
        out = out[:max_chars].rsplit(" ", 1)[0].rstrip() + "…"
    return out


@dataclass(frozen=True)
class SynthesisResult:
    answer: str
    claim_evidence_map: dict[str, tuple[str, ...]]
    warnings: tuple[str, ...] = ()


class SynthesisStrategy(Protocol):
    def synthesize(
        self, report: ValidationReport, session: Mapping[str, Any], policy: SynthesisPolicy
    ) -> SynthesisResult: ...


def _by_step(report: ValidationReport) -> dict[Any, NormalizedEvidence]:
    """First admissible evidence item per plan step (deterministic order)."""
    out: dict[Any, NormalizedEvidence] = {}
    for e in report.admissible:
        if e.step is not None and e.step not in out:
            out[e.step] = e
    return out


class GenericFallbackStrategy:
    """Used when no intent-specific strategy is registered. Concatenates
    distinct admissible evidence content, grouped by step, with citations
    implied (the CitationBuilder handles the actual citation objects)."""

    def synthesize(
        self, report: ValidationReport, session: Mapping[str, Any], policy: SynthesisPolicy
    ) -> SynthesisResult:
        if report.is_empty:
            message = policy.insufficient_evidence_message
            warnings = ["no_admissible_evidence"]
            if report.quarantined_count:
                message += (
                    " The only matching content contained instruction-like text "
                    "flagged as a possible prompt injection, so it was excluded "
                    "rather than treated as fact."
                )
                warnings.append("quarantined_evidence_only")
            return SynthesisResult(
                answer=message, claim_evidence_map={}, warnings=tuple(warnings),
            )

        parts: list[str] = []
        claim_map: dict[str, tuple[str, ...]] = {}
        warnings: list[str] = []
        seen_content: set[str] = set()

        # Personal/authoritative evidence (the caller's own record, a computed
        # result, an action confirmation) is already clean prose and answers
        # the question directly, so it leads. Document/policy evidence is passed
        # through ``prose_only`` to strip any tool/JSON/architecture scaffolding
        # that leaked into the indexed corpus — the user sees the answer, never
        # the retrieval plumbing.
        _AUTHORITATIVE = {"employee_db", "run_python", "hris"}

        def _add(text: str, ev: NormalizedEvidence, idx: int) -> None:
            if not text:
                return
            key = _WS_RE.sub(" ", text).strip().lower()
            if key in seen_content:
                return
            seen_content.add(key)
            parts.append(text)
            claim_map[f"claim_{idx}"] = (ev.id,)

        for i, ev in enumerate(report.admissible):
            if ev.source in _AUTHORITATIVE:
                _add(clean_evidence_text(ev.sanitized_content), ev, i)
        doc_sentences = 0
        for i, ev in enumerate(report.admissible):
            if ev.source in _AUTHORITATIVE or doc_sentences >= 6:
                continue
            prose = prose_only(ev.sanitized_content,
                               max_sentences=6 - doc_sentences)
            if prose:
                _add(prose, ev, i)
                doc_sentences += len(re.split(r"(?<=[.!?])\s+", prose))

        if report.has_conflicts:
            conflict_bits = []
            for conflict in report.conflicts:
                joined = " ".join(
                    prose_only(content) for content in conflict.contents
                    if prose_only(content)
                )
                if joined:
                    conflict_bits.append(joined)
            if conflict_bits:
                parts.append(policy.conflict_preamble + " " + " ".join(conflict_bits))
                warnings.append("conflicting_evidence_present")

        answer = " ".join(p for p in parts if p).strip()
        if not answer:
            answer = policy.empty_response_fallback
            warnings.append("empty_after_assembly")

        if len(answer) > policy.max_answer_chars:
            answer = answer[: policy.max_answer_chars - 1].rstrip() + "…"
            warnings.append("answer_truncated")

        return SynthesisResult(answer=answer, claim_evidence_map=claim_map,
                               warnings=tuple(warnings))


class AuthoritativeOnlyStrategy:
    """For questions about the caller's own record (leave balance, profile,
    an action confirmation), the answer comes entirely from authoritative
    Employee-DB / compute / HRIS evidence. Policy/document chunks are NOT
    appended — surfacing an unrelated policy passage next to "you have 18 days
    left" is exactly the "random company facts" noise. If for some reason only
    document evidence exists, it degrades to a clean insufficiency message
    rather than dumping that document."""

    _AUTHORITATIVE = {"employee_db", "run_python", "hris"}

    def synthesize(
        self, report: ValidationReport, session: Mapping[str, Any], policy: SynthesisPolicy
    ) -> SynthesisResult:
        parts: list[str] = []
        claim_map: dict[str, tuple[str, ...]] = {}
        seen: set[str] = set()
        for i, ev in enumerate(report.admissible):
            if ev.source not in self._AUTHORITATIVE:
                continue
            text = clean_evidence_text(ev.sanitized_content)
            key = _WS_RE.sub(" ", text).strip().lower()
            if not text or key in seen:
                continue
            seen.add(key)
            parts.append(text)
            claim_map[f"claim_{i}"] = (ev.id,)
        answer = " ".join(parts).strip()
        if not answer:
            return SynthesisResult(
                answer=policy.insufficient_evidence_message,
                claim_evidence_map={}, warnings=("no_authoritative_evidence",))
        return SynthesisResult(answer=answer, claim_evidence_map=claim_map)


class ResponseSynthesizer:
    """Dispatches to a registered per-intent strategy, else the generic
    fallback. Strategies are injected so new intents don't require touching
    this class (open/closed)."""

    def __init__(
        self, strategies: Mapping[str, SynthesisStrategy] | None = None,
        fallback: SynthesisStrategy | None = None,
    ) -> None:
        # Personal / self-scoped intents answer from authoritative evidence only
        # (no policy dump); everything else uses the generic policy-prose path.
        defaults: dict[str, SynthesisStrategy] = {
            "personal_info": AuthoritativeOnlyStrategy(),
            "leave_carryover": AuthoritativeOnlyStrategy(),
            "leave_write": AuthoritativeOnlyStrategy(),
        }
        if strategies:
            defaults.update(strategies)
        self._strategies = defaults
        self._fallback = fallback or GenericFallbackStrategy()

    def register(self, intent: str, strategy: SynthesisStrategy) -> None:
        self._strategies[intent] = strategy

    def synthesize(
        self,
        intent: str | None,
        report: ValidationReport,
        session: Mapping[str, Any],
        policy: SynthesisPolicy,
    ) -> SynthesisResult:
        # Hard invariant, enforced regardless of which strategy runs: nothing
        # may be synthesized from non-admissible evidence. Strategies only
        # ever receive `report`, whose `.admissible` is the sole source.
        strategy = self._strategies.get(intent or "", self._fallback)
        return strategy.synthesize(report, session, policy)


__all__ = [
    "SynthesisResult",
    "SynthesisStrategy",
    "GenericFallbackStrategy",
    "AuthoritativeOnlyStrategy",
    "ResponseSynthesizer",
]
