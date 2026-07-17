"""PII / secret redaction.

Purpose: ensure that nothing the gateway logs or audits can become a leak
channel. The :class:`Redactor` masks high-confidence secrets (API keys, bearer
tokens, private-key blocks) and common PII (emails, phone numbers, government
ids) in any string before it is written to a log or audit record.

Scope discipline: this is **ingress-side hygiene for telemetry only**. The
*egress output guard* that scans model answers for leaks is a different control
owned by a later layer (it cannot exist yet — there is no model output to
scan). Keeping that distinction explicit prevents Layer 2 from prematurely
implementing Layer 3 behaviour.

Detection is intentionally deterministic (regex + Shannon-entropy heuristic):
fast, dependency-free, and trivially unit-testable. It errs toward
over-redaction in logs, which is the safe direction.
"""

from __future__ import annotations

import math
import re
from typing import Pattern

# --------------------------------------------------------------------------- #
# Pattern catalogue. Each entry is (label, compiled pattern). Order matters
# only for readability; all patterns are applied.
# --------------------------------------------------------------------------- #
_PATTERNS: list[tuple[str, Pattern[str]]] = [
    ("email", re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")),
    # Bearer / Authorization tokens.
    ("bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{8,}")),
    # Common API-key prefixes (Anthropic, OpenAI, AWS, Slack, GitHub, Google).
    (
        "api_key",
        re.compile(
            r"\b(?:sk-ant-[A-Za-z0-9_\-]{8,}|sk-[A-Za-z0-9]{16,}|"
            r"AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9\-]{8,}|"
            r"gh[pousr]_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{20,})"
        ),
    ),
    # PEM private-key header.
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    # E.164-ish phone numbers (kept conservative to limit false positives).
    ("phone", re.compile(r"\b\+?\d{1,3}[\s\-]?\(?\d{2,4}\)?[\s\-]?\d{3,4}[\s\-]?\d{3,4}\b")),
    # Indian PAN (the corpus is HR/India-centric per the architecture).
    ("pan", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    # Aadhaar-like 12-digit groups.
    ("aadhaar", re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")),
]

_MASK = "[REDACTED:{label}]"

# Tokens that look like high-entropy secrets even without a known prefix.
_LONG_TOKEN = re.compile(r"[A-Za-z0-9+/=_\-]{24,}")


def _shannon_entropy(text: str) -> float:
    """Bits-per-character Shannon entropy. Random secrets score high (>3.5)."""
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


class Redactor:
    """Masks secrets and PII in arbitrary text.

    The implementation is stateless and therefore safe to share as a process
    singleton. It is exposed as a plain class (not a Protocol) because there is
    one obvious correct behaviour; if a future layer needs a smarter redactor it
    can subclass and be injected via :func:`app.dependencies.get_redactor`.
    """

    def __init__(self, *, entropy_threshold: float = 3.5) -> None:
        # Above this bits/char, an opaque long token is treated as a secret.
        self._entropy_threshold = entropy_threshold

    def redact(self, text: str) -> str:
        """Return ``text`` with detected secrets/PII replaced by typed masks."""
        if not text:
            return text
        redacted = text
        for label, pattern in _PATTERNS:
            redacted = pattern.sub(_MASK.format(label=label), redacted)
        # Entropy pass: catch unknown-format secrets that survived the catalogue.
        redacted = _LONG_TOKEN.sub(self._mask_if_secret, redacted)
        return redacted

    def preview(self, text: str, *, max_chars: int = 120) -> str:
        """A short, redacted excerpt safe to store in an audit record.

        Audit records must be useful for triage without becoming a data sink, so
        we redact first, then truncate.
        """
        cleaned = self.redact(text).replace("\n", " ").strip()
        if len(cleaned) <= max_chars:
            return cleaned
        return cleaned[: max_chars - 1] + "…"

    def _mask_if_secret(self, match: re.Match[str]) -> str:
        token = match.group(0)
        if _shannon_entropy(token) >= self._entropy_threshold:
            return _MASK.format(label="secret")
        return token
