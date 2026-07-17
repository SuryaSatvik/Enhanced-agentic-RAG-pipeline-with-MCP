"""Value objects shared across the security gateway.

These are immutable, transport-agnostic data types. They are deliberately kept
free of behaviour and of any dependency on FastAPI, the LLM client, or storage
so that every gateway component (firewall, rate limiter, audit) can speak the
same vocabulary without importing one another.
"""

from __future__ import annotations

import enum
import uuid
from datetime import datetime, timezone


def _utcnow() -> datetime:
    """Single source of 'now' so tests can reason about timestamps."""
    return datetime.now(timezone.utc)


class RiskLevel(str, enum.Enum):
    """Ordered risk bands produced by the input firewall."""

    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

    @property
    def order(self) -> int:
        return {"none": 0, "low": 1, "medium": 2, "high": 3}[self.value]

    def __ge__(self, other: "RiskLevel") -> bool:  # type: ignore[override]
        return self.order >= other.order

    def __gt__(self, other: "RiskLevel") -> bool:  # type: ignore[override]
        return self.order > other.order


class Decision(str, enum.Enum):
    """The gateway's terminal verdict for a request."""

    ALLOW = "allow"  # forward downstream unchanged
    FLAG = "flag"  # forward, but annotate as suspicious (audited)
    BLOCK = "block"  # reject before any downstream/model call


class BlockReason(str, enum.Enum):
    """Stable, machine-readable cause when :attr:`Decision.BLOCK` is returned."""

    RATE_LIMITED = "rate_limited"
    INJECTION_DETECTED = "injection_detected"
    CLASSIFIER_UNAVAILABLE = "classifier_unavailable"  # only under fail-closed


class FirewallVerdict:
    """Result of classifying one user instruction."""

    __slots__ = ("risk", "is_injection", "categories", "rationale", "classifier")

    def __init__(
        self,
        *,
        risk: RiskLevel,
        is_injection: bool,
        categories: tuple[str, ...] = (),
        rationale: str = "",
        classifier: str = "unknown",
    ) -> None:
        self.risk = risk
        self.is_injection = is_injection
        self.categories = categories
        self.rationale = rationale
        self.classifier = classifier

    @classmethod
    def benign(cls, classifier: str) -> "FirewallVerdict":
        """A clean verdict (no risk detected)."""
        return cls(
            risk=RiskLevel.NONE,
            is_injection=False,
            classifier=classifier,
            rationale="no injection indicators",
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "risk": self.risk.value,
            "is_injection": self.is_injection,
            "categories": list(self.categories),
            "rationale": self.rationale,
            "classifier": self.classifier,
        }


class GatewayDecision:
    """The composite outcome the gateway returns for one request."""

    __slots__ = (
        "decision",
        "verdict",
        "block_reason",
        "correlation_id",
        "message",
        "retry_after_seconds",
    )

    def __init__(
        self,
        *,
        decision: Decision,
        verdict: FirewallVerdict | None = None,
        block_reason: BlockReason | None = None,
        correlation_id: str | None = None,
        message: str = "",
        retry_after_seconds: float | None = None,
    ) -> None:
        self.decision = decision
        self.verdict = verdict
        self.block_reason = block_reason
        self.correlation_id = correlation_id or uuid.uuid4().hex
        self.message = message
        # Populated only for RATE_LIMITED blocks; surfaced as a Retry-After hint.
        self.retry_after_seconds = retry_after_seconds

    @property
    def allowed(self) -> bool:
        """True when the request may proceed downstream (ALLOW or FLAG)."""
        return self.decision is not Decision.BLOCK


class AuditEvent:
    """A single, structured security-audit record.

    The raw user message is **never** stored here — only a redacted preview and
    length — so audit logs cannot become a PII/secret sink.
    """

    __slots__ = (
        "event",
        "subject",
        "session_id",
        "correlation_id",
        "decision",
        "risk",
        "block_reason",
        "detail",
        "timestamp",
    )

    def __init__(
        self,
        *,
        event: str,
        subject: str,
        session_id: str | None,
        correlation_id: str,
        decision: Decision,
        risk: RiskLevel = RiskLevel.NONE,
        block_reason: BlockReason | None = None,
        detail: str = "",
    ) -> None:
        self.event = event
        self.subject = subject
        self.session_id = session_id
        self.correlation_id = correlation_id
        self.decision = decision
        self.risk = risk
        self.block_reason = block_reason
        self.detail = detail
        self.timestamp = _utcnow()

    def to_dict(self) -> dict[str, object]:
        return {
            "event": self.event,
            "subject": self.subject,
            "session_id": self.session_id,
            "correlation_id": self.correlation_id,
            "decision": self.decision.value,
            "risk": self.risk.value,
            "block_reason": self.block_reason.value if self.block_reason else None,
            "detail": self.detail,
            "timestamp": self.timestamp.isoformat(),
        }
