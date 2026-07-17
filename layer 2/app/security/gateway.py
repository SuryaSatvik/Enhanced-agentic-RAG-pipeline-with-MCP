"""The security gateway — composition of the Layer 2 controls.

:class:`SecurityGateway` runs the four ingress controls in a deliberate order
and returns exactly one :class:`GatewayDecision` per request. It is pure
application logic: it depends only on the control *Protocols*, holds no FastAPI
or transport types, and never raises to signal a block — it *returns* a decision
that the thin enforcement shim in :mod:`app.dependencies` translates to HTTP.

Order of checks (cheapest and most decisive first):

1. **Rate limit** — O(1), no model call. If exceeded, block immediately; there
   is no point classifying input we are going to reject anyway. A flood cannot
   drive classifier cost.
2. **Input firewall** — the (LLM-backed) injection check. On a HIGH-risk
   injection we block; on a lower-but-present risk we *flag* (forward with an
   annotation) rather than block.
3. **Audit** — every non-trivial outcome is recorded with a redacted preview
   and a correlation id.
"""

from __future__ import annotations

from app.security.audit import AuditSink
from app.security.firewall import InjectionClassifier
from app.security.ratelimit import RateLimiter
from app.security.redaction import Redactor
from app.security.types import (
    AuditEvent,
    BlockReason,
    Decision,
    GatewayDecision,
    RiskLevel,
)
from app.utils.logging import get_logger

logger = get_logger(__name__)


class SecurityGateway:
    """Runs rate-limit, firewall, and audit controls for one chat turn.

    Args:
        rate_limiter: Per-principal request limiter.
        classifier: Injection/abuse classifier (LLM-backed by default).
        audit_sink: Destination for audit events.
        redactor: Used to build log-safe message previews.
        block_risk: Minimum firewall risk that causes a hard block. Risks at or
            above this band block; a present-but-lower risk is flagged.
        audit_allow: When true, successful (allowed) requests are also audited.
    """

    def __init__(
        self,
        *,
        rate_limiter: RateLimiter,
        classifier: InjectionClassifier,
        audit_sink: AuditSink,
        redactor: Redactor,
        block_risk: RiskLevel = RiskLevel.HIGH,
        audit_allow: bool = False,
    ) -> None:
        self._rate_limiter = rate_limiter
        self._classifier = classifier
        self._audit = audit_sink
        self._redactor = redactor
        self._block_risk = block_risk
        self._audit_allow = audit_allow

    async def evaluate(
        self, *, subject: str, session_id: str | None, message: str
    ) -> GatewayDecision:
        """Screen one inbound message and return the gateway's decision."""
        # 1) Rate limit — keyed by principal, not by IP.
        rl = await self._rate_limiter.check(subject)
        if not rl.allowed:
            decision = GatewayDecision(
                decision=Decision.BLOCK,
                block_reason=BlockReason.RATE_LIMITED,
                message="Rate limit exceeded. Please retry shortly.",
                retry_after_seconds=rl.retry_after_seconds,
            )
            self._record(decision, subject, session_id, message, event="rate_limited")
            return decision

        # 2) Input firewall — classify the (untrusted) instruction.
        verdict = await self._classifier.classify(message)

        if verdict.risk >= self._block_risk and verdict.is_injection:
            decision = GatewayDecision(
                decision=Decision.BLOCK,
                verdict=verdict,
                block_reason=BlockReason.INJECTION_DETECTED,
                message="Your message was blocked by the security policy.",
            )
            self._record(decision, subject, session_id, message, event="injection_blocked")
            return decision

        if verdict.risk > RiskLevel.NONE:
            decision = GatewayDecision(
                decision=Decision.FLAG,
                verdict=verdict,
                message="Request forwarded with a security flag.",
            )
            self._record(decision, subject, session_id, message, event="injection_flagged")
            return decision

        # 3) Clean request.
        decision = GatewayDecision(decision=Decision.ALLOW, verdict=verdict)
        if self._audit_allow:
            self._record(decision, subject, session_id, message, event="allowed")
        return decision

    # ----- internals ------------------------------------------------------- #
    def _record(
        self,
        decision: GatewayDecision,
        subject: str,
        session_id: str | None,
        message: str,
        *,
        event: str,
    ) -> None:
        """Emit an audit event with a redacted preview. Best-effort, never raises."""
        verdict = decision.verdict
        detail = self._redactor.preview(message)
        categories = list(verdict.categories) if verdict else []
        self._audit.emit(
            AuditEvent(
                event=event,
                subject=subject,
                session_id=session_id,
                correlation_id=decision.correlation_id,
                decision=decision.decision,
                risk=verdict.risk if verdict else RiskLevel.NONE,
                block_reason=decision.block_reason,
                detail=f"preview={detail!r} categories={categories}",
            )
        )
