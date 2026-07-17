"""Security audit trail.

The audit sink is the gateway's memory: a structured, append-only record of
every security decision. It is separate from the access log (Layer 1's
:class:`RequestContextMiddleware`) because the two answer different questions —
the access log says "a request happened and took N ms"; the audit log says
"principal X was rate-limited / flagged for injection at time T, correlation
id C".

The :class:`AuditSink` Protocol keeps the destination pluggable: today a
structured logger; later a database table, Kafka topic, or SIEM, swapped via
:func:`app.dependencies.get_audit_sink` with no change to the gateway.
"""

from __future__ import annotations

import json
from typing import Protocol, runtime_checkable

from app.security.types import AuditEvent
from app.utils.logging import get_logger

logger = get_logger("audit")


@runtime_checkable
class AuditSink(Protocol):
    """Destination for security :class:`AuditEvent` records."""

    def emit(self, event: AuditEvent) -> None:
        """Persist one audit event. Must never raise into the request path."""
        ...


class LoggingAuditSink:
    """Default sink: writes each event as a single structured JSON line.

    Uses a dedicated ``"audit"`` logger so deployments can route the audit
    stream independently of application logs (e.g. to a write-once bucket).
    Emission is best-effort: a logging failure must not break the request, so
    exceptions are swallowed after being noted.
    """

    def __init__(self, *, channel: str = "audit") -> None:
        self._log = get_logger(channel)

    def emit(self, event: AuditEvent) -> None:
        try:
            self._log.info("security_audit %s", json.dumps(event.to_dict(), default=str))
        except Exception:  # noqa: BLE001 - audit must never break the request path
            logger.exception("Failed to emit audit event (event=%s)", event.event)


class NullAuditSink:
    """No-op sink for tests or environments where auditing is handled upstream."""

    def emit(self, event: AuditEvent) -> None:  # noqa: D401 - intentional no-op
        return None
