"""Logging configuration and request-scoped correlation context.

The access plane uses the standard library :mod:`logging` module configured
once at startup. A :class:`contextvars.ContextVar` carries the per-request
correlation id so any log line emitted while handling a request is
automatically stamped with it — without threading the id through every call.

This is intentionally framework-agnostic: when OpenTelemetry is introduced in a
later layer, the same context var can feed trace/span ids, and the formatter can
be swapped for an OTel-aware one without changing call sites.
"""

from __future__ import annotations

import contextvars
import json
import logging
import sys
from typing import Any

# Request-scoped correlation id. Defaults to "-" outside a request.
request_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id", default="-"
)


class _RequestIdFilter(logging.Filter):
    """Inject the current request id into every log record."""

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        record.request_id = request_id_ctx.get()
        return True


class _JsonFormatter(logging.Formatter):
    """Minimal structured JSON formatter for production log aggregation."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", "-"),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(*, level: str = "INFO", json_logs: bool = False) -> None:
    """Configure the root logger idempotently.

    Args:
        level: Minimum level name (e.g. ``"INFO"``).
        json_logs: When True, emit structured JSON; otherwise human-readable text.
    """
    handler = logging.StreamHandler(stream=sys.stdout)
    handler.addFilter(_RequestIdFilter())

    if json_logs:
        handler.setFormatter(_JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)-8s [%(request_id)s] %(name)s: %(message)s"
            )
        )

    root = logging.getLogger()
    root.handlers.clear()  # idempotent: avoid duplicate handlers on reload
    root.addHandler(handler)
    root.setLevel(level.upper())


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger."""
    return logging.getLogger(name)
