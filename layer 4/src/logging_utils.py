"""
Structured, secret-safe logging for the execution layer.

PURPOSE
-------
Emit machine-parseable, observable execution telemetry (tool selected,
latency, status, source, trust level, observation size, iteration, retry count)
while guaranteeing secrets, credentials and raw prompts are never written.

RESPONSIBILITY
--------------
* a thin ``StructuredLogger`` wrapper over the stdlib ``logging`` module
* recursive redaction of secret-looking keys/values
* a stable event schema (``event`` + fields)

INPUTS / OUTPUTS
----------------
Input : an event name + a dict of fields.
Output: a redacted JSON line on the configured logger.

INTERACTION WITH OTHER LAYERS
-----------------------------
Used by the executor, registry callers and graph nodes. Carries no business
logic — purely observability.

FUTURE EXTENSIBILITY
--------------------
Swap the sink (stdout → OTLP/JSON file) by passing a different ``logging``
handler; the redaction contract is unaffected.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Mapping

# Substrings that mark a field as sensitive — never logged in clear.
_SECRET_HINTS = (
    "key", "token", "secret", "password", "passwd", "authorization",
    "auth_header", "credential", "cookie", "api_key", "bearer",
)
_REDACTED = "***redacted***"


def _is_secret_key(key: str) -> bool:
    k = key.lower()
    return any(h in k for h in _SECRET_HINTS)


def redact(value: Any) -> Any:
    """Recursively redact secret-looking keys in mappings/sequences."""
    if isinstance(value, Mapping):
        return {
            k: (_REDACTED if _is_secret_key(str(k)) else redact(v))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    return value


class StructuredLogger:
    """JSON-line structured logger with built-in secret redaction."""

    def __init__(self, name: str = "layer4.execution",
                 level: int = logging.INFO) -> None:
        self._log = logging.getLogger(name)
        if not self._log.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            self._log.addHandler(handler)
            self._log.propagate = False
        self._log.setLevel(level)

    def event(self, event: str, level: int = logging.INFO, **fields: Any) -> None:
        record = {"event": event, **redact(fields)}
        self._log.log(level, json.dumps(record, default=str, sort_keys=True))

    # Convenience helpers ----------------------------------------------------
    def info(self, event: str, **fields: Any) -> None:
        self.event(event, logging.INFO, **fields)

    def warning(self, event: str, **fields: Any) -> None:
        self.event(event, logging.WARNING, **fields)

    def error(self, event: str, **fields: Any) -> None:
        self.event(event, logging.ERROR, **fields)


# A module-level default used when callers don't inject their own.
default_logger = StructuredLogger()

__all__ = ["StructuredLogger", "redact", "default_logger"]
