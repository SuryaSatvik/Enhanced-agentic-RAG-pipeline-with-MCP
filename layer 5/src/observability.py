"""
Structured, secret-safe logging + execution-summary assembly.

PURPOSE
-------
Give this layer the same observability contract Layer 4 established
(``layer 4/src/logging_utils.py``): JSON-line structured events with
recursive secret redaction. Duplicated locally (not imported from Layer 4) so
this layer has zero import dependency on Layer 4 internals beyond the
duck-typed evidence it already reads via ``evidence_bridge``.

RESPONSIBILITY
--------------
* ``ResponseLogger`` — thin wrapper over stdlib ``logging`` with redaction.
* ``ExecutionSummaryBuilder`` — turns raw telemetry (durations, node list,
  tool list, failures, retries, memory ops, citation/confidence stats) into
  an ``ExecutionSummary``.

INPUTS / OUTPUTS
----------------
Input : event name + fields (logger); telemetry dict (summary builder).
Output: redacted JSON log lines; an immutable ``ExecutionSummary``.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Mapping

from .response import ExecutionSummary

_SECRET_HINTS = (
    "key", "token", "secret", "password", "passwd", "authorization",
    "auth_header", "credential", "cookie", "api_key", "bearer",
)
_REDACTED = "***redacted***"


def _is_secret_key(key: str) -> bool:
    return any(h in key.lower() for h in _SECRET_HINTS)


def redact(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: (_REDACTED if _is_secret_key(str(k)) else redact(v))
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    return value


class ResponseLogger:
    """JSON-line structured logger with built-in secret redaction."""

    def __init__(self, name: str = "layer5.response", level: int = logging.INFO) -> None:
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

    def info(self, event: str, **fields: Any) -> None:
        self.event(event, logging.INFO, **fields)

    def warning(self, event: str, **fields: Any) -> None:
        self.event(event, logging.WARNING, **fields)

    def error(self, event: str, **fields: Any) -> None:
        self.event(event, logging.ERROR, **fields)


default_logger = ResponseLogger()


class ExecutionSummaryBuilder:
    """Assembles the final ``ExecutionSummary`` from collected telemetry."""

    def build(
        self,
        *,
        duration_ms: float,
        nodes_executed: list[str],
        tools_executed: list[str],
        iterations: int,
        tokens_used: int,
        cost_used: float,
        failures: list[str],
        retries: int,
        retrieval_hits: int,
        retrieval_misses: int,
        citation_count: int,
        confidence: float,
        termination_reason: str,
        memory_operations: list[str],
    ) -> ExecutionSummary:
        return ExecutionSummary(
            duration_ms=round(duration_ms, 3),
            nodes_executed=tuple(nodes_executed),
            tools_executed=tuple(sorted(set(tools_executed))),
            iterations=iterations,
            tokens_used=tokens_used,
            cost_used=round(cost_used, 6),
            failures=tuple(failures),
            retries=retries,
            retrieval_hits=retrieval_hits,
            retrieval_misses=retrieval_misses,
            citation_count=citation_count,
            confidence=confidence,
            termination_reason=termination_reason,
            memory_operations=tuple(memory_operations),
        )


__all__ = ["ResponseLogger", "redact", "default_logger", "ExecutionSummaryBuilder"]
