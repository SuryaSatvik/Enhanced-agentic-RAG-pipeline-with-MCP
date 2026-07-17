"""
Exception hierarchy for the Response Synthesis & Egress layer.

PURPOSE
-------
Give every failure mode in this layer a precise, catchable type so nodes can
degrade gracefully (never crash the graph) while still distinguishing "no
evidence" from "malformed evidence" from "egress blocked" in logs and tests.

RESPONSIBILITY
--------------
Pure data: no behaviour beyond carrying a message + optional structured
context. Nothing here raises past ``nodes.py`` — every node catches its own
layer-specific exceptions and converts them into a degraded state patch.
"""
from __future__ import annotations

from typing import Any


class ResponseLayerError(Exception):
    """Base class for all Layer 5 errors."""

    def __init__(self, message: str, **context: Any) -> None:
        super().__init__(message)
        self.message = message
        self.context = context


class MalformedEvidenceError(ResponseLayerError):
    """Raised (and caught locally) when an evidence-like object is unusable."""


class InsufficientEvidenceError(ResponseLayerError):
    """Not a hard failure — used as a structured signal, not to abort the graph."""


class EgressBlockedError(ResponseLayerError):
    """Raised internally to short-circuit a blocked response; always caught."""


class MemoryInterfaceError(ResponseLayerError):
    """A memory backend failed; memory updates are best-effort and never fatal."""


__all__ = [
    "ResponseLayerError",
    "MalformedEvidenceError",
    "InsufficientEvidenceError",
    "EgressBlockedError",
    "MemoryInterfaceError",
]
