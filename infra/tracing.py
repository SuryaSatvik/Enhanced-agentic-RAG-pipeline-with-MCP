"""
Tracing + metrics — cross-cutting observability (Plane 5).

PURPOSE
-------
Every layer already does its own *local* structured logging (Layer 4's
``logging_utils``, Layer 5's ``observability``). This module gives the
*whole pipeline* a single, in-process trace of how a turn moved across
planes — one span per stage (gateway, orchestration/execution, synthesis) —
plus simple counters, so a UI or test can show/assert the shape of a run
without parsing log lines.

RESPONSIBILITY
--------------
* ``Tracer`` — a context-manager-based span recorder (name, start, end,
  duration, attributes, status).
* ``MetricsCollector`` — counters and gauges keyed by name.
* Both are process-local and in-memory; swap in an OpenTelemetry exporter
  later without changing any call site (the context-manager contract stays
  the same).

INTERACTION WITH OTHER LAYERS
------------------------------
Used by ``integration/full_pipeline.py`` to wrap each plane's call. Never
imported by an individual layer's own package — layers stay observable
through their own local logging; this is the cross-cutting view *above* them.
"""
from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass
class Span:
    name: str
    start: float
    end: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    error: str | None = None

    @property
    def duration_ms(self) -> float:
        if self.end is None:
            return 0.0
        return (self.end - self.start) * 1000.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "duration_ms": round(self.duration_ms, 3),
            "status": self.status,
            "error": self.error,
            "attributes": dict(self.attributes),
        }


class Tracer:
    """In-memory span recorder. One instance per pipeline run (not global) so
    concurrent turns/tests never share state."""

    def __init__(self) -> None:
        self.spans: list[Span] = []

    @contextlib.contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[Span]:
        s = Span(name=name, start=time.perf_counter(), attributes=dict(attributes))
        self.spans.append(s)
        try:
            yield s
        except Exception as exc:
            s.status = "error"
            s.error = str(exc)
            raise
        finally:
            s.end = time.perf_counter()

    def to_list(self) -> list[dict[str, Any]]:
        return [s.to_dict() for s in self.spans]

    @property
    def total_duration_ms(self) -> float:
        return round(sum(s.duration_ms for s in self.spans), 3)


class MetricsCollector:
    """Simple counters/gauges; process-local, in-memory."""

    def __init__(self) -> None:
        self._counters: dict[str, int] = {}
        self._gauges: dict[str, float] = {}

    def increment(self, name: str, by: int = 1) -> None:
        self._counters[name] = self._counters.get(name, 0) + by

    def set_gauge(self, name: str, value: float) -> None:
        self._gauges[name] = value

    def snapshot(self) -> dict[str, Any]:
        return {"counters": dict(self._counters), "gauges": dict(self._gauges)}


__all__ = ["Span", "Tracer", "MetricsCollector"]
