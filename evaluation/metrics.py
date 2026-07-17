"""
metrics.py -- Central metric registry and thin orchestration layer.

This module is the single import surface a notebook or script can use to reach
every metric family without importing each sub-module by hand. It also defines a
small :class:`MetricResult` container and a registry so new metric families can
be plugged in without editing call sites (open/closed principle).

The heavy lifting lives in the focused modules:
  * :mod:`retrieval_metrics`  -- Precision/Recall/MRR/NDCG
  * :mod:`generation_metrics` -- F1/BLEU/ROUGE
  * :mod:`routing_evaluation` -- routing accuracy / latency / confusion matrix
  * :mod:`query_evaluation`   -- per-transformation retrieval comparison
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from dataset_loader import Dataset
import retrieval_metrics
import generation_metrics


@dataclass
class MetricResult:
    """Uniform wrapper for a metric family's output."""

    name: str
    average: dict[str, float] = field(default_factory=dict)
    per_query: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def headline(self) -> dict[str, float]:
        """Return the averaged scores -- the 'headline' numbers for a summary."""
        return self.average


# A registry mapping a family name -> callable(Dataset) -> raw result dict.
# ``routing`` and ``query_transformation`` are registered lazily by their own
# modules' evaluate functions where a Dataset alone is insufficient.
_REGISTRY: dict[str, Callable[[Dataset], dict[str, Any]]] = {
    "retrieval": retrieval_metrics.evaluate_retrieval,
    "generation": generation_metrics.evaluate_generation,
}


def register_metric(name: str, fn: Callable[[Dataset], dict[str, Any]]) -> None:
    """Register a new metric family callable under ``name``."""
    _REGISTRY[name] = fn


def available_metrics() -> list[str]:
    return sorted(_REGISTRY)


def compute(name: str, dataset: Dataset, **kwargs: Any) -> MetricResult:
    """Run a single registered metric family and wrap the result."""
    if name not in _REGISTRY:
        raise KeyError(f"Unknown metric family '{name}'. Available: {available_metrics()}")
    raw = _REGISTRY[name](dataset, **kwargs) if kwargs else _REGISTRY[name](dataset)
    return MetricResult(
        name=name,
        average=raw.get("average", {}),
        per_query=raw.get("per_query", []),
        extra={k: v for k, v in raw.items() if k not in {"average", "per_query"}},
    )


def compute_core(dataset: Dataset) -> dict[str, MetricResult]:
    """Convenience: run the two dataset-only families (retrieval + generation)."""
    return {name: compute(name, dataset) for name in ("retrieval", "generation")}


__all__ = ["MetricResult", "register_metric", "available_metrics", "compute", "compute_core"]
