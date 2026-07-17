"""
Cross-cutting infrastructure (Plane 5 — Data & Infra Plane).

PURPOSE
-------
The five agentic layers (``layer 1`` .. ``layer 5``) each own a slice of
*behaviour*. This package owns the *infrastructure* every layer draws on:
the vector store, the secrets/KMS stand-in, and observability (tracing +
metrics). It sits beside the layers, not inside any one of them — every
layer may import from here, but this package never imports from a layer
(no upward coupling, no layer-to-layer shortcuts).

MODULES
-------
* ``secrets``      — a narrow secrets-manager interface (env-backed by
                      default), so no component reads ``os.environ`` directly.
* ``tracing``       — an in-memory ``Tracer``/``MetricsCollector`` used across
                      the pipeline for spans, counters, and structured events.
* ``vector_store``  — a thin wrapper around the project's real, persisted
                      Chroma/HNSW collection (``rag_engine.py``) with graceful
                      degradation when the local embedding backend (Ollama)
                      isn't running.
"""
from __future__ import annotations

__all__: list[str] = []
