"""
Real vector store wrapper — the "HNSW vector store" + "embedding service"
modules of the Data & Infra Plane.

PURPOSE
-------
The project already builds a real, persisted Chroma collection (HNSW index)
over the policy PDFs via ``rag_engine.py``, using an Ollama embedding model.
Layer 4's demo/tests use a deterministic in-memory fixture instead (so CI and
offline environments never depend on a local Ollama server). This module
bridges the two: it wraps the *real* collection behind the same small
interface Layer 4's tool backend expects, and degrades gracefully — never
raises — when the embedding backend isn't reachable, so the product still
runs (falling back to the fixture path) on a machine without Ollama running.

RESPONSIBILITY
--------------
* lazily build/open the real Chroma collection (``rag_engine.build_vector_store``)
* run a similarity search and return a small, uniform result shape
* report availability so callers can choose to fall back without surprises

INTERACTION WITH OTHER LAYERS
------------------------------
Consumed by ``integration/real_backends.py`` (Layer 4's tool plane). Never
imported by Layer 4's own package directly — the swap happens at the
integration boundary, so Layer 4's files and tests are untouched.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


@dataclass(frozen=True)
class VectorHit:
    text: str
    source: str
    page: Any
    score: float | None


class RealPolicyVectorStore:
    """Wraps the real, persisted Chroma/HNSW collection over the policy PDFs.

    Construction never raises: any failure (missing ``chromadb``/``langchain_ollama``
    packages, or no reachable Ollama server) is caught and recorded in
    ``self.error``; ``self.available`` becomes ``False`` and every ``search``
    call returns an empty list so callers can fall back cleanly.
    """

    def __init__(self) -> None:
        self.available = False
        self.error: str | None = None
        self._collection = None
        self._doc_count = 0
        self._try_init()

    def _try_init(self) -> None:
        try:
            import rag_engine  # local import: only needed if this path is used

            collection = rag_engine.build_vector_store()
            count = collection.count()
        except Exception as exc:  # pragma: no cover - environment dependent
            self.error = f"{type(exc).__name__}: {exc}"
            return

        if count == 0:
            self.error = "vector collection is empty (no PDFs indexed yet)"
            return

        self._collection = collection
        self._doc_count = count
        self.available = True

    @property
    def doc_count(self) -> int:
        return self._doc_count

    def search(self, query: str, k: int = 5) -> list[VectorHit]:
        if not self.available or self._collection is None:
            return []
        try:
            results = self._collection.query(query_texts=[query], n_results=k)
        except Exception as exc:  # pragma: no cover - environment dependent
            self.error = f"{type(exc).__name__}: {exc}"
            self.available = False
            return []

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = (results.get("distances") or [[]])[0]
        hits: list[VectorHit] = []
        for i, (doc, meta) in enumerate(zip(docs, metas)):
            dist = dists[i] if i < len(dists) else None
            score = None if dist is None else round(1.0 / (1.0 + dist), 4)
            hits.append(VectorHit(
                text=doc, source=meta.get("source", "unknown"),
                page=meta.get("page", "?"), score=score,
            ))
        return hits

    def status(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "doc_count": self._doc_count,
            "error": self.error,
        }


__all__ = ["VectorHit", "RealPolicyVectorStore"]
