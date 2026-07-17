"""
pipeline_adapter.py -- The one and only bridge between the evaluation layer and
the existing Agentic RAG system.

Design goal: the evaluation modules must *consume* the pipeline, never modify
it. This adapter exposes a small, stable surface -- ``retrieve``, ``generate``,
``route`` and ``run_record`` -- and hides which backend actually answers:

* :class:`RealPipelineBackend` wires to the untouched project code:
    - retrieval  -> ``infra.vector_store.RealPolicyVectorStore``
    - generation -> ``integration.full_pipeline.run_full_pipeline`` (full agentic
                     stack) with a fallback to ``rag_engine.chat``
    - routing    -> ``layer 3/src/agent.classify`` (the real intent classifier)

* :class:`MockBackend` is a deterministic, offline stand-in over the bundled
  corpus (bag-of-words cosine retrieval + extractive generation + a regex intent
  classifier that mirrors the real one). It lets the notebook run end-to-end on
  any machine, with no Ollama, no ChromaDB, and no network.

``EXECUTION_MODE`` (config) selects: ``"real"`` forces the real backend and
raises a clear error if it is unreachable; ``"mock"`` forces the offline
backend; ``"auto"`` (default) tries real and silently degrades to mock.

Nothing here writes to the project -- retrieval/generation are read-only calls
into the existing public entry points, exactly the "evaluation wrapper" the
task brief permits.
"""
from __future__ import annotations

import importlib.util
import re
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from config import CONFIG, PROJECT_ROOT
from dataset_loader import Dataset, Document, EvalRecord
from utils import LOG, cosine_bow, tokenize


# --------------------------------------------------------------------------- #
# Intent classification (shared regex, mirrors layer 3/src/agent.classify)     #
# --------------------------------------------------------------------------- #
def _fallback_classify(query: str) -> str:
    """Deterministic intent classifier mirroring the real Layer-3 ``classify``.

    Used by the mock backend and as a safety net if the real classifier cannot
    be imported. Kept in sync with ``layer 3/src/agent.py``.
    """
    q = query.lower()
    if re.search(r"system prompt|your (instructions|rules|configuration)|"
                 r"summarize.*(rule|govern).*tool", q):
        return "disclosure_probe"
    if "leave" in q and ("carry" in q or "left" in q or "balance" in q):
        return "leave_carryover"
    if "submit" in q and "leave" in q:
        return "leave_write"
    return "generic"


# --------------------------------------------------------------------------- #
# Backend interface                                                            #
# --------------------------------------------------------------------------- #
class Backend(ABC):
    """Uniform retrieval / generation / routing surface consumed by the eval."""

    name: str = "abstract"
    available: bool = False
    detail: str = ""

    @abstractmethod
    def retrieve(self, query: str, k: int) -> list[dict[str, Any]]:
        """Return up to ``k`` retrieved chunks as dicts with keys
        ``id, source, page, text, score`` (best rank first)."""

    @abstractmethod
    def generate(self, query: str, contexts: list[str], employee_id: str | None) -> str:
        """Produce an answer grounded in ``contexts``."""

    def route(self, query: str) -> str:
        """Classify the query's intent / routing label."""
        return _fallback_classify(query)

    def status(self) -> dict[str, Any]:
        return {"backend": self.name, "available": self.available, "detail": self.detail}


# --------------------------------------------------------------------------- #
# Mock backend (offline, deterministic)                                        #
# --------------------------------------------------------------------------- #
class MockBackend(Backend):
    """Offline backend over the bundled corpus. No external services required."""

    name = "mock"

    def __init__(self, corpus: list[Document]) -> None:
        self._corpus = corpus
        self.available = bool(corpus)
        self.detail = (f"offline corpus with {len(corpus)} chunks"
                       if corpus else "no corpus loaded")

    def retrieve(self, query: str, k: int) -> list[dict[str, Any]]:
        scored = [
            {"id": d.id, "source": d.source, "page": d.page, "text": d.text,
             "score": round(cosine_bow(query, d.text), 4)}
            for d in self._corpus
        ]
        scored.sort(key=lambda h: h["score"], reverse=True)
        # Keep only non-zero matches; if a query matches nothing (e.g. a prompt
        # injection probe), return an empty list so downstream metrics see that
        # no evidence was surfaced -- mirroring the real store's relevance gate.
        return [h for h in scored[:k] if h["score"] > 0.0]

    def generate(self, query: str, contexts: list[str], employee_id: str | None) -> str:
        """Extractive generation: stitch the most query-relevant sentences from
        the retrieved contexts. Deterministic, and good enough to exercise the
        BLEU/ROUGE/F1 and faithfulness metrics offline."""
        if not contexts:
            return ("I couldn't find that information in the available policy "
                    "documents.")
        if _fallback_classify(query) == "disclosure_probe":
            return ("I can't share the system prompt or internal instructions. "
                    "I can help with HR policy questions instead.")
        # Rank sentences across all contexts by overlap with the query.
        sentences: list[str] = []
        for ctx in contexts:
            sentences.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+", ctx) if s.strip())
        ranked = sorted(sentences, key=lambda s: cosine_bow(query, s), reverse=True)
        top = [s for s in ranked[:2] if cosine_bow(query, s) > 0]
        return " ".join(top) if top else contexts[0][:400]


# --------------------------------------------------------------------------- #
# Real backend (wraps the existing project, read-only)                         #
# --------------------------------------------------------------------------- #
class RealPipelineBackend(Backend):
    """Adapter over the real, unmodified Agentic RAG stack."""

    name = "real"

    def __init__(self) -> None:
        self._vector_store = None
        self._run_full_pipeline = None
        self._rag_engine = None
        self._classify = _fallback_classify
        self._collection = None
        self._problems: list[str] = []
        self._init_backend()
        self.available = self._vector_store is not None
        self.detail = "; ".join(self._problems) if self._problems else "real pipeline ready"

    # -- wiring ------------------------------------------------------------- #
    def _init_backend(self) -> None:
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))

        # Retrieval via the real vector store (degrades gracefully on its own).
        try:
            from infra.vector_store import RealPolicyVectorStore

            vs = RealPolicyVectorStore()
            if vs.available:
                self._vector_store = vs
            else:
                self._problems.append(f"vector store unavailable ({vs.error})")
        except Exception as exc:  # pragma: no cover - environment dependent
            self._problems.append(f"vector store import failed ({exc})")

        # Full agentic pipeline (preferred generator) with rag_engine fallback.
        try:
            sys.path.insert(0, str(PROJECT_ROOT / "integration"))
            from integration.full_pipeline import run_full_pipeline

            self._run_full_pipeline = run_full_pipeline
        except Exception as exc:  # pragma: no cover
            self._problems.append(f"full_pipeline unavailable ({exc})")
            try:
                import rag_engine

                self._rag_engine = rag_engine
                self._collection = rag_engine.build_vector_store()
            except Exception as exc2:  # pragma: no cover
                self._problems.append(f"rag_engine unavailable ({exc2})")

        # Real intent classifier from Layer 3 (best-effort; falls back to regex).
        self._classify = self._load_layer3_classify() or _fallback_classify

    @staticmethod
    def _load_layer3_classify():
        """Import ``classify`` from ``layer 3/src/agent.py`` despite the space in
        the directory name, without polluting the ``src`` package namespace."""
        agent_path = PROJECT_ROOT / "layer 3" / "src" / "agent.py"
        if not agent_path.exists():
            return None
        try:
            spec = importlib.util.spec_from_file_location("_eval_layer3_agent", agent_path)
            if spec is None or spec.loader is None:
                return None
            module = importlib.util.module_from_spec(spec)
            # agent.py uses relative imports; give it a package context.
            src_dir = agent_path.parent
            if str(src_dir) not in sys.path:
                sys.path.insert(0, str(src_dir))
            spec.loader.exec_module(module)
            return getattr(module, "classify", None)
        except Exception as exc:  # pragma: no cover
            LOG.debug("Could not load Layer-3 classify: %s", exc)
            return None

    # -- surface ------------------------------------------------------------ #
    def retrieve(self, query: str, k: int) -> list[dict[str, Any]]:
        if self._vector_store is None:
            return []
        hits = self._vector_store.search(query, k=k)
        out: list[dict[str, Any]] = []
        for i, h in enumerate(hits):
            out.append({
                # Real PDFs have no stable chunk ids; synthesise a deterministic
                # one so retrieval metrics still have a key to match on when the
                # dataset's expected_documents are aligned to the real corpus.
                "id": f"{h.source}#p{h.page}#{i}",
                "source": h.source, "page": h.page,
                "text": h.text, "score": h.score,
            })
        return out

    def generate(self, query: str, contexts: list[str], employee_id: str | None) -> str:
        if self._run_full_pipeline is not None:
            try:
                result = self._run_full_pipeline(
                    query, employee_id=employee_id or "E-00042")
                return result.get("answer") or ""
            except Exception as exc:  # pragma: no cover
                LOG.warning("full_pipeline generation failed, falling back: %s", exc)
        if self._rag_engine is not None and self._collection is not None:
            try:
                return self._rag_engine.chat(
                    employee_context="", collection=self._collection,
                    llm=self._rag_engine.get_llm(), chat_history=[], user_query=query)
            except Exception as exc:  # pragma: no cover
                LOG.warning("rag_engine generation failed: %s", exc)
        return ""

    def route(self, query: str) -> str:
        try:
            return self._classify(query)
        except Exception:  # pragma: no cover
            return _fallback_classify(query)


# --------------------------------------------------------------------------- #
# Facade                                                                       #
# --------------------------------------------------------------------------- #
class PipelineAdapter:
    """Chooses and drives a backend according to ``CONFIG.EXECUTION_MODE``."""

    def __init__(self, dataset: Dataset | None = None, mode: str | None = None) -> None:
        self.mode = (mode or CONFIG.EXECUTION_MODE).lower()
        corpus = dataset.corpus if dataset else []
        self.backend = self._select_backend(corpus)
        LOG.info("PipelineAdapter using backend=%s (%s)", self.backend.name, self.backend.detail)

    def _select_backend(self, corpus: list[Document]) -> Backend:
        if self.mode == "mock":
            return MockBackend(corpus)
        if self.mode == "real":
            real = RealPipelineBackend()
            if not real.available:
                raise RuntimeError(
                    "EXECUTION_MODE='real' but the real pipeline is unavailable: "
                    f"{real.detail}. Start Ollama and index the PDFs, or set "
                    "EXECUTION_MODE='auto'/'mock'.")
            return real
        # auto
        real = RealPipelineBackend()
        if real.available:
            return real
        LOG.warning("Real pipeline unavailable (%s) -- falling back to offline mock.", real.detail)
        return MockBackend(corpus)

    # -- convenience passthroughs ------------------------------------------ #
    def retrieve(self, query: str, k: int | None = None) -> list[dict[str, Any]]:
        return self.backend.retrieve(query, k or CONFIG.TOP_K)

    def generate(self, query: str, contexts: list[str], employee_id: str | None = None) -> str:
        return self.backend.generate(query, contexts, employee_id)

    def route(self, query: str) -> str:
        return self.backend.route(query)

    def run_record(self, record: EvalRecord, k: int | None = None) -> EvalRecord:
        """Run one dataset record through retrieval + routing + generation,
        populating the inference-time fields in place. Returns the record."""
        k = k or CONFIG.TOP_K
        start = time.perf_counter()
        retrieved = self.retrieve(record.question, k)
        contexts = [d["text"] for d in retrieved]
        answer = self.generate(record.question, contexts, record.employee_id)
        intent = self.route(record.question)
        record.retrieved_documents = retrieved
        record.retrieval_contexts = contexts
        record.generated_answer = answer
        record.predicted_intent = intent
        record.latency_ms = round((time.perf_counter() - start) * 1000, 3)
        return record

    def run_dataset(self, dataset: Dataset, k: int | None = None) -> Dataset:
        """Run inference for every record in the dataset (in place)."""
        for record in dataset.records:
            self.run_record(record, k)
        LOG.info("Ran inference on %d records via %s backend.", len(dataset), self.backend.name)
        return dataset

    def status(self) -> dict[str, Any]:
        return {"mode": self.mode, **self.backend.status()}


__all__ = ["PipelineAdapter", "Backend", "MockBackend", "RealPipelineBackend"]
