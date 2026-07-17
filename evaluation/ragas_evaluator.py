"""
ragas_evaluator.py -- End-to-end evaluation via RAGAs (with graceful fallback).

RAGAs scores a RAG system on faithfulness, answer relevancy, context precision,
context recall, context utilization and context relevancy using an LLM judge and
an embedding model. Both are optional here:

* If ``ragas`` is installed AND a judge LLM/embeddings can be configured, we run
  the real metrics.
* Otherwise we fall back to the deterministic proxies in
  :mod:`semantic_metrics`, clearly flagged as ``mode="fallback"`` so results are
  never silently mistaken for judge-scored numbers.

Either way the output shape is identical, so the notebook and the report layer
treat RAGAs uniformly regardless of what is installed.
"""
from __future__ import annotations

from typing import Any

from dataset_loader import Dataset
from utils import LOG, safe_mean
import semantic_metrics as sm

# RAGAs metric names we report (subset supported by the fallback too).
RAGAS_METRICS = [
    "faithfulness", "answer_relevancy", "context_precision",
    "context_recall", "context_utilization", "context_relevancy",
]


def _ragas_available() -> bool:
    try:
        import ragas  # noqa: F401
        import datasets  # noqa: F401  (ragas builds a HF Dataset)

        return True
    except Exception:  # pragma: no cover - environment dependent
        return False


def _run_real_ragas(dataset: Dataset, judge_llm: Any, judge_embeddings: Any) -> dict[str, Any]:
    """Run the genuine RAGAs metrics. Requires a configured judge + embeddings."""
    from datasets import Dataset as HFDataset
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness, answer_relevancy, context_precision,
        context_recall, context_utilization, context_relevancy,
    )

    rows = [r for r in dataset.records if r.generated_answer and r.retrieval_contexts]
    hf = HFDataset.from_dict({
        "question": [r.question for r in rows],
        "answer": [r.generated_answer for r in rows],
        "contexts": [r.retrieval_contexts for r in rows],
        "ground_truth": [r.ground_truth_answer or "" for r in rows],
    })
    metrics = [faithfulness, answer_relevancy, context_precision,
               context_recall, context_utilization, context_relevancy]
    result = evaluate(hf, metrics=metrics, llm=judge_llm, embeddings=judge_embeddings)
    scores = {k: round(float(v), 4) for k, v in result.items()}
    return {"mode": "ragas", "average": scores, "per_query": result.to_pandas().to_dict("records")}


def _run_fallback(dataset: Dataset) -> dict[str, Any]:
    """Deterministic proxy of the RAGAs metric suite (no LLM judge required)."""
    rows: list[dict[str, Any]] = []
    scored = [r for r in dataset.records if r.generated_answer]
    for r in scored:
        ctx = r.retrieval_contexts
        rows.append({
            "id": r.id,
            "faithfulness": sm.faithfulness(r.generated_answer or "", ctx),
            "answer_relevancy": sm.answer_relevancy(r.question, r.generated_answer or ""),
            "context_precision": sm.context_precision(r.question, ctx),
            "context_recall": sm.context_recall(r.ground_truth_answer or "", ctx),
            "context_utilization": sm.context_utilization(r.generated_answer or "", ctx),
            "context_relevancy": sm.context_relevancy(r.question, ctx),
        })
    average = {m: round(safe_mean(x[m] for x in rows), 4) for m in RAGAS_METRICS} if rows else {}
    return {"mode": "fallback", "average": average, "per_query": rows}


def evaluate_ragas(
    dataset: Dataset,
    judge_llm: Any = None,
    judge_embeddings: Any = None,
    force_fallback: bool = False,
) -> dict[str, Any]:
    """Evaluate the dataset with RAGAs, degrading to proxy metrics when needed.

    Pass a configured ``judge_llm`` and ``judge_embeddings`` (e.g. LangChain
    wrappers over the local Ollama models) to run the real metrics. Without them
    the deterministic fallback is used.
    """
    result: dict[str, Any]
    if not force_fallback and _ragas_available() and judge_llm is not None:
        try:
            result = _run_real_ragas(dataset, judge_llm, judge_embeddings)
            result["note"] = "Scored with the real RAGAs metrics."
            return result
        except Exception as exc:  # pragma: no cover
            LOG.warning("RAGAs run failed (%s); using deterministic fallback.", exc)

    result = _run_fallback(dataset)
    if not _ragas_available():
        result["note"] = ("'ragas' not installed -- using deterministic proxy metrics. "
                          "Install with: pip install ragas datasets")
    elif judge_llm is None:
        result["note"] = ("RAGAs installed but no judge LLM provided -- using proxy metrics. "
                          "Pass judge_llm/judge_embeddings to run the real suite.")
    else:
        result["note"] = "Fell back to proxy metrics after a RAGAs error."
    return result


__all__ = ["evaluate_ragas", "RAGAS_METRICS"]
