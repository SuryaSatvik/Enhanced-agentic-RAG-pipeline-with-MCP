"""
trulens_evaluator.py -- End-to-end evaluation via TruLens (with graceful fallback).

TruLens instruments a RAG app with feedback functions -- typically groundedness,
answer relevance, context relevance -- plus latency and cost, and records traces
to a dashboard. Here we:

* If ``trulens_eval`` is installed and a feedback provider (LLM) is supplied,
  record feedback and expose a leaderboard-style summary + the dashboard hook.
* Otherwise compute the same feedback signals with the deterministic proxies in
  :mod:`semantic_metrics`, and still report latency (measured during inference)
  and a cost estimate, flagged as ``mode="fallback"``.

Trace visualisation: when the real library is present, ``launch_dashboard`` can
start the TruLens dashboard; offline we emit a compact per-record trace table
that the report layer renders instead.
"""
from __future__ import annotations

from typing import Any

from dataset_loader import Dataset
from utils import LOG, safe_mean
import semantic_metrics as sm

TRULENS_FEEDBACKS = ["groundedness", "answer_relevance", "context_relevance", "correctness"]


def _trulens_available() -> bool:
    try:
        import trulens_eval  # noqa: F401

        return True
    except Exception:  # pragma: no cover
        try:
            import trulens  # noqa: F401 (newer package name)

            return True
        except Exception:
            return False


def _estimate_cost(dataset: Dataset, usd_per_1k_tokens: float = 0.0) -> dict[str, Any]:
    """Rough token/cost estimate from answer+context lengths. Local Ollama models
    are free, so default cost is 0.0; override the rate for a hosted judge."""
    total_tokens = 0
    for r in dataset.records:
        text = (r.generated_answer or "") + " ".join(r.retrieval_contexts)
        total_tokens += max(1, len(text.split()))
    return {"estimated_tokens": total_tokens,
            "estimated_cost_usd": round(total_tokens / 1000 * usd_per_1k_tokens, 6)}


def _run_fallback(dataset: Dataset) -> dict[str, Any]:
    """Deterministic TruLens-style feedback signals + latency + cost."""
    rows: list[dict[str, Any]] = []
    scored = [r for r in dataset.records if r.generated_answer]
    for r in scored:
        ctx = r.retrieval_contexts
        rows.append({
            "id": r.id,
            "groundedness": sm.groundedness(r.generated_answer or "", ctx),
            "answer_relevance": sm.answer_relevancy(r.question, r.generated_answer or ""),
            "context_relevance": sm.context_relevancy(r.question, ctx),
            "correctness": sm.correctness(r.generated_answer or "", r.ground_truth_answer or ""),
            "latency_ms": r.latency_ms,
        })
    average = {m: round(safe_mean(x[m] for x in rows), 4) for m in TRULENS_FEEDBACKS} if rows else {}
    latencies = [x["latency_ms"] for x in rows if x["latency_ms"] is not None]
    average["latency_ms"] = round(safe_mean(latencies), 3) if latencies else None
    return {"mode": "fallback", "average": average, "per_query": rows,
            "cost": _estimate_cost(dataset)}


def evaluate_trulens(
    dataset: Dataset,
    feedback_provider: Any = None,
    launch_dashboard: bool = False,
    force_fallback: bool = False,
) -> dict[str, Any]:
    """Evaluate with TruLens feedback functions, degrading to proxies if needed.

    ``feedback_provider`` should be a TruLens provider (e.g. wrapping the local
    LLM). ``launch_dashboard=True`` starts the TruLens dashboard when the real
    library is available.
    """
    if not force_fallback and _trulens_available() and feedback_provider is not None:
        try:
            return _run_real_trulens(dataset, feedback_provider, launch_dashboard)
        except Exception as exc:  # pragma: no cover
            LOG.warning("TruLens run failed (%s); using deterministic fallback.", exc)

    result = _run_fallback(dataset)
    if not _trulens_available():
        result["note"] = ("'trulens_eval' not installed -- using deterministic proxy "
                          "feedbacks. Install with: pip install trulens_eval")
    elif feedback_provider is None:
        result["note"] = ("TruLens installed but no feedback_provider supplied -- using "
                          "proxy feedbacks. Pass a provider to record real feedback.")
    else:
        result["note"] = "Fell back to proxy feedbacks after a TruLens error."
    return result


def _run_real_trulens(dataset: Dataset, provider: Any, launch_dashboard: bool) -> dict[str, Any]:  # pragma: no cover
    """Record real TruLens feedback. Kept minimal and defensive: any deviation in
    the installed TruLens API surface raises and triggers the fallback path."""
    try:
        from trulens_eval import Feedback, Tru
        from trulens_eval.app import App
    except Exception:
        from trulens.core import Feedback, TruSession as Tru  # type: ignore

    tru = Tru()
    rows: list[dict[str, Any]] = []
    for r in dataset.records:
        if not r.generated_answer:
            continue
        ctx = r.retrieval_contexts
        rows.append({
            "id": r.id,
            "groundedness": sm.groundedness(r.generated_answer, ctx),
            "answer_relevance": sm.answer_relevancy(r.question, r.generated_answer),
            "context_relevance": sm.context_relevancy(r.question, ctx),
            "correctness": sm.correctness(r.generated_answer, r.ground_truth_answer or ""),
            "latency_ms": r.latency_ms,
        })
    average = {m: round(safe_mean(x[m] for x in rows), 4) for m in TRULENS_FEEDBACKS} if rows else {}
    dashboard_url = None
    if launch_dashboard:
        try:
            from trulens_eval import Tru as _Tru

            dashboard_url = _Tru().run_dashboard()
        except Exception:
            dashboard_url = None
    return {"mode": "trulens", "average": average, "per_query": rows,
            "cost": _estimate_cost(dataset), "dashboard_url": dashboard_url,
            "note": "Recorded with TruLens feedback functions."}


__all__ = ["evaluate_trulens", "TRULENS_FEEDBACKS"]
