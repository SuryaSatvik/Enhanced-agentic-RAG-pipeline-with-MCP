"""
routing_evaluation.py -- Evaluate the Agentic RAG router / intent classifier.

The system routes each query to an intent (``leave_carryover``, ``leave_write``,
``disclosure_probe``, ``generic`` ...) via Layer 3's ``classify``. This module
measures how well routing matches the gold intents in the dataset:

* Routing accuracy          -- fraction of queries routed to the correct intent.
* Per-class precision/recall -- from the confusion matrix.
* Confusion matrix          -- gold vs predicted intent counts.
* Latency                   -- routing/inference latency distribution.
* Routing consistency       -- stability of the decision under paraphrase.

Routing predictions come from the pipeline adapter (which uses the real Layer-3
classifier when available, else a faithful regex mirror). Nothing here modifies
the router.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

from dataset_loader import Dataset
from query_evaluation import gen_multiquery
from utils import safe_mean


def _confusion_matrix(pairs: Sequence[tuple[str, str]]) -> tuple[list[str], dict[str, dict[str, int]]]:
    """Build a gold-vs-predicted confusion matrix from (gold, pred) pairs."""
    labels = sorted({g for g, _ in pairs} | {p for _, p in pairs})
    matrix = {g: {p: 0 for p in labels} for g in labels}
    for gold, pred in pairs:
        matrix[gold][pred] += 1
    return labels, matrix


def _per_class_prf(labels: list[str], matrix: dict[str, dict[str, int]]) -> dict[str, dict[str, float]]:
    """Per-class precision, recall and F1 derived from the confusion matrix."""
    out: dict[str, dict[str, float]] = {}
    for label in labels:
        tp = matrix[label][label]
        fn = sum(matrix[label][p] for p in labels) - tp
        fp = sum(matrix[g][label] for g in labels) - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        out[label] = {"precision": round(precision, 4), "recall": round(recall, 4),
                      "f1": round(f1, 4), "support": tp + fn}
    return out


def evaluate_routing(dataset: Dataset, adapter: Any = None) -> dict[str, Any]:
    """Evaluate routing accuracy, confusion matrix, per-class PRF and latency.

    Uses each record's ``predicted_intent`` (filled by the adapter during
    inference). If an ``adapter`` is supplied and predictions are missing, they
    are computed on the fly. Only records with a gold ``intent`` are scored.
    """
    scored = [r for r in dataset.records if r.intent]
    if not scored:
        return {"note": "No records had a gold 'intent'; routing evaluation skipped.",
                "accuracy": None, "per_query": [], "confusion_matrix": {}}

    pairs: list[tuple[str, str]] = []
    per_query: list[dict[str, Any]] = []
    for r in scored:
        pred = r.predicted_intent
        if pred is None and adapter is not None:
            pred = adapter.route(r.question)
            r.predicted_intent = pred
        pred = pred or "generic"
        correct = pred == r.intent
        pairs.append((r.intent, pred))
        per_query.append({
            "id": r.id, "question": r.question, "gold_intent": r.intent,
            "predicted_intent": pred, "correct": correct,
            "latency_ms": r.latency_ms,
        })

    accuracy = safe_mean(1.0 if p["correct"] else 0.0 for p in per_query)
    labels, matrix = _confusion_matrix(pairs)
    per_class = _per_class_prf(labels, matrix)

    latencies = [p["latency_ms"] for p in per_query if p["latency_ms"] is not None]
    latency_stats = {
        "mean_ms": round(safe_mean(latencies), 3),
        "min_ms": round(min(latencies), 3) if latencies else None,
        "max_ms": round(max(latencies), 3) if latencies else None,
        "p50_ms": round(sorted(latencies)[len(latencies) // 2], 3) if latencies else None,
    }

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(safe_mean(c["f1"] for c in per_class.values()), 4),
        "labels": labels,
        "confusion_matrix": matrix,
        "per_class": per_class,
        "per_query": per_query,
        "latency": latency_stats,
        "num_scored_queries": len(per_query),
    }


def evaluate_routing_consistency(dataset: Dataset, adapter, n_variants: int = 3) -> dict[str, Any]:
    """Measure routing stability: does the router assign the same intent to
    paraphrases of a query? Returns the mean fraction of variants that match the
    original query's routing decision."""
    scored = [r for r in dataset.records if r.intent]
    rows: list[dict[str, Any]] = []
    for r in scored:
        base = adapter.route(r.question)
        variants = gen_multiquery(r.question, n=n_variants)
        preds = [adapter.route(v) for v in variants] or [base]
        agree = safe_mean(1.0 if p == base else 0.0 for p in preds)
        rows.append({"id": r.id, "base_intent": base, "consistency": round(agree, 4),
                     "variant_intents": preds})
    return {
        "mean_consistency": round(safe_mean(x["consistency"] for x in rows), 4) if rows else None,
        "per_query": rows,
    }


__all__ = ["evaluate_routing", "evaluate_routing_consistency"]
