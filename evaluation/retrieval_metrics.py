"""
retrieval_metrics.py -- Rank-aware retrieval quality metrics.

Implements the standard IR metrics at configurable cut-offs K:

* Precision@K -- fraction of the top-K retrieved that are relevant.
* Recall@K    -- fraction of all relevant documents found in the top-K.
* MRR         -- Mean Reciprocal Rank of the first relevant hit.
* NDCG@K      -- Normalised Discounted Cumulative Gain (binary relevance).

All functions take an ordered list of retrieved document ids (best rank first)
and a set/list of relevant ("gold") ids. The module produces per-query scores,
averaged scores, and a tidy list-of-rows table suitable for CSV export or a
DataFrame. Pure Python, no third-party dependency.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

from config import CONFIG
from dataset_loader import Dataset
from utils import safe_mean


# --------------------------------------------------------------------------- #
# Primitive metrics                                                            #
# --------------------------------------------------------------------------- #
def precision_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Precision@K. Denominator is K (or fewer if fewer were retrieved)."""
    rel = set(relevant)
    if k <= 0:
        return 0.0
    top = retrieved[:k]
    if not top:
        return 0.0
    hits = sum(1 for d in top if d in rel)
    return hits / len(top)


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Recall@K. Returns 1.0 when there are no relevant docs (nothing to miss)."""
    rel = set(relevant)
    if not rel:
        return 1.0
    top = set(retrieved[:k])
    return len(top & rel) / len(rel)


def reciprocal_rank(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    """Reciprocal rank of the first relevant document (0.0 if none present)."""
    rel = set(relevant)
    for idx, doc in enumerate(retrieved, start=1):
        if doc in rel:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Binary-relevance NDCG@K. IDCG uses the ideal ranking of min(|rel|, k)
    relevant docs. Returns 1.0 when there are no relevant docs."""
    rel = set(relevant)
    if not rel:
        return 1.0
    dcg = 0.0
    for i, doc in enumerate(retrieved[:k], start=1):
        if doc in rel:
            dcg += 1.0 / math.log2(i + 1)
    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


# --------------------------------------------------------------------------- #
# Aggregation over a dataset                                                   #
# --------------------------------------------------------------------------- #
def evaluate_retrieval(
    dataset: Dataset,
    k_values: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute retrieval metrics for every record with expected documents.

    Returns a dict with three keys:
      ``per_query``  -- one row per query (id + each metric at each K)
      ``average``    -- mean of each metric across queries
      ``k_values``   -- the K cut-offs used

    Records without ``expected_documents`` are skipped (there is no gold set to
    score against), and a clear note is included if none qualify.
    """
    k_values = list(k_values or CONFIG.K_VALUES)
    per_query: list[dict[str, Any]] = []

    scored_records = [r for r in dataset.records if r.expected_documents]
    for record in scored_records:
        retrieved = record.retrieved_ids
        relevant = record.expected_documents
        row: dict[str, Any] = {"id": record.id, "question": record.question,
                               "num_relevant": len(relevant),
                               "num_retrieved": len(retrieved)}
        for k in k_values:
            row[f"precision@{k}"] = round(precision_at_k(retrieved, relevant, k), 4)
            row[f"recall@{k}"] = round(recall_at_k(retrieved, relevant, k), 4)
            row[f"ndcg@{k}"] = round(ndcg_at_k(retrieved, relevant, k), 4)
        row["mrr"] = round(reciprocal_rank(retrieved, relevant), 4)
        per_query.append(row)

    average: dict[str, float] = {}
    if per_query:
        metric_keys = [key for key in per_query[0] if key not in
                       {"id", "question", "num_relevant", "num_retrieved"}]
        for key in metric_keys:
            average[key] = round(safe_mean(r[key] for r in per_query), 4)

    return {
        "per_query": per_query,
        "average": average,
        "k_values": k_values,
        "num_scored_queries": len(per_query),
        "note": ("No records had expected_documents; retrieval metrics skipped."
                 if not per_query else ""),
    }


def curve_data(result: dict[str, Any], metric: str = "precision") -> dict[int, float]:
    """Extract a ``{K: mean_score}`` mapping for plotting a metric-vs-K curve."""
    avg = result.get("average", {})
    return {k: avg.get(f"{metric}@{k}", 0.0) for k in result.get("k_values", [])}


__all__ = ["precision_at_k", "recall_at_k", "reciprocal_rank", "ndcg_at_k",
           "evaluate_retrieval", "curve_data"]
