"""
generation_metrics.py -- Reference-based generation quality metrics.

Compares each generated answer against its ground-truth answer with:

* Token-level F1 (SQuAD-style): precision/recall over shared tokens.
* BLEU: n-gram precision with brevity penalty (uses ``sacrebleu`` if installed,
  otherwise a self-contained BLEU-4 implementation).
* ROUGE-1 / ROUGE-2 / ROUGE-L (uses ``rouge_score`` if installed, otherwise a
  self-contained implementation).

Every external library is optional: if it is not installed, a pure-Python
fallback computes an equivalent score, so the notebook always produces numbers.
Both per-query and corpus-level aggregation are supported, plus a short natural
-language interpretation of each score band.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

from dataset_loader import Dataset
from utils import safe_mean, tokenize


# --------------------------------------------------------------------------- #
# Token F1                                                                     #
# --------------------------------------------------------------------------- #
def token_f1(prediction: str, reference: str) -> dict[str, float]:
    """SQuAD-style token overlap F1, with precision and recall components."""
    pred_toks = tokenize(prediction)
    ref_toks = tokenize(reference)
    if not pred_toks and not ref_toks:
        return {"f1": 1.0, "precision": 1.0, "recall": 1.0}
    if not pred_toks or not ref_toks:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0}
    common = Counter(pred_toks) & Counter(ref_toks)
    overlap = sum(common.values())
    if overlap == 0:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0}
    precision = overlap / len(pred_toks)
    recall = overlap / len(ref_toks)
    f1 = 2 * precision * recall / (precision + recall)
    return {"f1": f1, "precision": precision, "recall": recall}


# --------------------------------------------------------------------------- #
# BLEU                                                                         #
# --------------------------------------------------------------------------- #
def _bleu_fallback(prediction: str, reference: str, max_n: int = 4) -> float:
    """Self-contained sentence BLEU-4 with brevity penalty and +1 smoothing."""
    import math

    pred = tokenize(prediction)
    ref = tokenize(reference)
    if not pred or not ref:
        return 0.0
    precisions: list[float] = []
    for n in range(1, max_n + 1):
        pred_ngrams = Counter(tuple(pred[i:i + n]) for i in range(len(pred) - n + 1))
        ref_ngrams = Counter(tuple(ref[i:i + n]) for i in range(len(ref) - n + 1))
        overlap = sum((pred_ngrams & ref_ngrams).values())
        total = max(sum(pred_ngrams.values()), 1)
        precisions.append((overlap + 1) / (total + 1))  # add-1 smoothing
    geo_mean = math.exp(sum(math.log(p) for p in precisions) / len(precisions))
    bp = 1.0 if len(pred) > len(ref) else math.exp(1 - len(ref) / max(len(pred), 1))
    return bp * geo_mean


def bleu_score(prediction: str, reference: str) -> float:
    """BLEU-4 in [0, 1]. Prefers ``sacrebleu`` when available."""
    try:
        import sacrebleu

        return sacrebleu.sentence_bleu(prediction, [reference]).score / 100.0
    except ImportError:
        return _bleu_fallback(prediction, reference)


# --------------------------------------------------------------------------- #
# ROUGE                                                                        #
# --------------------------------------------------------------------------- #
def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Length of the longest common subsequence (for ROUGE-L)."""
    dp = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        prev = 0
        for j in range(1, len(b) + 1):
            tmp = dp[j]
            dp[j] = prev + 1 if a[i - 1] == b[j - 1] else max(dp[j], dp[j - 1])
            prev = tmp
    return dp[len(b)]


def _rouge_n_fallback(prediction: str, reference: str, n: int) -> float:
    """Recall-oriented ROUGE-N F-measure fallback."""
    pred, ref = tokenize(prediction), tokenize(reference)
    if len(pred) < n or len(ref) < n:
        return 0.0
    pred_ng = Counter(tuple(pred[i:i + n]) for i in range(len(pred) - n + 1))
    ref_ng = Counter(tuple(ref[i:i + n]) for i in range(len(ref) - n + 1))
    overlap = sum((pred_ng & ref_ng).values())
    if overlap == 0:
        return 0.0
    precision = overlap / max(sum(pred_ng.values()), 1)
    recall = overlap / max(sum(ref_ng.values()), 1)
    return 2 * precision * recall / (precision + recall)


def _rouge_l_fallback(prediction: str, reference: str) -> float:
    pred, ref = tokenize(prediction), tokenize(reference)
    if not pred or not ref:
        return 0.0
    lcs = _lcs_length(pred, ref)
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(pred), lcs / len(ref)
    return 2 * precision * recall / (precision + recall)


def rouge_scores(prediction: str, reference: str) -> dict[str, float]:
    """ROUGE-1/2/L F-measures. Prefers ``rouge_score`` when installed."""
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        s = scorer.score(reference, prediction)
        return {"rouge1": s["rouge1"].fmeasure, "rouge2": s["rouge2"].fmeasure,
                "rougeL": s["rougeL"].fmeasure}
    except ImportError:
        return {"rouge1": _rouge_n_fallback(prediction, reference, 1),
                "rouge2": _rouge_n_fallback(prediction, reference, 2),
                "rougeL": _rouge_l_fallback(prediction, reference)}


# --------------------------------------------------------------------------- #
# Interpretation                                                              #
# --------------------------------------------------------------------------- #
def interpret(metric: str, value: float) -> str:
    """One-line qualitative reading of a generation score in [0, 1]."""
    if value >= 0.7:
        band = "strong overlap with the reference"
    elif value >= 0.4:
        band = "moderate overlap -- paraphrasing likely"
    elif value >= 0.2:
        band = "weak overlap -- captures some key terms"
    else:
        band = "little lexical overlap -- verify semantically"
    return f"{metric.upper()}={value:.3f}: {band}."


# --------------------------------------------------------------------------- #
# Aggregation                                                                  #
# --------------------------------------------------------------------------- #
def evaluate_generation(dataset: Dataset) -> dict[str, Any]:
    """Score every record that has both a generated answer and a ground truth.

    Returns per-query rows, corpus-level averages, and interpretations.
    """
    per_query: list[dict[str, Any]] = []
    scored = [r for r in dataset.records
              if r.generated_answer is not None and r.ground_truth_answer]

    for record in scored:
        pred, ref = record.generated_answer or "", record.ground_truth_answer or ""
        f1 = token_f1(pred, ref)
        rouge = rouge_scores(pred, ref)
        per_query.append({
            "id": record.id,
            "question": record.question,
            "f1": round(f1["f1"], 4),
            "precision": round(f1["precision"], 4),
            "recall": round(f1["recall"], 4),
            "bleu": round(bleu_score(pred, ref), 4),
            "rouge1": round(rouge["rouge1"], 4),
            "rouge2": round(rouge["rouge2"], 4),
            "rougeL": round(rouge["rougeL"], 4),
        })

    metric_keys = ["f1", "precision", "recall", "bleu", "rouge1", "rouge2", "rougeL"]
    average = {key: round(safe_mean(r[key] for r in per_query), 4) for key in metric_keys} \
        if per_query else {}
    interpretations = [interpret(k, v) for k, v in average.items()
                       if k in {"f1", "bleu", "rouge1", "rougeL"}]

    return {
        "per_query": per_query,
        "average": average,
        "interpretations": interpretations,
        "num_scored_queries": len(per_query),
        "note": ("No records had both a generated answer and a ground-truth "
                 "answer; generation metrics skipped." if not per_query else ""),
    }


__all__ = ["token_f1", "bleu_score", "rouge_scores", "interpret", "evaluate_generation"]
