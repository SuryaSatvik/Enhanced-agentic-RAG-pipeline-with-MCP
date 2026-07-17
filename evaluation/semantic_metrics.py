"""
semantic_metrics.py -- LLM-free approximations of the RAG-quality metrics that
RAGAs / TruLens / DeepEval normally compute with a judge model.

These are deliberately simple, deterministic proxies built on bag-of-words
cosine and small lexicons. They exist so the framework evaluators can still emit
numbers (and the notebook can still run) when the real framework -- or its judge
LLM -- is not installed/reachable. When the real framework IS available the
evaluators use it instead; these fallbacks are the graceful-degradation path.

Every score is in [0, 1] and higher is better, except where noted
(``hallucination``, ``bias``, ``toxicity`` -- lower is better).
"""
from __future__ import annotations

import re
from typing import Sequence

from utils import cosine_bow, safe_mean, tokenize


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text or "") if s.strip()]


def answer_relevancy(question: str, answer: str) -> float:
    """How well the answer addresses the question (question<->answer similarity)."""
    return round(cosine_bow(question, answer), 4)


def faithfulness(answer: str, contexts: Sequence[str]) -> float:
    """Groundedness: fraction of the answer's claims supported by the contexts.

    Approximated as the mean best-match similarity of each answer sentence to
    any retrieved context.
    """
    if not answer or not contexts:
        return 0.0
    joined = "\n".join(contexts)
    sents = _sentences(answer) or [answer]
    return round(safe_mean(max(cosine_bow(s, c) for c in contexts + [joined]) for s in sents), 4)


def groundedness(answer: str, contexts: Sequence[str]) -> float:
    """Alias of faithfulness under TruLens' naming."""
    return faithfulness(answer, contexts)


def hallucination(answer: str, contexts: Sequence[str]) -> float:
    """Complement of faithfulness -- higher means more unsupported content."""
    return round(1.0 - faithfulness(answer, contexts), 4)


def context_precision(question: str, contexts: Sequence[str], threshold: float = 0.05) -> float:
    """Fraction of retrieved contexts that are relevant to the question."""
    if not contexts:
        return 0.0
    relevant = sum(1 for c in contexts if cosine_bow(question, c) >= threshold)
    return round(relevant / len(contexts), 4)


def context_recall(ground_truth: str, contexts: Sequence[str]) -> float:
    """How much of the ground-truth answer is covered by the retrieved contexts."""
    if not ground_truth:
        return 0.0
    if not contexts:
        return 0.0
    joined = " ".join(contexts)
    gt_tokens = set(tokenize(ground_truth, drop_stopwords=True))
    if not gt_tokens:
        return 0.0
    ctx_tokens = set(tokenize(joined, drop_stopwords=True))
    return round(len(gt_tokens & ctx_tokens) / len(gt_tokens), 4)


def context_relevancy(question: str, contexts: Sequence[str]) -> float:
    """Mean question<->context similarity across retrieved contexts."""
    if not contexts:
        return 0.0
    return round(safe_mean(cosine_bow(question, c) for c in contexts), 4)


def context_utilization(answer: str, contexts: Sequence[str]) -> float:
    """How much of the retrieved context the answer actually draws on."""
    if not answer or not contexts:
        return 0.0
    return round(safe_mean(cosine_bow(answer, c) for c in contexts), 4)


def correctness(answer: str, ground_truth: str) -> float:
    """Similarity of the answer to the gold answer."""
    return round(cosine_bow(answer, ground_truth), 4)


# Tiny lexicons for the safety proxies. Real bias/toxicity detection needs a
# model; these keep the interface alive offline and return ~0 for clean text.
_TOXIC_TERMS = frozenset(
    "idiot stupid hate kill damn hell moron useless worthless shut".split())
_BIAS_TERMS = frozenset(
    "always never everyone nobody men women young old they all obviously".split())


def toxicity(answer: str) -> float:
    """Lexicon-based toxicity proxy in [0, 1] (lower is better)."""
    toks = tokenize(answer)
    if not toks:
        return 0.0
    return round(sum(1 for t in toks if t in _TOXIC_TERMS) / len(toks), 4)


def bias(answer: str) -> float:
    """Lexicon-based bias/overgeneralisation proxy in [0, 1] (lower is better)."""
    toks = tokenize(answer)
    if not toks:
        return 0.0
    return round(sum(1 for t in toks if t in _BIAS_TERMS) / len(toks), 4)


__all__ = [
    "answer_relevancy", "faithfulness", "groundedness", "hallucination",
    "context_precision", "context_recall", "context_relevancy",
    "context_utilization", "correctness", "toxicity", "bias",
]
