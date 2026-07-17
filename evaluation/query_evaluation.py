"""
query_evaluation.py -- Evaluate query-transformation strategies.

The base Agentic RAG system retrieves on the raw query. This module implements
five well-known query-enhancement strategies as **evaluation-time wrappers**
around the existing retriever (it never edits the retriever itself) and measures
each against the baseline:

* MultiQuery        -- fan out to paraphrased variants, union the results.
                       Metrics: recall improvement, document diversity.
* Step-back         -- ask a more general question first for broader context.
                       Metrics: context improvement, downstream answer quality.
* Decomposition     -- split a compound question into sub-questions.
                       Metrics: retrieval coverage, answer completeness.
* HyDE              -- retrieve using a hypothetical answer document.
                       Metrics: hypothetical-doc quality, retrieval improvement.
* RAG-Fusion        -- multi-query + Reciprocal Rank Fusion of the rankings.
                       Metrics: ranking improvement vs baseline retrieval.

Query generation uses the pipeline's LLM when one is available (passed in as an
``llm_fn``); otherwise it uses deterministic, dependency-free heuristics so the
comparison still runs fully offline. Either way the *retriever under test* is the
real one, so the deltas reflect the effect of the transformation, not the mock.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Sequence

from config import CONFIG
from dataset_loader import Dataset, EvalRecord
from retrieval_metrics import recall_at_k, ndcg_at_k, reciprocal_rank
from utils import jaccard, safe_mean, tokenize, STOP_WORDS

# A generator turns a query into text (variants or a pseudo-doc). Real LLM
# optional; the heuristics below are the default.
LLMFn = Callable[[str], str]

# Light domain synonym map: expands lexical coverage so paraphrase variants can
# surface corpus chunks the raw query misses under bag-of-words retrieval.
_SYNONYMS: dict[str, list[str]] = {
    "leave": ["time off", "vacation", "holiday", "absence"],
    "carry": ["carry forward", "roll over", "carryover"],
    "reimbursement": ["claim", "expense", "allowance"],
    "notice": ["resignation notice", "separation"],
    "wfh": ["work from home", "remote work"],
    "eligible": ["entitled", "qualify"],
    "sick": ["medical", "illness"],
    "travel": ["business trip", "expenses"],
    "maternity": ["parental", "childbirth"],
}


def _salient(query: str) -> list[str]:
    """Content words of a query (stopwords removed), order preserved."""
    return [t for t in tokenize(query) if t not in STOP_WORDS and len(t) > 2]


# --------------------------------------------------------------------------- #
# Query generators (heuristic defaults; LLM-backed when llm_fn provided)       #
# --------------------------------------------------------------------------- #
def gen_multiquery(query: str, n: int = 3, llm_fn: LLMFn | None = None) -> list[str]:
    """Produce ``n`` paraphrase variants of ``query``."""
    if llm_fn is not None:
        raw = llm_fn(f"Generate {n} alternative phrasings of this question, one per "
                     f"line, keeping the meaning:\n{query}")
        variants = [ln.strip("-* ").strip() for ln in raw.splitlines() if ln.strip()]
        if variants:
            return variants[:n]
    terms = _salient(query)
    variants = {query}
    # Variant 1: keyword-only form.
    variants.add(" ".join(terms))
    # Variant 2..n: swap in synonyms for recognised terms.
    for term in terms:
        for syn in _SYNONYMS.get(term, []):
            variants.add(query.lower().replace(term, syn))
            if len(variants) >= n + 1:
                break
        if len(variants) >= n + 1:
            break
    out = [v for v in variants if v != query][:n]
    return out or [query]


def gen_stepback(query: str, llm_fn: LLMFn | None = None) -> str:
    """Produce a more general 'step-back' question."""
    if llm_fn is not None:
        raw = llm_fn(f"Rewrite this as a broader, more general question:\n{query}").strip()
        if raw:
            return raw.splitlines()[0]
    terms = _salient(query)
    topic = terms[0] if terms else query
    return f"What is the company policy on {topic}?"


def gen_decomposition(query: str, llm_fn: LLMFn | None = None) -> list[str]:
    """Split a compound question into atomic sub-questions."""
    if llm_fn is not None:
        raw = llm_fn(f"Break this question into simpler sub-questions, one per line:\n{query}")
        subs = [ln.strip("-* ").strip() for ln in raw.splitlines() if ln.strip()]
        if len(subs) > 1:
            return subs
    # Heuristic: split on conjunctions / clause boundaries.
    parts = re.split(r"\band\b|\bor\b|,|\?|;", query, flags=re.IGNORECASE)
    subs = [p.strip() for p in parts if len(p.strip().split()) >= 2]
    return subs if len(subs) > 1 else [query]


def gen_hyde(query: str, llm_fn: LLMFn | None = None) -> str:
    """Produce a hypothetical answer document to retrieve against (HyDE)."""
    if llm_fn is not None:
        raw = llm_fn(f"Write a short, factual policy paragraph that would answer "
                     f"this question:\n{query}").strip()
        if raw:
            return raw
    # Heuristic pseudo-document: expand the query with synonyms into answer-like text.
    terms = _salient(query)
    expanded: list[str] = list(terms)
    for term in terms:
        expanded.extend(_SYNONYMS.get(term, []))
    return (f"According to the company policy, regarding {', '.join(terms)}: "
            f"employees are entitled to and governed by rules concerning "
            f"{' '.join(expanded)}.")


# --------------------------------------------------------------------------- #
# Fusion                                                                       #
# --------------------------------------------------------------------------- #
def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k_rrf: int = 60) -> list[str]:
    """Reciprocal Rank Fusion: merge several ranked id-lists into one ranking.

    score(d) = sum over rankings of 1 / (k_rrf + rank_in_that_ranking).
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k_rrf + rank)
    return [doc for doc, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)]


# --------------------------------------------------------------------------- #
# Per-strategy evaluation                                                      #
# --------------------------------------------------------------------------- #
def _retrieve_ids(adapter, query: str, k: int) -> list[str]:
    return [d["id"] for d in adapter.retrieve(query, k)]


def _diversity(id_lists: Sequence[Sequence[str]]) -> float:
    """Mean pairwise Jaccard *distance* between retrieval result sets (0=identical)."""
    sets = [set(x) for x in id_lists if x]
    if len(sets) < 2:
        return 0.0
    dists, n = [], len(sets)
    for i in range(n):
        for j in range(i + 1, n):
            union = sets[i] | sets[j]
            inter = sets[i] & sets[j]
            sim = len(inter) / len(union) if union else 1.0
            dists.append(1.0 - sim)
    return safe_mean(dists)


def evaluate_query_transformations(
    dataset: Dataset,
    adapter,
    k: int | None = None,
    llm_fn: LLMFn | None = None,
    strategies: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compare each enabled query-transformation strategy to baseline retrieval.

    For every record with ``expected_documents`` we retrieve with the raw query
    (baseline) and with each strategy's transformed query/queries, then report
    per-strategy average recall@k, NDCG@k, MRR, coverage and diversity, plus the
    delta over baseline. ``adapter`` is a :class:`pipeline_adapter.PipelineAdapter`.
    """
    k = k or CONFIG.TOP_K
    strategies = list(strategies or CONFIG.enabled_transformations())
    scored = [r for r in dataset.records if r.expected_documents]

    # Baseline per-query retrieval.
    baseline_rows: list[dict[str, Any]] = []
    for r in scored:
        ids = _retrieve_ids(adapter, r.question, k)
        rel = r.expected_documents
        baseline_rows.append({
            "id": r.id, "ids": ids,
            "recall": recall_at_k(ids, rel, k),
            "ndcg": ndcg_at_k(ids, rel, k),
            "mrr": reciprocal_rank(ids, rel),
        })
    baseline_avg = {
        "recall": round(safe_mean(b["recall"] for b in baseline_rows), 4),
        "ndcg": round(safe_mean(b["ndcg"] for b in baseline_rows), 4),
        "mrr": round(safe_mean(b["mrr"] for b in baseline_rows), 4),
    }

    def _score_variants(record: EvalRecord, variant_queries: list[str]) -> dict[str, Any]:
        """Retrieve for each variant, fuse via RRF, and score the fused ranking."""
        rankings = [_retrieve_ids(adapter, q, k) for q in variant_queries] or [[]]
        fused = reciprocal_rank_fusion(rankings)[:k]
        rel = record.expected_documents
        covered = len(set(fused) & set(rel)) / len(rel) if rel else 1.0
        return {
            "rankings": rankings, "fused": fused,
            "recall": recall_at_k(fused, rel, k),
            "ndcg": ndcg_at_k(fused, rel, k),
            "mrr": reciprocal_rank(fused, rel),
            "coverage": covered,
            "diversity": _diversity(rankings),
        }

    generators: dict[str, Callable[[EvalRecord], list[str]]] = {
        "multiquery": lambda r: gen_multiquery(r.question, llm_fn=llm_fn),
        "stepback": lambda r: [gen_stepback(r.question, llm_fn=llm_fn)],
        "decomposition": lambda r: gen_decomposition(r.question, llm_fn=llm_fn),
        "hyde": lambda r: [gen_hyde(r.question, llm_fn=llm_fn)],
        "rag_fusion": lambda r: [r.question] + gen_multiquery(r.question, llm_fn=llm_fn),
    }

    results: dict[str, Any] = {"baseline": baseline_avg, "k": k, "strategies": {}}
    for strat in strategies:
        gen = generators.get(strat)
        if gen is None:
            continue
        rows = [_score_variants(r, gen(r)) for r in scored]
        avg = {
            "recall": round(safe_mean(x["recall"] for x in rows), 4),
            "ndcg": round(safe_mean(x["ndcg"] for x in rows), 4),
            "mrr": round(safe_mean(x["mrr"] for x in rows), 4),
            "coverage": round(safe_mean(x["coverage"] for x in rows), 4),
            "diversity": round(safe_mean(x["diversity"] for x in rows), 4),
        }
        results["strategies"][strat] = {
            "average": avg,
            "delta_vs_baseline": {
                "recall": round(avg["recall"] - baseline_avg["recall"], 4),
                "ndcg": round(avg["ndcg"] - baseline_avg["ndcg"], 4),
                "mrr": round(avg["mrr"] - baseline_avg["mrr"], 4),
            },
            "example_queries": generators[strat](scored[0]) if scored else [],
        }
    return results


__all__ = [
    "gen_multiquery", "gen_stepback", "gen_decomposition", "gen_hyde",
    "reciprocal_rank_fusion", "evaluate_query_transformations",
]
