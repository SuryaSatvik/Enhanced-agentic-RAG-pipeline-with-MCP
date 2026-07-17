# Agentic RAG -- Evaluation Summary Report

_Generated: 2026-07-15T11:27:51Z | Backend: `mock` | Mode: `auto`_

Dataset: 12 questions (14 corpus chunks). Embedding: `nomic-embed-text`, LLM: `llama3.2`.

## 1. Retrieval performance

**precision@1**=0.9091, **recall@1**=0.8182, **ndcg@1**=0.9091, **precision@3**=0.4242, **recall@3**=0.9091, **ndcg@3**=0.9091, **precision@5**=0.3136, **recall@5**=1.0, **ndcg@5**=0.9482, **precision@10**=0.3136, **recall@10**=1.0, **ndcg@10**=0.9482, **mrr**=0.9318

## 2. Generation quality

**f1**=0.6818, **precision**=0.6582, **recall**=0.7196, **bleu**=0.5002, **rouge1**=0.6818, **rouge2**=0.5661, **rougeL**=0.5696

- F1=0.682: moderate overlap -- paraphrasing likely.
- BLEU=0.500: moderate overlap -- paraphrasing likely.
- ROUGE1=0.682: moderate overlap -- paraphrasing likely.
- ROUGEL=0.570: moderate overlap -- paraphrasing likely.

## 3. Query-transformation effectiveness

Baseline recall@5: **1.0**

| Strategy | Recall | NDCG | MRR | Coverage | Diversity | Δ Recall |
|---|---|---|---|---|---|---|
| multiquery | 1.0 | 0.9443 | 0.9273 | 1.0 | 0.0889 | +0.0000 |
| stepback | 0.5 | 0.4331 | 0.4167 | 0.5 | 0.0 | -0.5000 |
| decomposition | 1.0 | 0.9409 | 0.9318 | 1.0 | 0.2795 | +0.0000 |
| hyde | 1.0 | 0.9482 | 0.9318 | 1.0 | 0.0 | +0.0000 |
| rag_fusion | 1.0 | 0.9443 | 0.9273 | 1.0 | 0.0838 | +0.0000 |

## 4. Routing quality

Accuracy: **0.8333**, Macro-F1: **0.8438**. Latency: {'mean_ms': 0.33, 'min_ms': 0.167, 'max_ms': 0.664, 'p50_ms': 0.306}

## 5. End-to-end frameworks

### RAGAS (`mode=fallback`)
**faithfulness**=0.7328, **answer_relevancy**=0.5065, **context_precision**=1.0, **context_recall**=0.8677, **context_utilization**=0.4624, **context_relevancy**=0.261
> 'ragas' not installed -- using deterministic proxy metrics. Install with: pip install ragas datasets

### TRULENS (`mode=fallback`)
**groundedness**=0.7328, **answer_relevance**=0.5065, **context_relevance**=0.261, **correctness**=0.7547, **latency_ms**=0.33
> 'trulens_eval' not installed -- using deterministic proxy feedbacks. Install with: pip install trulens_eval

### DEEPEVAL (`mode=fallback`)
**answer_relevancy**=0.5065, **faithfulness**=0.7328, **contextual_precision**=1.0, **contextual_recall**=0.8677, **hallucination**=0.2672, **bias**=0.0017, **toxicity**=0.0
- Overall CI pass rate: **0.8333**
> 'deepeval' not installed -- assertions backed by deterministic proxy metrics. Install with: pip install deepeval

## 6. Recommendations for improvement

- No query transformation beat baseline recall on this dataset; re-check with a larger, more representative evaluation set.
- Routing accuracy is 0.83: review misrouted intents in routing_per_query.csv and extend the classifier rules/examples.

---

_Reproduce: run `evaluation.ipynb` top-to-bottom, or `python evaluation/run_eval.py`. Config snapshot is in `full_report.json > manifest.config`._
