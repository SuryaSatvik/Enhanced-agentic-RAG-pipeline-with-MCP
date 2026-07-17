# Agentic RAG -- Evaluation Layer

A modular, reproducible, and extensible evaluation suite for the Agentic RAG
system in this project. It **consumes** the existing pipeline (retriever, router,
LLM orchestration) through a single read-only adapter and measures its quality
with industry-standard metrics and frameworks. **No application logic, API,
retriever, router, or generation code is modified** -- the evaluation layer is
completely independent and lives entirely inside this `evaluation/` folder.

---

## What it measures

| Category | Metrics |
|---|---|
| **Retrieval** | Precision@K, Recall@K, MRR, NDCG@K (configurable K = 1,3,5,10) |
| **Generation** | Token-F1, BLEU, ROUGE-1/2/L (per-query + corpus-level) |
| **Query transformation** | MultiQuery, Step-back, Decomposition, HyDE, RAG-Fusion vs. baseline (recall, NDCG, MRR, coverage, diversity) |
| **Routing** | Accuracy, per-class P/R/F1, confusion matrix, latency, consistency |
| **End-to-end** | RAGAs, TruLens, DeepEval (faithfulness, relevancy, groundedness, hallucination, context precision/recall, bias, toxicity, cost/latency) |

Every metric produces per-query scores, averages, tables, plots, and exported
CSV/JSON/Markdown reports.

---

## Design principles

- **Independent & non-invasive.** The only touch-point to the app is
  `pipeline_adapter.py`, which calls existing public entry points
  (`infra.vector_store.RealPolicyVectorStore`, `integration.full_pipeline`,
  `rag_engine`, Layer-3 `classify`). Query transformations are evaluation-time
  wrappers around the retriever, never edits to it.
- **Graceful dual-mode.** `EXECUTION_MODE`:
  - `auto` (default) -- use the real pipeline (Ollama + Chroma) if reachable,
    else automatically fall back to a deterministic **offline mock** so the
    notebook always runs end-to-end.
  - `real` -- require the live pipeline (clear error if unavailable).
  - `mock` -- always use the offline corpus (`sample_dataset/corpus.json`).
- **Optional dependencies.** RAGAs / TruLens / DeepEval, `sacrebleu`, and
  `rouge_score` are all optional; each has a pure-Python fallback so results are
  always produced (and clearly flagged `mode="fallback"`).
- **Reproducible.** Every report embeds a manifest (config snapshot, backend,
  timestamp, models).

---

## Folder structure

```
evaluation/
├── evaluation.ipynb          # primary entry point, runs the whole pipeline
├── run_eval.py               # same pipeline as a reusable/CLI function
├── config.py                 # centralised, env-overridable configuration
├── metrics.py                # metric registry / orchestration surface
├── retrieval_metrics.py      # Precision@K, Recall@K, MRR, NDCG
├── generation_metrics.py     # F1, BLEU, ROUGE
├── query_evaluation.py       # MultiQuery / Step-back / Decomposition / HyDE / RAG-Fusion
├── routing_evaluation.py     # routing accuracy, confusion matrix, latency, consistency
├── semantic_metrics.py       # LLM-free proxies shared by the framework evaluators
├── ragas_evaluator.py        # RAGAs (+ graceful fallback)
├── trulens_evaluator.py      # TruLens (+ graceful fallback)
├── deepeval_evaluator.py     # DeepEval (+ CI/CD pytest export)
├── dataset_loader.py         # dataset + corpus loading/validation
├── pipeline_adapter.py       # the one bridge to the real pipeline (dual-mode)
├── visualization.py          # publication-quality plots
├── report.py                 # CSV/JSON/Markdown report export
├── utils.py                  # logging, IO, text/number helpers
├── requirements.txt
├── README.md
├── sample_dataset/
│   ├── questions.json        # questions + expected relevant docs + gold intent
│   ├── ground_truth.json     # reference answers + relevant-doc labels
│   └── corpus.json           # offline mock policy corpus
└── outputs/
    ├── reports/              # full_report.json, summary_report.md, *.csv, CI gate
    ├── logs/                 # evaluation.log
    └── plots/                # *.png
```

---

## Quick start

```bash
# from the project root
pip install -r evaluation/requirements.txt

# run everything (auto backend), producing outputs/ artifacts
python evaluation/run_eval.py

# force the offline mock backend (no Ollama needed)
EVAL_EXECUTION_MODE=mock python evaluation/run_eval.py
```

Or open **`evaluation.ipynb`** and run top-to-bottom -- each section is
documented so another researcher can reproduce every experiment.

---

## Datasets

A dataset record carries up to five fields (only `question` is required):

```
question              -- the user query
ground_truth_answer   -- gold answer (BLEU/ROUGE/F1, framework correctness)
expected_documents    -- ids of relevant corpus chunks (retrieval metrics)
intent                -- gold routing label (routing evaluation)
retrieved_documents / generated_answer  -- filled by the pipeline at inference
```

The bundled `sample_dataset/` demonstrates the full workflow. To evaluate your
own data, point `CONFIG.DATASET_PATH` at a JSON file (or call
`load_custom_dataset(path)`); common field aliases (`query`, `answer`,
`relevant_documents`) are accepted automatically.

> **Note on retrieval metrics in `real` mode:** `expected_documents` must be
> aligned to the *real* corpus chunk ids for Precision/Recall/NDCG to be
> meaningful. The bundled ids match the offline `corpus.json`; supply a
> real-corpus-aligned dataset when scoring the live Chroma store.

---

## Configuration

All knobs live in `config.py` and can be overridden via `EVAL_*` environment
variables or by mutating `CONFIG` before running:

```python
from config import CONFIG
CONFIG.TOP_K = 8
CONFIG.K_VALUES = [1, 3, 5, 10, 20]
CONFIG.ENABLE_HYDE = False
CONFIG.USE_RAGAS = True
```

Key settings: `TOP_K`, `K_VALUES`, `EMBEDDING_MODEL`, `LLM`, `DATASET_PATH`,
`OUTPUT_PATH`, `EXECUTION_MODE`, `USE_RAGAS/TRULENS/DEEPEVAL`,
`ENABLE_MULTIQUERY/STEPBACK/DECOMPOSITION/HYDE/RAG_FUSION`.

---

## CI/CD

`deepeval_evaluator.export_pytest_module()` writes
`outputs/reports/test_rag_ci_gate.py`, a self-contained pytest that runs the
pipeline and asserts an overall quality-gate pass rate -- drop it into a CI job:

```bash
pytest evaluation/outputs/reports/test_rag_ci_gate.py
```

---

## Extending

- **New metric family:** implement `evaluate_x(dataset)` and
  `metrics.register_metric("x", evaluate_x)`.
- **New query transformation:** add a generator in `query_evaluation.py` and a
  feature flag in `config.py`.
- **Real judge LLM:** pass `judge_llm`/`feedback_provider` (LangChain wrappers
  over the local Ollama models) to `evaluate_ragas` / `evaluate_trulens` to run
  the genuine framework metrics instead of the proxies.
