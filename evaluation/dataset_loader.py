"""
dataset_loader.py -- Load and validate evaluation datasets.

The evaluation layer is dataset-agnostic. A dataset is a set of records, each
carrying up to five fields (all optional except ``question``)::

    question                -> the user query
    ground_truth_answer     -> gold answer (for BLEU/ROUGE/F1 + frameworks)
    expected_documents      -> ids of the relevant corpus chunks (retrieval metrics)
    retrieved_documents     -> filled in at inference time by the pipeline adapter
    generated_answer        -> filled in at inference time by the pipeline adapter
    intent                  -> gold routing label (routing evaluation)

This module reads the bundled ``sample_dataset`` (questions.json +
ground_truth.json + corpus.json) and merges them into a list of
:class:`EvalRecord`. It also supports loading a single custom JSON file whose
records already contain the fields above, so future datasets plug in without
code changes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import CONFIG
from utils import LOG, read_json


@dataclass
class Document:
    """A single retrievable corpus chunk (offline mock corpus)."""

    id: str
    source: str
    page: Any
    text: str


@dataclass
class EvalRecord:
    """One evaluation example. Inference-time fields start empty and are filled
    by the pipeline adapter (:mod:`pipeline_adapter`)."""

    id: str
    question: str
    ground_truth_answer: str | None = None
    expected_documents: list[str] = field(default_factory=list)
    intent: str | None = None
    employee_id: str | None = None
    # Populated during inference:
    retrieved_documents: list[dict[str, Any]] = field(default_factory=list)
    generated_answer: str | None = None
    retrieval_contexts: list[str] = field(default_factory=list)
    predicted_intent: str | None = None
    latency_ms: float | None = None

    @property
    def retrieved_ids(self) -> list[str]:
        """Ordered ids of retrieved documents (best rank first)."""
        return [d.get("id", "") for d in self.retrieved_documents]


@dataclass
class Dataset:
    """A loaded dataset plus its (optional) offline corpus."""

    records: list[EvalRecord]
    corpus: list[Document] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.records)

    def corpus_by_id(self) -> dict[str, Document]:
        return {d.id: d for d in self.corpus}

    @property
    def has_ground_truth_answers(self) -> bool:
        return any(r.ground_truth_answer for r in self.records)

    @property
    def has_expected_documents(self) -> bool:
        return any(r.expected_documents for r in self.records)

    @property
    def has_intents(self) -> bool:
        return any(r.intent for r in self.records)


# --------------------------------------------------------------------------- #
# Loaders                                                                      #
# --------------------------------------------------------------------------- #
def load_corpus(path: str | Path | None = None) -> list[Document]:
    """Load the offline mock corpus. Returns an empty list if none exists."""
    path = Path(path or CONFIG.CORPUS_PATH)
    if not path.exists():
        LOG.warning("Corpus file not found at %s -- offline retrieval disabled.", path)
        return []
    raw = read_json(path)
    docs = raw.get("documents", raw) if isinstance(raw, dict) else raw
    return [Document(id=d["id"], source=d.get("source", "unknown"),
                     page=d.get("page", "?"), text=d["text"]) for d in docs]


def load_sample_dataset() -> Dataset:
    """Load the bundled sample dataset by merging questions + ground truth + corpus."""
    questions_raw = read_json(CONFIG.DATASET_PATH)
    questions = questions_raw.get("questions", questions_raw) if isinstance(questions_raw, dict) else questions_raw

    gt_raw = read_json(CONFIG.GROUND_TRUTH_PATH)
    gt_map = gt_raw.get("ground_truth", gt_raw) if isinstance(gt_raw, dict) else gt_raw

    records: list[EvalRecord] = []
    for q in questions:
        qid = q["id"]
        gt = gt_map.get(qid, {}) if isinstance(gt_map, dict) else {}
        records.append(EvalRecord(
            id=qid,
            question=q["question"],
            ground_truth_answer=gt.get("answer"),
            expected_documents=q.get("expected_documents") or gt.get("relevant_documents") or [],
            intent=q.get("intent"),
            employee_id=q.get("employee_id"),
        ))

    corpus = load_corpus()
    LOG.info("Loaded sample dataset: %d questions, %d corpus documents.", len(records), len(corpus))
    return Dataset(records=records, corpus=corpus)


def load_custom_dataset(path: str | Path, corpus_path: str | Path | None = None) -> Dataset:
    """Load a user-supplied dataset from a single JSON file of records.

    Each record may use either the canonical field names or common aliases
    (``query``/``question``, ``answer``/``ground_truth_answer``,
    ``relevant_documents``/``expected_documents``). This keeps the loader
    compatible with datasets exported from other tools.
    """
    raw = read_json(path)
    rows = raw.get("questions", raw.get("records", raw)) if isinstance(raw, dict) else raw

    def _pick(row: dict[str, Any], *names: str, default: Any = None) -> Any:
        for n in names:
            if n in row and row[n] is not None:
                return row[n]
        return default

    records: list[EvalRecord] = []
    for i, row in enumerate(rows):
        records.append(EvalRecord(
            id=str(_pick(row, "id", default=f"q{i + 1}")),
            question=_pick(row, "question", "query", default=""),
            ground_truth_answer=_pick(row, "ground_truth_answer", "answer", "reference"),
            expected_documents=_pick(row, "expected_documents", "relevant_documents", default=[]) or [],
            intent=_pick(row, "intent", "route", "label"),
            employee_id=_pick(row, "employee_id"),
            generated_answer=_pick(row, "generated_answer"),
            retrieval_contexts=_pick(row, "retrieval_contexts", "contexts", default=[]) or [],
        ))
    corpus = load_corpus(corpus_path) if corpus_path else []
    LOG.info("Loaded custom dataset from %s: %d records.", path, len(records))
    return Dataset(records=records, corpus=corpus)


__all__ = ["Document", "EvalRecord", "Dataset",
           "load_corpus", "load_sample_dataset", "load_custom_dataset"]
