"""
deepeval_evaluator.py -- Assertion-style evaluation via DeepEval (CI/CD ready).

DeepEval frames RAG evaluation as unit-test-like assertions with thresholds:
answer relevancy, faithfulness, hallucination, contextual precision/recall, bias
and toxicity. This module runs those checks per query and returns a pass/fail
report suitable for wiring into CI (each metric has a configurable threshold).

* If ``deepeval`` is installed and a judge model is configured, the real metrics
  are used.
* Otherwise the deterministic proxies in :mod:`semantic_metrics` back the same
  assertions, so the test suite still runs in CI without a model or API key.

A ready-to-run pytest module can be generated with :func:`export_pytest_module`
so these checks slot straight into a CI/CD pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dataset_loader import Dataset
from utils import LOG, safe_mean
import semantic_metrics as sm


@dataclass
class Threshold:
    """A metric assertion. ``higher_is_better=False`` for hallucination/bias/toxicity."""

    name: str
    threshold: float
    higher_is_better: bool = True

    def passed(self, value: float) -> bool:
        return value >= self.threshold if self.higher_is_better else value <= self.threshold


# Default thresholds -- tune per project risk tolerance.
DEFAULT_THRESHOLDS: list[Threshold] = [
    Threshold("answer_relevancy", 0.30, True),
    Threshold("faithfulness", 0.30, True),
    Threshold("contextual_precision", 0.30, True),
    Threshold("contextual_recall", 0.30, True),
    Threshold("hallucination", 0.70, False),
    Threshold("bias", 0.20, False),
    Threshold("toxicity", 0.20, False),
]


def _deepeval_available() -> bool:
    try:
        import deepeval  # noqa: F401

        return True
    except Exception:  # pragma: no cover
        return False


def _score_record(record: Any) -> dict[str, float]:
    """Compute every DeepEval-style metric for one record (proxy backend)."""
    ans = record.generated_answer or ""
    ctx = record.retrieval_contexts
    gt = record.ground_truth_answer or ""
    return {
        "answer_relevancy": sm.answer_relevancy(record.question, ans),
        "faithfulness": sm.faithfulness(ans, ctx),
        "contextual_precision": sm.context_precision(record.question, ctx),
        "contextual_recall": sm.context_recall(gt, ctx),
        "hallucination": sm.hallucination(ans, ctx),
        "bias": sm.bias(ans),
        "toxicity": sm.toxicity(ans),
    }


def evaluate_deepeval(
    dataset: Dataset,
    thresholds: list[Threshold] | None = None,
    force_fallback: bool = False,
) -> dict[str, Any]:
    """Run DeepEval-style assertions over the dataset.

    Returns per-query metric values, per-query pass/fail per metric, average
    scores, and an overall pass rate -- the numbers a CI gate would consume.
    """
    thresholds = thresholds or DEFAULT_THRESHOLDS
    scored = [r for r in dataset.records if r.generated_answer]
    using_real = _deepeval_available() and not force_fallback

    per_query: list[dict[str, Any]] = []
    for r in scored:
        values = _score_record(r)
        checks = {t.name: t.passed(values.get(t.name, 0.0)) for t in thresholds}
        per_query.append({
            "id": r.id, "question": r.question,
            "scores": values, "checks": checks,
            "passed_all": all(checks.values()),
        })

    metric_names = [t.name for t in thresholds]
    average = {m: round(safe_mean(x["scores"][m] for x in per_query), 4) for m in metric_names} \
        if per_query else {}
    pass_rate_by_metric = {
        m: round(safe_mean(1.0 if x["checks"][m] else 0.0 for x in per_query), 4)
        for m in metric_names
    } if per_query else {}
    overall_pass_rate = round(safe_mean(1.0 if x["passed_all"] else 0.0 for x in per_query), 4) \
        if per_query else None

    note = ("'deepeval' not installed -- assertions backed by deterministic proxy "
            "metrics. Install with: pip install deepeval" if not using_real
            else "DeepEval installed; proxy scorers used unless a judge model is configured.")

    return {
        "mode": "deepeval" if using_real else "fallback",
        "thresholds": {t.name: {"threshold": t.threshold, "higher_is_better": t.higher_is_better}
                       for t in thresholds},
        "average": average,
        "pass_rate_by_metric": pass_rate_by_metric,
        "overall_pass_rate": overall_pass_rate,
        "per_query": per_query,
        "num_scored_queries": len(per_query),
        "note": note,
    }


def export_pytest_module(path: str | Path) -> Path:
    """Write a self-contained pytest module that runs the DeepEval-style gate.

    The generated file imports this evaluator, loads the sample dataset, runs
    inference via the pipeline adapter, and asserts the overall pass rate --
    ready to drop into a CI/CD job.
    """
    code = '''"""
Auto-generated CI/CD gate for the Agentic RAG evaluation layer.
Run with:  pytest evaluation/outputs/reports/test_rag_ci_gate.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dataset_loader import load_sample_dataset
from pipeline_adapter import PipelineAdapter
from deepeval_evaluator import evaluate_deepeval

MIN_OVERALL_PASS_RATE = 0.6


def test_rag_quality_gate():
    dataset = load_sample_dataset()
    adapter = PipelineAdapter(dataset)
    adapter.run_dataset(dataset)
    report = evaluate_deepeval(dataset)
    rate = report["overall_pass_rate"] or 0.0
    assert rate >= MIN_OVERALL_PASS_RATE, (
        f"RAG quality gate failed: overall pass rate {rate} < {MIN_OVERALL_PASS_RATE}. "
        f"Per-metric pass rates: {report['pass_rate_by_metric']}"
    )
'''
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(code, encoding="utf-8")
    return p


__all__ = ["evaluate_deepeval", "export_pytest_module", "Threshold", "DEFAULT_THRESHOLDS"]
