"""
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
