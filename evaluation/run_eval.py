"""
run_eval.py -- One-call orchestration of the full evaluation pipeline.

This is the reusable engine behind both the notebook and the CI gate. It wires
the modules together in the canonical order and returns a single ``results``
dict plus the exported report paths::

    load dataset -> run inference (pipeline adapter) -> retrieval metrics
    -> generation metrics -> query-transformation eval -> routing eval
    -> RAGAs / TruLens / DeepEval -> plots -> reports

Run standalone::

    python evaluation/run_eval.py            # sample dataset, auto backend
    EVAL_EXECUTION_MODE=mock python evaluation/run_eval.py

or import :func:`run_evaluation` from the notebook for step-by-step control.
"""
from __future__ import annotations

from typing import Any

from config import CONFIG
from dataset_loader import Dataset, load_sample_dataset, load_custom_dataset
from pipeline_adapter import PipelineAdapter
from retrieval_metrics import evaluate_retrieval
from generation_metrics import evaluate_generation
from query_evaluation import evaluate_query_transformations
from routing_evaluation import evaluate_routing, evaluate_routing_consistency
from ragas_evaluator import evaluate_ragas
from trulens_evaluator import evaluate_trulens
from deepeval_evaluator import evaluate_deepeval, export_pytest_module
from visualization import generate_all_plots
from report import export_reports
from utils import LOG, print_banner


def run_evaluation(
    dataset: Dataset | None = None,
    dataset_path: str | None = None,
    make_plots: bool = True,
    write_reports: bool = True,
) -> dict[str, Any]:
    """Execute the entire evaluation pipeline and return a results bundle.

    Parameters
    ----------
    dataset:        Pre-loaded dataset; if None, loads the sample (or ``dataset_path``).
    dataset_path:   Optional path to a custom dataset JSON.
    make_plots:     Render and save plots when True.
    write_reports:  Export CSV/JSON/Markdown reports when True.
    """
    CONFIG.ensure_dirs()

    # 1. Data ------------------------------------------------------------- #
    print_banner("1/8  Loading dataset")
    if dataset is None:
        dataset = load_custom_dataset(dataset_path) if dataset_path else load_sample_dataset()
    LOG.info("Dataset: %d records, %d corpus docs.", len(dataset), len(dataset.corpus))

    # 2. Inference through the (real or mock) pipeline -------------------- #
    print_banner("2/8  Running inference via pipeline adapter")
    adapter = PipelineAdapter(dataset)
    adapter.run_dataset(dataset)
    status = adapter.status()
    LOG.info("Backend: %s", status)

    # An optional LLM function for query transforms / judge (real backend only).
    llm_fn = None
    if getattr(adapter.backend, "name", "") == "real":
        llm_fn = lambda p: adapter.generate(p, [], None)  # noqa: E731

    results: dict[str, Any] = {"adapter_status": status}

    # 3. Retrieval metrics ------------------------------------------------ #
    print_banner("3/8  Retrieval metrics")
    results["retrieval"] = evaluate_retrieval(dataset)

    # 4. Generation metrics ---------------------------------------------- #
    print_banner("4/8  Generation metrics")
    results["generation"] = evaluate_generation(dataset)

    # 5. Query-transformation evaluation --------------------------------- #
    print_banner("5/8  Query-transformation evaluation")
    results["query_transformations"] = evaluate_query_transformations(
        dataset, adapter, llm_fn=llm_fn)

    # 6. Routing evaluation ---------------------------------------------- #
    print_banner("6/8  Routing evaluation")
    results["routing"] = evaluate_routing(dataset, adapter)
    results["routing_consistency"] = evaluate_routing_consistency(dataset, adapter)

    # 7. End-to-end frameworks ------------------------------------------- #
    print_banner("7/8  End-to-end frameworks (RAGAs / TruLens / DeepEval)")
    if CONFIG.USE_RAGAS:
        results["ragas"] = evaluate_ragas(dataset)
    if CONFIG.USE_TRULENS:
        results["trulens"] = evaluate_trulens(dataset)
    if CONFIG.USE_DEEPEVAL:
        results["deepeval"] = evaluate_deepeval(dataset)
        export_pytest_module(CONFIG.OUTPUT_PATH + "/reports/test_rag_ci_gate.py")

    # 8. Plots + reports -------------------------------------------------- #
    print_banner("8/8  Visualizations and reports")
    plot_paths = generate_all_plots(results) if make_plots else []
    report_paths: dict[str, Any] = {}
    if write_reports:
        report_paths = export_reports(
            results, adapter_status=status,
            dataset_meta={"num_records": len(dataset), "num_corpus_docs": len(dataset.corpus)})

    results["_artifacts"] = {
        "plots": [str(p) for p in plot_paths],
        "reports": {k: str(v) for k, v in report_paths.items()},
    }
    LOG.info("Evaluation complete. %d plots, %d report files.",
             len(plot_paths), len(report_paths))
    return results


if __name__ == "__main__":
    run_evaluation()
