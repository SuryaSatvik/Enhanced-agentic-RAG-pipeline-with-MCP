"""
report.py -- Aggregate every evaluation result and export reproducible reports.

Consumes the raw result dicts produced by the metric/evaluator modules and
writes:

* per-family CSVs (retrieval, generation, routing, query-transformation, each
  framework) into ``outputs/reports``
* a single consolidated JSON (``full_report.json``) with everything, plus a
  reproducibility manifest (config snapshot, backend, timestamp)
* a human-readable Markdown summary (``summary_report.md``) with headline
  numbers, interpretations and recommendations for improvement

The report layer never recomputes metrics -- it only formats and persists what
the evaluators returned, keeping a clean separation between measurement and
presentation.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from config import CONFIG, REPORTS_DIR
from utils import LOG, round_floats, utc_now_iso, write_csv, write_json


# --------------------------------------------------------------------------- #
# CSV exports                                                                  #
# --------------------------------------------------------------------------- #
def _export_csvs(results: dict[str, Any]) -> list[Path]:
    paths: list[Path] = []
    mapping = {
        "retrieval": ("retrieval_per_query.csv", results.get("retrieval", {}).get("per_query")),
        "generation": ("generation_per_query.csv", results.get("generation", {}).get("per_query")),
        "routing": ("routing_per_query.csv", results.get("routing", {}).get("per_query")),
    }
    for _, (fname, rows) in mapping.items():
        if rows:
            paths.append(write_csv(rows, REPORTS_DIR / fname))

    # Query-transformation summary (one row per strategy).
    qt = results.get("query_transformations", {})
    if qt.get("strategies"):
        rows = []
        for strat, data in qt["strategies"].items():
            row = {"strategy": strat}
            row.update({f"avg_{k}": v for k, v in data["average"].items()})
            row.update({f"delta_{k}": v for k, v in data["delta_vs_baseline"].items()})
            rows.append(row)
        rows.append({"strategy": "baseline", **{f"avg_{k}": v for k, v in qt["baseline"].items()}})
        paths.append(write_csv(rows, REPORTS_DIR / "query_transformations.csv"))

    # Framework averages (one row per framework).
    fw_rows = []
    for fw in ("ragas", "trulens", "deepeval"):
        res = results.get(fw)
        if res and res.get("average"):
            fw_rows.append({"framework": fw, "mode": res.get("mode", ""), **res["average"]})
    if fw_rows:
        paths.append(write_csv(fw_rows, REPORTS_DIR / "framework_scores.csv"))
    return paths


# --------------------------------------------------------------------------- #
# Recommendations                                                             #
# --------------------------------------------------------------------------- #
def _recommendations(results: dict[str, Any]) -> list[str]:
    """Derive concrete improvement suggestions from the headline numbers."""
    recs: list[str] = []
    retr = results.get("retrieval", {}).get("average", {})
    if retr:
        r5 = retr.get("recall@5", 0.0)
        if r5 < 0.7:
            recs.append(f"Recall@5 is {r5:.2f}: consider a larger K, better chunking, "
                        "or a stronger embedding model to surface more relevant chunks.")
        if retr.get("mrr", 0) < 0.6:
            recs.append(f"MRR is {retr.get('mrr'):.2f}: relevant chunks rank low -- add a "
                        "re-ranker (e.g. cross-encoder) after first-stage retrieval.")

    qt = results.get("query_transformations", {})
    if qt.get("strategies"):
        best = max(qt["strategies"].items(),
                   key=lambda kv: kv[1]["delta_vs_baseline"]["recall"])
        name, data = best
        delta = data["delta_vs_baseline"]["recall"]
        if delta > 0:
            recs.append(f"'{name}' improves recall by {delta:+.2f} over baseline -- "
                        "consider enabling it in the production retrieval path.")
        else:
            recs.append("No query transformation beat baseline recall on this dataset; "
                        "re-check with a larger, more representative evaluation set.")

    gen = results.get("generation", {}).get("average", {})
    if gen and gen.get("rougeL", 0) < 0.3:
        recs.append(f"ROUGE-L is {gen.get('rougeL'):.2f}: answers diverge lexically from the "
                    "references -- tighten the generation prompt or add answer templates.")

    routing = results.get("routing", {})
    if routing.get("accuracy") is not None and routing["accuracy"] < 0.9:
        recs.append(f"Routing accuracy is {routing['accuracy']:.2f}: review misrouted intents "
                    "in routing_per_query.csv and extend the classifier rules/examples.")

    de = results.get("deepeval", {})
    if de.get("overall_pass_rate") is not None and de["overall_pass_rate"] < 0.8:
        recs.append(f"DeepEval gate pass rate is {de['overall_pass_rate']:.2f}: inspect failing "
                    "faithfulness/hallucination cases before shipping changes.")

    if not recs:
        recs.append("All headline metrics are healthy on this dataset. Expand the evaluation "
                    "set and enable the real judge-LLM frameworks for higher-fidelity scores.")
    return recs


# --------------------------------------------------------------------------- #
# Markdown summary                                                            #
# --------------------------------------------------------------------------- #
def _fmt_avg(avg: dict[str, Any]) -> str:
    if not avg:
        return "_no data_"
    return ", ".join(f"**{k}**={v}" for k, v in avg.items())


def _build_markdown(results: dict[str, Any], manifest: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Agentic RAG -- Evaluation Summary Report\n")
    lines.append(f"_Generated: {manifest['generated_at']} | Backend: "
                 f"`{manifest['backend']}` | Mode: `{manifest['execution_mode']}`_\n")
    lines.append(f"Dataset: {manifest['num_records']} questions "
                 f"({manifest['num_corpus_docs']} corpus chunks). "
                 f"Embedding: `{manifest['embedding_model']}`, LLM: `{manifest['llm']}`.\n")

    lines.append("## 1. Retrieval performance\n")
    retr = results.get("retrieval", {})
    lines.append(_fmt_avg(retr.get("average", {})) + "\n")
    if retr.get("note"):
        lines.append(f"> {retr['note']}\n")

    lines.append("## 2. Generation quality\n")
    gen = results.get("generation", {})
    lines.append(_fmt_avg(gen.get("average", {})) + "\n")
    for interp in gen.get("interpretations", []):
        lines.append(f"- {interp}")
    lines.append("")

    lines.append("## 3. Query-transformation effectiveness\n")
    qt = results.get("query_transformations", {})
    if qt.get("strategies"):
        lines.append(f"Baseline recall@{qt.get('k')}: **{qt['baseline'].get('recall')}**\n")
        lines.append("| Strategy | Recall | NDCG | MRR | Coverage | Diversity | Δ Recall |")
        lines.append("|---|---|---|---|---|---|---|")
        for strat, data in qt["strategies"].items():
            a = data["average"]
            d = data["delta_vs_baseline"]["recall"]
            lines.append(f"| {strat} | {a['recall']} | {a['ndcg']} | {a['mrr']} | "
                         f"{a['coverage']} | {a['diversity']} | {d:+.4f} |")
        lines.append("")
    else:
        lines.append("_No query-transformation results._\n")

    lines.append("## 4. Routing quality\n")
    routing = results.get("routing", {})
    if routing.get("accuracy") is not None:
        lines.append(f"Accuracy: **{routing['accuracy']}**, Macro-F1: "
                     f"**{routing.get('macro_f1')}**. Latency: {routing.get('latency')}\n")
    else:
        lines.append(f"> {routing.get('note', 'No routing data.')}\n")

    lines.append("## 5. End-to-end frameworks\n")
    for fw in ("ragas", "trulens", "deepeval"):
        res = results.get(fw)
        if res:
            lines.append(f"### {fw.upper()} (`mode={res.get('mode')}`)")
            lines.append(_fmt_avg(res.get("average", {})))
            if fw == "deepeval" and res.get("overall_pass_rate") is not None:
                lines.append(f"- Overall CI pass rate: **{res['overall_pass_rate']}**")
            if res.get("note"):
                lines.append(f"> {res['note']}")
            lines.append("")

    lines.append("## 6. Recommendations for improvement\n")
    for rec in _recommendations(results):
        lines.append(f"- {rec}")
    lines.append("")

    lines.append("---\n")
    lines.append("_Reproduce: run `evaluation.ipynb` top-to-bottom, or "
                 "`python evaluation/run_eval.py`. Config snapshot is in "
                 "`full_report.json > manifest.config`._\n")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Public API                                                                   #
# --------------------------------------------------------------------------- #
def build_manifest(results: dict[str, Any], adapter_status: dict[str, Any] | None,
                   dataset_meta: dict[str, Any]) -> dict[str, Any]:
    """Assemble the reproducibility manifest embedded in every report."""
    return {
        "generated_at": utc_now_iso(),
        "execution_mode": (adapter_status or {}).get("mode", CONFIG.EXECUTION_MODE),
        "backend": (adapter_status or {}).get("backend", "unknown"),
        "backend_detail": (adapter_status or {}).get("detail", ""),
        "embedding_model": CONFIG.EMBEDDING_MODEL,
        "llm": CONFIG.LLM,
        "num_records": dataset_meta.get("num_records", 0),
        "num_corpus_docs": dataset_meta.get("num_corpus_docs", 0),
        "config": CONFIG.to_dict(),
    }


def export_reports(
    results: dict[str, Any],
    adapter_status: dict[str, Any] | None = None,
    dataset_meta: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Write all CSV/JSON/Markdown reports. Returns a name->path map."""
    CONFIG.ensure_dirs()
    manifest = build_manifest(results, adapter_status, dataset_meta or {})

    csv_paths = _export_csvs(results)
    json_path = write_json(
        round_floats({"manifest": manifest, "results": results}),
        REPORTS_DIR / "full_report.json")
    md = _build_markdown(results, manifest)
    md_path = REPORTS_DIR / "summary_report.md"
    md_path.write_text(md, encoding="utf-8")

    LOG.info("Exported %d CSVs, full_report.json and summary_report.md to %s",
             len(csv_paths), REPORTS_DIR)
    out = {"full_report_json": json_path, "summary_markdown": md_path}
    for p in csv_paths:
        out[p.stem] = p
    return out


__all__ = ["export_reports", "build_manifest"]
