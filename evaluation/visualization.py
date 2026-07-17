"""
visualization.py -- Publication-quality plots for the evaluation results.

Every function degrades gracefully: if matplotlib is not installed, plotting is
skipped with a warning rather than crashing the notebook. Figures are saved to
``outputs/plots`` and (in a notebook) also returned so they render inline.

Provided plots:
  * Precision@K / Recall@K / NDCG@K curves
  * Generation-metric bar chart (F1 / BLEU / ROUGE)
  * Query-transformation comparison (recall vs baseline)
  * Routing confusion-matrix heatmap
  * Latency distribution
  * Framework comparison (RAGAs / TruLens / DeepEval headline scores)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from config import CONFIG, PLOTS_DIR
from utils import LOG


def _mpl():
    """Import matplotlib lazily; return (plt, None) or (None, reason).

    Preserve an already-active interactive/inline backend (e.g. a notebook's
    ``%matplotlib inline``) so plots render inline there; only force the headless
    ``Agg`` backend when no display-capable backend is set (CI / scripts).
    """
    try:
        # Do NOT force a backend here. In a notebook this preserves the active
        # ``%matplotlib inline`` backend so plots render inline; in a headless
        # script/CI matplotlib already auto-selects the non-interactive Agg
        # backend, so ``savefig`` still works without a display.
        import matplotlib.pyplot as plt

        return plt, None
    except Exception as exc:  # pragma: no cover
        return None, str(exc)


def _save(fig, name: str) -> Path | None:
    if not CONFIG.SAVE_PLOTS:
        return None
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOTS_DIR / name
    fig.savefig(path, dpi=CONFIG.PLOT_DPI, bbox_inches="tight")
    LOG.info("Saved plot: %s", path)
    return path


def plot_retrieval_curves(retrieval_result: dict[str, Any], name: str = "retrieval_curves.png"):
    """Plot Precision@K, Recall@K and NDCG@K as curves over K."""
    plt, err = _mpl()
    if plt is None:
        LOG.warning("matplotlib unavailable (%s) -- skipping retrieval curves.", err)
        return None
    avg = retrieval_result.get("average", {})
    ks = retrieval_result.get("k_values", [])
    if not avg or not ks:
        LOG.warning("No retrieval averages to plot.")
        return None
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for metric, marker in (("precision", "o"), ("recall", "s"), ("ndcg", "^")):
        ys = [avg.get(f"{metric}@{k}", 0.0) for k in ks]
        ax.plot(ks, ys, marker=marker, label=metric.upper())
    ax.set_xlabel("K (cut-off)")
    ax.set_ylabel("Score")
    ax.set_title("Retrieval quality vs. K")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(ks)
    ax.grid(True, alpha=0.3)
    ax.legend()
    _save(fig, name)
    return fig


def plot_generation_bars(generation_result: dict[str, Any], name: str = "generation_metrics.png"):
    """Bar chart of averaged generation metrics."""
    plt, err = _mpl()
    if plt is None:
        LOG.warning("matplotlib unavailable (%s) -- skipping generation bars.", err)
        return None
    avg = generation_result.get("average", {})
    if not avg:
        return None
    keys = ["f1", "bleu", "rouge1", "rouge2", "rougeL"]
    vals = [avg.get(k, 0.0) for k in keys]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(keys, vals, color="#4C72B0")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Generation quality (vs. ground truth)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    _save(fig, name)
    return fig


def plot_query_transformations(qt_result: dict[str, Any], name: str = "query_transformations.png"):
    """Grouped bar chart: recall of each strategy vs. baseline."""
    plt, err = _mpl()
    if plt is None:
        LOG.warning("matplotlib unavailable (%s) -- skipping query-transformation plot.", err)
        return None
    strategies = qt_result.get("strategies", {})
    if not strategies:
        return None
    baseline = qt_result.get("baseline", {}).get("recall", 0.0)
    names = list(strategies.keys())
    recalls = [strategies[s]["average"]["recall"] for s in names]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(names, recalls, color="#55A868", label="strategy recall")
    ax.axhline(baseline, color="#C44E52", linestyle="--", label=f"baseline ({baseline:.2f})")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(f"Recall@{qt_result.get('k')}")
    ax.set_title("Query-transformation retrieval vs. baseline")
    for b, v in zip(bars, recalls):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    plt.xticks(rotation=15)
    _save(fig, name)
    return fig


def plot_confusion_matrix(routing_result: dict[str, Any], name: str = "routing_confusion.png"):
    """Heatmap of the routing confusion matrix (gold vs predicted intent)."""
    plt, err = _mpl()
    if plt is None:
        LOG.warning("matplotlib unavailable (%s) -- skipping confusion matrix.", err)
        return None
    labels = routing_result.get("labels", [])
    matrix = routing_result.get("confusion_matrix", {})
    if not labels or not matrix:
        return None
    data = [[matrix[g][p] for p in labels] for g in labels]
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(data, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted intent")
    ax.set_ylabel("Gold intent")
    ax.set_title(f"Routing confusion matrix (acc={routing_result.get('accuracy')})")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, data[i][j], ha="center", va="center",
                    color="white" if data[i][j] > (max(max(data)) / 2 if data else 1) else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _save(fig, name)
    return fig


def plot_latency(routing_result: dict[str, Any], name: str = "latency.png"):
    """Histogram of per-query latency."""
    plt, err = _mpl()
    if plt is None:
        return None
    per_query = routing_result.get("per_query", [])
    latencies = [p["latency_ms"] for p in per_query if p.get("latency_ms") is not None]
    if not latencies:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(latencies, bins=min(10, len(latencies)), color="#8172B3", edgecolor="white")
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Query count")
    ax.set_title("Per-query pipeline latency")
    ax.grid(True, axis="y", alpha=0.3)
    _save(fig, name)
    return fig


def plot_framework_comparison(frameworks: dict[str, dict[str, Any]], name: str = "framework_comparison.png"):
    """Bar chart of one headline score per end-to-end framework."""
    plt, err = _mpl()
    if plt is None:
        return None
    headline_keys = {"ragas": "faithfulness", "trulens": "groundedness", "deepeval": "faithfulness"}
    names, vals = [], []
    for fw, res in frameworks.items():
        avg = (res or {}).get("average", {})
        key = headline_keys.get(fw, next(iter(avg), None))
        if key and key in avg:
            names.append(f"{fw}\n({key})")
            vals.append(avg[key])
    if not names:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(names, vals, color=["#4C72B0", "#55A868", "#C44E52"][:len(names)])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Headline score")
    ax.set_title("End-to-end framework comparison")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    _save(fig, name)
    return fig


def generate_all_plots(results: dict[str, Any]) -> list[Path]:
    """Render every plot for which data exists. Returns the saved paths."""
    saved: list[Path] = []
    plotters = [
        (plot_retrieval_curves, results.get("retrieval")),
        (plot_generation_bars, results.get("generation")),
        (plot_query_transformations, results.get("query_transformations")),
        (plot_confusion_matrix, results.get("routing")),
        (plot_latency, results.get("routing")),
    ]
    for fn, data in plotters:
        if data:
            fig = fn(data)
            if fig is not None:
                # last saved path is tracked inside _save via logging; re-derive
                pass
    frameworks = {k: results.get(k) for k in ("ragas", "trulens", "deepeval") if results.get(k)}
    if frameworks:
        plot_framework_comparison(frameworks)
    # Collect whatever landed in the plots dir.
    if PLOTS_DIR.exists():
        saved = sorted(PLOTS_DIR.glob("*.png"))
    return saved


__all__ = [
    "plot_retrieval_curves", "plot_generation_bars", "plot_query_transformations",
    "plot_confusion_matrix", "plot_latency", "plot_framework_comparison", "generate_all_plots",
]
