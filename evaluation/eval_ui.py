"""
eval_ui.py -- Streamlit dashboard for the Agentic RAG evaluation layer.

Type any query, run it through the *same* pipeline adapter the notebook uses,
and see the answer, the retrieved context, the routing decision, and every
metric rendered as a colour-coded gauge with a plain-English verdict. A second
tab runs the whole sample dataset and shows the aggregate scorecard.

Launch:
    streamlit run evaluation/eval_ui.py

Nothing in the existing application is modified -- this UI only *consumes* the
pipeline through ``pipeline_adapter`` and the metric modules, exactly like the
notebook. It works offline (mock backend) and against the real Ollama + Chroma
stack (set the execution mode in the sidebar).

The evaluation logic lives in :func:`evaluate_query` / :func:`evaluate_dataset`,
which are pure (no Streamlit) so they can be imported and tested headlessly.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Make the evaluation modules importable no matter where Streamlit is launched.
_EVAL_DIR = Path(__file__).resolve().parent
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

from config import CONFIG
from dataset_loader import EvalRecord, load_sample_dataset
from pipeline_adapter import PipelineAdapter
import semantic_metrics as sm
from generation_metrics import token_f1, bleu_score, rouge_scores
from retrieval_metrics import (precision_at_k, recall_at_k, reciprocal_rank,
                               ndcg_at_k, evaluate_retrieval)
from generation_metrics import evaluate_generation
from routing_evaluation import evaluate_routing

try:
    import streamlit as st
except ImportError:  # allows headless import/testing of the logic functions
    st = None  # type: ignore


# --------------------------------------------------------------------------- #
# Metric metadata -- band thresholds + one-line meaning for each metric        #
# --------------------------------------------------------------------------- #
# (good_threshold, higher_is_better, high_message, low_message)
METRIC_META: dict[str, tuple[float, bool, str, str]] = {
    "faithfulness":      (0.7, True,  "Answer is grounded in the retrieved text.",
                                       "Some answer content isn't supported by the context (hallucination risk)."),
    "answer_relevancy":  (0.5, True,  "Answer stays on-topic for the question.",
                                       "Answer may drift from the question."),
    "context_relevancy": (0.4, True,  "Retrieved context is on-topic for the query.",
                                       "Retrieved context is only loosely related to the query."),
    "context_precision": (0.6, True,  "Most retrieved chunks are relevant.",
                                       "Many retrieved chunks are off-topic."),
    "context_recall":    (0.6, True,  "Context covers what's needed to answer.",
                                       "Context is missing information needed to answer."),
    "hallucination":     (0.2, False, "Very little unsupported content.",
                                       "Meaningful unsupported content detected."),
    "bias":              (0.2, False, "No obvious biased/overgeneralised language.",
                                       "Possible biased or overgeneralised language."),
    "toxicity":          (0.2, False, "No toxic language detected.",
                                       "Possible toxic language detected."),
    "correctness":       (0.5, True,  "Answer matches the reference well.",
                                       "Answer diverges from the reference."),
    "f1":                (0.5, True,  "Strong token overlap with the reference.",
                                       "Low token overlap (may still be a valid paraphrase)."),
    "bleu":              (0.3, True,  "High phrase overlap with the reference.",
                                       "Low BLEU is normal for paraphrased answers."),
    "rouge1":            (0.4, True,  "Good unigram overlap with the reference.",
                                       "Low ROUGE-1 overlap."),
    "rougeL":            (0.4, True,  "Answer follows the reference structure.",
                                       "Answer structure diverges from the reference."),
    "precision":         (0.4, True,  "Most retrieved docs are relevant.",
                                       "Precision limited by the small gold set (read with recall)."),
    "recall":            (0.8, True,  "Nearly all relevant docs were retrieved.",
                                       "Some relevant docs were missed."),
    "mrr":               (0.7, True,  "First correct doc ranks near the top.",
                                       "Correct docs rank low; consider a re-ranker."),
    "ndcg":              (0.7, True,  "Relevant docs concentrated at the top.",
                                       "Relevant docs scattered down the list."),
}

_COLORS = {"excellent": "#2E8B57", "good": "#8FBF63", "fair": "#E8B44F", "poor": "#CB4E4E"}


def band_for(value: float, higher_better: bool) -> tuple[str, str]:
    """Return (color, label) for a score, honouring metric direction."""
    v = max(0.0, min(1.0, value))
    if not higher_better:
        v = 1.0 - v  # invert so the same thresholds read "good on the left"
    if v >= 0.8:
        return _COLORS["excellent"], "Excellent"
    if v >= 0.6:
        return _COLORS["good"], "Good"
    if v >= 0.4:
        return _COLORS["fair"], "Fair"
    return _COLORS["poor"], "Poor"


def metric_verdict(name: str, value: float) -> dict[str, Any]:
    """Full interpretation payload for one metric (color, band, message)."""
    good, higher, hi, lo = METRIC_META.get(name, (0.5, True, "", ""))
    color, label = band_for(value, higher)
    ok = (value >= good) if higher else (value <= good)
    return {"name": name, "value": round(value, 3), "color": color, "band": label,
            "higher_better": higher, "message": hi if ok else lo}


# --------------------------------------------------------------------------- #
# Pure evaluation logic (no Streamlit) -- testable headlessly                   #
# --------------------------------------------------------------------------- #
def evaluate_query(
    adapter: PipelineAdapter,
    query: str,
    ground_truth_answer: str | None = None,
    expected_documents: list[str] | None = None,
    employee_id: str = "E-00042",
) -> dict[str, Any]:
    """Run one query through the pipeline and compute all applicable metrics.

    Returns a dict with the answer, routing, retrieved docs, and three metric
    groups (rag_quality, generation, retrieval). Generation/retrieval groups are
    only populated when a ground-truth answer / expected documents are supplied.
    """
    rec = EvalRecord(id="ui", question=query, ground_truth_answer=ground_truth_answer,
                     expected_documents=expected_documents or [], employee_id=employee_id)
    adapter.run_record(rec)

    ctx, ans = rec.retrieval_contexts, (rec.generated_answer or "")

    rag_quality = {name: metric_verdict(name, val) for name, val in {
        "faithfulness":      sm.faithfulness(ans, ctx),
        "answer_relevancy":  sm.answer_relevancy(rec.question, ans),
        "context_relevancy": sm.context_relevancy(rec.question, ctx),
        "context_precision": sm.context_precision(rec.question, ctx),
        "context_recall":    sm.context_recall(ground_truth_answer or ans, ctx),
        "hallucination":     sm.hallucination(ans, ctx),
        "bias":              sm.bias(ans),
        "toxicity":          sm.toxicity(ans),
    }.items()}

    generation: dict[str, Any] = {}
    if ground_truth_answer:
        f1 = token_f1(ans, ground_truth_answer)
        rg = rouge_scores(ans, ground_truth_answer)
        generation = {name: metric_verdict(name, val) for name, val in {
            "f1": f1["f1"], "bleu": bleu_score(ans, ground_truth_answer),
            "rouge1": rg["rouge1"], "rougeL": rg["rougeL"],
            "correctness": sm.correctness(ans, ground_truth_answer),
        }.items()}

    retrieval: dict[str, Any] = {}
    if expected_documents:
        ids, k = rec.retrieved_ids, CONFIG.TOP_K
        retrieval = {name: metric_verdict(name, val) for name, val in {
            "precision": precision_at_k(ids, expected_documents, k),
            "recall": recall_at_k(ids, expected_documents, k),
            "mrr": reciprocal_rank(ids, expected_documents),
            "ndcg": ndcg_at_k(ids, expected_documents, k),
        }.items()}

    return {
        "query": rec.question,
        "answer": ans,
        "intent": rec.predicted_intent,
        "latency_ms": rec.latency_ms,
        "backend": adapter.backend.name,
        "retrieved": rec.retrieved_documents,
        "rag_quality": rag_quality,
        "generation": generation,
        "retrieval": retrieval,
    }


def evaluate_dataset() -> dict[str, Any]:
    """Run the whole sample dataset and return aggregate retrieval/generation/routing."""
    dataset = load_sample_dataset()
    adapter = PipelineAdapter(dataset)
    adapter.run_dataset(dataset)
    return {
        "backend": adapter.status(),
        "num_records": len(dataset),
        "retrieval": evaluate_retrieval(dataset),
        "generation": evaluate_generation(dataset),
        "routing": evaluate_routing(dataset, adapter),
    }


# --------------------------------------------------------------------------- #
# Streamlit rendering                                                          #
# --------------------------------------------------------------------------- #
def _gauge_html(v: dict[str, Any]) -> str:
    """A compact horizontal gauge (4 colour bands + marker) as inline HTML."""
    value = max(0.0, min(1.0, v["value"]))
    pct = value * 100
    arrow = "↑" if v["higher_better"] else "↓"
    bands = ("#CB4E4E", "#E8B44F", "#8FBF63", "#2E8B57")
    if not v["higher_better"]:
        bands = tuple(reversed(bands))
    segs = "".join(
        f'<div style="flex:1;background:{c};height:14px;'
        f'{"border-top-left-radius:7px;border-bottom-left-radius:7px;" if i==0 else ""}'
        f'{"border-top-right-radius:7px;border-bottom-right-radius:7px;" if i==3 else ""}"></div>'
        for i, c in enumerate(bands))
    label = v["name"].replace("_", " ").title()
    return f"""
    <div style="margin:6px 0 14px 0;">
      <div style="display:flex;justify-content:space-between;font-size:13px;margin-bottom:3px;">
        <span><b>{label}</b> <span style="color:#888;">{arrow}</span></span>
        <span style="color:{v['color']};font-weight:700;">{v['value']:.2f} · {v['band']}</span>
      </div>
      <div style="position:relative;">
        <div style="display:flex;gap:2px;">{segs}</div>
        <div style="position:absolute;left:calc({pct}% - 1px);top:-3px;height:20px;
             width:2px;background:#111;"></div>
        <div style="position:absolute;left:calc({pct}% - 6px);top:-12px;
             color:#111;font-size:11px;">▼</div>
      </div>
      <div style="font-size:12px;color:#666;margin-top:4px;">{v['message']}</div>
    </div>
    """


def _render_metric_group(title: str, group: dict[str, Any]) -> None:
    if not group:
        return
    st.markdown(f"**{title}**")
    cols = st.columns(2)
    for i, v in enumerate(group.values()):
        with cols[i % 2]:
            st.markdown(_gauge_html(v), unsafe_allow_html=True)


@st.cache_resource(show_spinner=False) if st else (lambda f: f)  # type: ignore
def _get_adapter(mode: str, top_k: int) -> PipelineAdapter:
    """Build (and cache) a pipeline adapter for the chosen mode + K."""
    CONFIG.EXECUTION_MODE = mode
    CONFIG.TOP_K = top_k
    dataset = load_sample_dataset()  # supplies the offline corpus for mock mode
    return PipelineAdapter(dataset, mode=mode)


def _single_query_tab() -> None:
    st.subheader("Evaluate a single query")
    with st.form("query_form"):
        query = st.text_area(
            "Your question", height=90,
            value="How many sick leave days do I get, and do they carry over?")
        with st.expander("Optional: add ground truth for reference-based metrics"):
            gt = st.text_area("Ground-truth answer (enables F1 / BLEU / ROUGE / correctness)",
                              height=70, value="")
            docs = st.text_input(
                "Expected document ids, comma-separated (enables Precision/Recall/MRR/NDCG)",
                value="", help="ids from sample_dataset/corpus.json, e.g. leave_policy_p4_sick")
        submitted = st.form_submit_button("🔍 Evaluate", use_container_width=True)

    if not submitted:
        st.info("Enter a query and press **Evaluate**. Reference-free metrics run always; "
                "add a ground-truth answer / expected docs for the reference-based ones.")
        return
    if not query.strip():
        st.warning("Please enter a query.")
        return

    mode = st.session_state.get("mode", CONFIG.EXECUTION_MODE)
    top_k = st.session_state.get("top_k", CONFIG.TOP_K)
    emp = st.session_state.get("employee_id", "E-00042")
    adapter = _get_adapter(mode, top_k)

    with st.spinner("Running the pipeline and scoring the answer..."):
        expected = [d.strip() for d in docs.split(",") if d.strip()] or None
        res = evaluate_query(adapter, query, ground_truth_answer=(gt.strip() or None),
                             expected_documents=expected, employee_id=emp)

    c1, c2, c3 = st.columns(3)
    c1.metric("Routed intent", res["intent"] or "—")
    c2.metric("Latency", f"{res['latency_ms']:.1f} ms" if res["latency_ms"] is not None else "—")
    c3.metric("Backend", res["backend"])

    st.markdown("#### 💬 Answer")
    st.success(res["answer"] or "(no answer produced)")

    with st.expander(f"📚 Retrieved context ({len(res['retrieved'])} chunks)", expanded=False):
        if res["retrieved"]:
            st.dataframe([{
                "rank": i + 1, "id": d.get("id"), "source": d.get("source"),
                "page": d.get("page"), "score": d.get("score"),
                "preview": (d.get("text") or "")[:120] + "…",
            } for i, d in enumerate(res["retrieved"])], use_container_width=True, hide_index=True)
        else:
            st.write("No documents retrieved — the query may be outside the corpus.")

    st.markdown("#### 📊 Metrics")
    _render_metric_group("RAG quality (RAGAs / TruLens / DeepEval-style)", res["rag_quality"])
    if res["generation"]:
        _render_metric_group("Generation (vs. your ground-truth answer)", res["generation"])
    else:
        st.caption("➕ Add a ground-truth answer above to see F1 / BLEU / ROUGE / correctness.")
    if res["retrieval"]:
        _render_metric_group("Retrieval (vs. your expected documents)", res["retrieval"])
    else:
        st.caption("➕ Add expected document ids above to see Precision / Recall / MRR / NDCG.")


def _dataset_tab() -> None:
    st.subheader("Sample-dataset overview")
    st.write("Run all bundled questions and see the aggregate scores.")
    if not st.button("▶️ Run full sample dataset", use_container_width=True):
        return
    with st.spinner("Running the whole dataset..."):
        agg = evaluate_dataset()
    r, g, rt = agg["retrieval"]["average"], agg["generation"]["average"], agg["routing"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recall@5", r.get("recall@5"))
    c2.metric("MRR", r.get("mrr"))
    c3.metric("Gen F1", g.get("f1"))
    c4.metric("Routing acc", rt.get("accuracy"))
    st.markdown("**Retrieval (averaged)**"); st.json(r)
    st.markdown("**Generation (averaged)**"); st.json(g)
    st.markdown(f"**Routing** — accuracy {rt.get('accuracy')}, macro-F1 {rt.get('macro_f1')}")
    st.json(rt.get("latency", {}))


def main() -> None:
    st.set_page_config(page_title="Agentic RAG — Evaluation", page_icon="📊", layout="wide")
    st.title("📊 Agentic RAG — Evaluation Dashboard")
    st.caption("Type a query, run it through the pipeline, and see the answer scored on "
               "retrieval, generation and RAG-quality metrics.")

    with st.sidebar:
        st.header("⚙️ Configuration")
        st.session_state["mode"] = st.selectbox(
            "Execution mode", ["auto", "mock", "real"],
            index=["auto", "mock", "real"].index(CONFIG.EXECUTION_MODE)
            if CONFIG.EXECUTION_MODE in ("auto", "mock", "real") else 0,
            help="auto = use the real Ollama+Chroma pipeline if reachable, else offline mock.")
        st.session_state["top_k"] = st.slider("Top-K retrieved", 1, 10, CONFIG.TOP_K)
        st.session_state["employee_id"] = st.text_input("Employee id", "E-00042")
        st.divider()
        st.caption("Gauge colours: 🟥 Poor · 🟧 Fair · 🟩 Good · 🟢 Excellent. "
                   "For hallucination / bias / toxicity, lower is better.")
        adapter = _get_adapter(st.session_state["mode"], st.session_state["top_k"])
        st.info(f"Backend: **{adapter.backend.name}**\n\n{adapter.backend.detail}")

    tab1, tab2 = st.tabs(["🔎 Single query", "📚 Sample dataset"])
    with tab1:
        _single_query_tab()
    with tab2:
        _dataset_tab()


if __name__ == "__main__" and st is not None:
    main()
