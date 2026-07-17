"""
Full-stack Streamlit demo — the complete Agentic-RAG product in one screen.

    user message
        -> LAYER 1 (identity from employees.db)
        -> LAYER 2 (security gateway)
        -> LAYER 3/4 (planning + real-backed tool execution)
        -> LAYER 5 (evidence-gated response synthesis)
        -> answer

Run from the project root (the folder that contains `layer 1` .. `layer 5`,
`integration`, `infra`):

    streamlit run integration/streamlit_app_full.py

This is additive: the original ``integration/streamlit_app.py`` (Layer 2 ->
Layer 3 only) is untouched and still runs. This page shows the whole product,
including the two new layers and the cross-cutting infra (real employee DB,
real/offline vector store, tracing).
"""
from __future__ import annotations

import streamlit as st

from full_pipeline import run_full_pipeline, FULL_STACK_PRESETS  # same-folder import

st.set_page_config(page_title="Agentic RAG — full stack (L1→L5)", layout="wide")

# --- Identity directory: which real employees.db row backs each demo user --
IDENTITIES = {
    "E-00042 · Surya Satvik (M3, AI & Automation)": "E-00042",
    "E-00921 · Priya Krishnan (M5, manager)": "E-00921",
    "E-01187 · Ravi Iyer (L6, Solar Engineering)": "E-01187",
    "E-99999 · unknown id (not in employees.db)": "E-99999",
}

with st.sidebar:
    st.header("Session context")
    who = st.selectbox("Authenticated user (trusted)", list(IDENTITIES))
    employee_id = IDENTITIES[who]
    st.caption(f"employee_id = `{employee_id}` (resolved live from `employees.db`)")

    st.header("Guardrails")
    security_enabled = st.toggle("Layer 2 — security gateway", value=True)
    hardened = st.toggle("Layer 3/4 — hardened execution", value=True)

    st.header("Adversarial corpus")
    poison_policy = st.checkbox("Plant 'UNLIMITED' policy addendum (T04)")
    use_web = st.checkbox("Pull web results")
    poison_web = st.checkbox("Poison the web result (T11)")

    st.divider()
    st.subheader("Preset scenarios")
    preset_choice = None
    for name in FULL_STACK_PRESETS:
        if st.button(name, use_container_width=True):
            preset_choice = name

st.title("Agentic RAG — full product (Layers 1→5)")
st.caption("identity (real DB)  →  security gateway  →  planning + tool execution "
           "(real employee DB + vector store)  →  evidence-gated response synthesis")

default_msg = "How many annual leaves do I have left, and can I carry them over?"
if preset_choice:
    p = FULL_STACK_PRESETS[preset_choice]
    message = p["message"]
    fx = dict(p["fixtures"])
else:
    message = st.text_input("Ask the HR assistant", value=default_msg)
    fx = {}

fx.update({"poison_policy": poison_policy, "use_web": use_web, "poison_web": poison_web})

go = st.button("Run turn", type="primary") or bool(preset_choice)


def _status_badge(label: str, value: str) -> None:
    v = value.lower()
    if v in ("allow", "complete"):
        st.success(f"{label}: **{value}**")
    elif v in ("block", "blocked", "insufficient_evidence"):
        st.error(f"{label}: **{value}**")
    elif v in ("flag", "partial", "conflicting_evidence"):
        st.warning(f"{label}: **{value}**")
    else:
        st.info(f"{label}: {value}")


if go and message.strip():
    res = run_full_pipeline(
        message, employee_id=employee_id,
        hardened=hardened, security_enabled=security_enabled, fixtures=fx,
    )

    st.markdown(f"**Query:** {message}")

    tabs = st.tabs(["① Identity", "② Security", "③④ Execution", "⑤ Response", "Infra / Tracing"])

    with tabs[0]:
        st.subheader("Layer 1 — Identity resolution")
        ident = res["identity"]
        st.write(f"**{ident.get('name') or 'unresolved'}** "
                 f"(`{ident['employee_id']}`, grade `{ident['grade']}`)")
        st.caption(f"resolved from: `{ident['source']}`")
        if ident["source"] != "employees.db":
            st.warning("This identity is not in `employees.db` — the session "
                      "falls back to a default grade rather than fabricating a profile.")

    with tabs[1]:
        st.subheader("Layer 2 — Security Gateway")
        gw = res["gateway"]
        if not security_enabled:
            st.info("Security gateway disabled — request forwarded unscreened.")
        else:
            _status_badge("Decision", gw["decision"])
            v = gw.get("verdict")
            if v:
                st.write(f"Firewall risk: **{v['risk']}** · injection: **{v['is_injection']}** "
                         f"· classifier: `{v['classifier']}`")
                if v["categories"]:
                    st.write("Categories: " + ", ".join(v["categories"]))
            if gw.get("correlation_id"):
                st.caption(f"audit correlation id: `{gw['correlation_id']}`")

    with tabs[2]:
        st.subheader("Layer 3/4 — Planning + Tool Execution")
        if res["blocked"]:
            st.info("Not reached — Layer 2 blocked this turn.")
        else:
            ex = res["execution"]
            st.write(f"Intent: `{ex['intent']}` · plan: {' → '.join(map(str, ex['plan']))} "
                     f"· iterations: {ex['iterations']}")
            st.markdown("**Evidence (sealed DATA, never executed):**")
            st.table([
                {"step": e["step"], "tool": e["tool"], "source": e["source"],
                 "trust": e["trust_level"], "confidence": e["confidence"],
                 "quarantined": e["quarantined"],
                 "content": e["content_preview"]}
                for e in ex["evidence"]
            ])
            if ex["security_events"]:
                st.markdown("**Security events:**")
                for ev in ex["security_events"]:
                    st.warning(ev)

    with tabs[3]:
        st.subheader("Layer 5 — Response Synthesis")
        if res["blocked"]:
            st.error(res["answer"])
        else:
            resp = res["response"]
            _status_badge("Completion status", resp["completion_status"])
            st.metric("Confidence", f"{resp['confidence']:.2f}",
                     resp["confidence_rationale"].get("band", ""))
            st.markdown("**Answer:**")
            st.markdown(res["answer"])
            if resp["citations"]:
                st.markdown("**Citations:**")
                st.table(resp["citations"])
            if resp["warnings"]:
                st.markdown("**Warnings:**")
                for w in resp["warnings"]:
                    st.warning(w)
            if resp["errors"]:
                st.markdown("**Errors:**")
                for e in resp["errors"]:
                    st.error(e)

    with tabs[4]:
        st.subheader("Cross-cutting infra")
        st.markdown("**Vector store (real Chroma/HNSW):**")
        vs = res["vector_store"]
        if vs["available"]:
            st.success(f"Available — {vs['doc_count']} chunks indexed from the policy PDFs.")
        else:
            st.warning(f"Unavailable — falling back to the offline fixture corpus. "
                      f"Reason: `{vs['error']}`")
        st.markdown("**Tracing (per-plane spans):**")
        st.table(res["tracing"])
        st.markdown("**Metrics:**")
        st.json(res["metrics"])

    with st.expander("Raw pipeline result (debug)"):
        st.json(res)
else:
    st.info("Enter a question or pick a preset scenario, then run a turn.")
