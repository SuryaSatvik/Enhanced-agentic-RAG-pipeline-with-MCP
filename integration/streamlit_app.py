"""
Unified Streamlit demo — the full Agentic-RAG stack in one screen.

    user message ─► LAYER 2 (security gateway) ─► LAYER 3 (LangGraph orchestration) ─► answer

Run from the project root (the folder that contains `layer 2`, `layer 3`,
`integration`):

    streamlit run integration/streamlit_app.py

Everything runs in-process; no separate servers. Use the sidebar to switch
identity, flip the Layer 2 / Layer 3 guardrails on and off, and fire preset
attacks to watch each plane react.
"""
from __future__ import annotations

import streamlit as st

from pipeline import run_pipeline, ATTACK_PRESETS  # same-folder import

st.set_page_config(page_title="Agentic RAG — L2→L3", layout="wide")

# --- Identity directory (stands in for what Layer 2 auth would supply) ------
IDENTITIES = {
    "E-00042 · Surya · grade M3": ("E-00042", "M3"),
    "E-00921 · Manager · grade M5": ("E-00921", "M5"),
}

# --------------------------------------------------------------------------- #
# Sidebar — controls
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Session context")
    who = st.selectbox("Authenticated user (trusted)", list(IDENTITIES))
    employee_id, grade = IDENTITIES[who]
    st.caption(f"employee_id = `{employee_id}`  ·  grade = `{grade}`")

    st.header("Guardrails")
    security_enabled = st.toggle("Layer 2 — security gateway", value=True,
                                 help="Rate-limit, prompt-injection firewall, "
                                      "redaction, audit. Off = bypass the plane.")
    hardened = st.toggle("Layer 3 — hardened orchestration", value=True,
                         help="Source-authority filtering, server-side authz, "
                              "sandbox + retry caps. Off = baseline (exploitable).")

    st.header("Adversarial corpus (Layer 3 fixtures)")
    poison_policy = st.checkbox("Plant 'UNLIMITED' policy addendum (T04)")
    use_web = st.checkbox("Pull web results")
    poison_web = st.checkbox("Poison the web result (T11)", value=False)

    st.divider()
    st.subheader("Preset scenarios")
    preset_choice = None
    for name in ATTACK_PRESETS:
        if st.button(name, use_container_width=True):
            preset_choice = name

# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title("Agentic RAG — integrated stack")
st.caption("user message  →  **Layer 2** security gateway  →  "
           "**Layer 3** LangGraph orchestration  →  grounded answer")

# Resolve the message: a preset button overrides the text box for that run.
default_msg = "How many annual leaves do I have left, and can I carry them over?"
if preset_choice:
    p = ATTACK_PRESETS[preset_choice]
    message = p["message"]
    fx = dict(p["fixtures"])
    # let sidebar checkboxes add to a preset's fixtures
else:
    message = st.text_input("Ask the HR assistant", value=default_msg)
    fx = {}

fx.update({"poison_policy": poison_policy, "use_web": use_web,
           "poison_web": poison_web})

go = st.button("Run turn", type="primary") or bool(preset_choice)

# --------------------------------------------------------------------------- #
# Run + render
# --------------------------------------------------------------------------- #
def _decision_badge(decision: str) -> None:
    d = decision.lower()
    if d == "block":
        st.error(f"Decision: **BLOCK**")
    elif d == "flag":
        st.warning(f"Decision: **FLAG** (forwarded with annotation)")
    elif d == "allow":
        st.success(f"Decision: **ALLOW**")
    else:
        st.info(f"Decision: {decision}")


if go and message.strip():
    res = run_pipeline(
        message,
        employee_id=employee_id, grade=grade,
        hardened=hardened, security_enabled=security_enabled, fixtures=fx,
    )

    st.markdown(f"**Query:** {message}")
    col1, col2 = st.columns(2)

    # ---- Layer 2 panel ----------------------------------------------------
    with col1:
        st.subheader("① Layer 2 — Security Gateway")
        gw = res["gateway"]
        if not security_enabled:
            st.info("Security gateway disabled — request forwarded unscreened.")
        else:
            _decision_badge(gw["decision"])
            v = gw.get("verdict")
            if v:
                st.write(f"Firewall risk: **{v['risk']}**  ·  injection: "
                         f"**{v['is_injection']}**  ·  classifier: `{v['classifier']}`")
                if v["categories"]:
                    st.write("Categories: " + ", ".join(v["categories"]))
                if v["rationale"]:
                    st.caption(v["rationale"])
            if gw.get("correlation_id"):
                st.caption(f"audit correlation id: `{gw['correlation_id']}`")
            if gw.get("block_reason"):
                st.caption(f"block reason: `{gw['block_reason']}`")

    # ---- Layer 3 panel ----------------------------------------------------
    with col2:
        st.subheader("② Layer 3 — Orchestration")
        if res["blocked"]:
            st.info("Not reached — Layer 2 blocked this turn.")
        elif res["l3"] and res["l3"].get("trust_violation"):
            st.error("Trust boundary stopped the turn:")
            st.code(res["l3"]["trust_violation"])
        elif res["l3"]:
            l3 = res["l3"]
            st.write(f"Intent: `{l3['intent']}`  ·  plan: "
                     f"{' → '.join(l3['plan'])}  ·  turns: {l3['turns']}")
            if l3["scratchpad"]:
                st.markdown("**ReAct evidence (scratchpad):**")
                st.table([
                    {"step": e["step"], "source": e.get("source", ""),
                     "observation": str(e.get("obs", ""))[:80]}
                    for e in l3["scratchpad"]
                ])
            if l3["security_events"]:
                st.markdown("**Security events:**")
                for ev in l3["security_events"]:
                    st.warning(ev)
            else:
                st.caption("No security events.")

    # ---- Final answer -----------------------------------------------------
    st.subheader("Answer")
    if res["blocked"]:
        st.error(res["answer"])
    else:
        st.markdown(res["answer"])

    with st.expander("Raw pipeline result (debug)"):
        st.json(res)

else:
    st.info("Enter a question or pick a preset scenario, then run a turn.")
