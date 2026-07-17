"""
app.py — Streamlit HR Chatbot with Login + RAG (ChromaDB + Ollama)
"""

import streamlit as st
from database import init_db, authenticate, format_employee_context
from rag_engine import build_vector_store, get_llm, chat

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Tata Power Solar — HR Assistant",
    page_icon="⚡",
    layout="centered",
)

# ─── CSS styling ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Overall background */
    .stApp { background-color: #f5f7fa; }

    /* Login card */
    .login-card {
        background: white;
        border-radius: 12px;
        padding: 2.5rem 2rem;
        box-shadow: 0 4px 24px rgba(0,0,0,0.08);
        max-width: 420px;
        margin: 4rem auto 0;
    }

    /* Chat bubbles */
    .user-bubble {
        background: #0056b3;
        color: white;
        padding: 0.75rem 1rem;
        border-radius: 18px 18px 4px 18px;
        margin: 0.4rem 0 0.4rem auto;
        max-width: 78%;
        width: fit-content;
        float: right;
        clear: both;
        font-size: 0.95rem;
    }
    .bot-bubble {
        background: white;
        color: #1a1a2e;
        border: 1px solid #e0e0e0;
        padding: 0.75rem 1rem;
        border-radius: 18px 18px 18px 4px;
        margin: 0.4rem auto 0.4rem 0;
        max-width: 78%;
        width: fit-content;
        float: left;
        clear: both;
        font-size: 0.95rem;
    }
    .chat-clearfix { clear: both; }

    /* Sidebar employee card */
    .emp-card {
        background: linear-gradient(135deg, #0056b3, #003d82);
        color: white;
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 1rem;
        font-size: 0.88rem;
    }
    .emp-card b { font-size: 1rem; }

    /* Leave pill */
    .leave-pill {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 0.78rem;
        font-weight: 600;
        margin: 2px;
    }
    .leave-green  { background:#d4edda; color:#155724; }
    .leave-yellow { background:#fff3cd; color:#856404; }
    .leave-red    { background:#f8d7da; color:#721c24; }

    /* Hide Streamlit default header */
    header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─── Initialise DB & shared resources ─────────────────────────────────────────
init_db()

@st.cache_resource(show_spinner="📚 Indexing policy documents (first run only)…")
def load_rag_resources():
    collection = build_vector_store()
    llm = get_llm()
    return collection, llm


# ─── Session defaults ─────────────────────────────────────────────────────────
for key, default in {
    "logged_in": False,
    "employee": None,
    "chat_history": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ════════════════════════════════════════════════════════════════════
# LOGIN PAGE
# ════════════════════════════════════════════════════════════════════
def show_login():
    st.markdown("<div class='login-card'>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 3, 1])
    with col2:
        st.image(
            "https://upload.wikimedia.org/wikipedia/commons/thumb/8/8e/Tata_logo.svg/200px-Tata_logo.svg.png",
            width=80,
        )

    st.markdown("## ⚡ HR Policy Assistant")
    st.markdown("**Tata Power Solar** — Employee Portal")
    st.markdown("---")

    name = st.text_input("👤 Full Name", placeholder="e.g. Arjun Sharma")
    password = st.text_input("🔒 Password", type="password", placeholder="Enter your password")

    if st.button("Login", use_container_width=True, type="primary"):
        if not name or not password:
            st.error("Please enter both name and password.")
        else:
            emp = authenticate(name, password)
            if emp:
                st.session_state.logged_in = True
                st.session_state.employee = emp
                st.session_state.chat_history = []
                st.rerun()
            else:
                st.error("❌ Invalid name or password. Please try again.")

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        "<br><p style='text-align:center; color:#888; font-size:0.8rem;'>"
        "For access issues, contact IT Helpdesk.</p>",
        unsafe_allow_html=True,
    )

    # Demo credentials hint
    with st.expander("🧪 Demo Accounts"):
        st.markdown("""
| Name | Password | Designation |
|---|---|---|
| Arjun Sharma | arjun123 | CEO |
| Bhavna Mehta | bhavna123 | Sr. Manager - HR |
| Chirag Desai | chirag123 | Manager - Solar Projects |
| Deepika Nair | deepika123 | Sr. Engineer |
| Eshan Kapoor | eshan123 | Junior Analyst |
        """)


# ════════════════════════════════════════════════════════════════════
# MAIN CHAT PAGE
# ════════════════════════════════════════════════════════════════════
def _leave_pill(label: str, used: int, quota: int) -> str:
    left = quota - used
    pct = used / quota if quota else 0
    cls = "leave-green" if pct < 0.6 else ("leave-yellow" if pct < 0.85 else "leave-red")
    return f"<span class='leave-pill {cls}'>{label}: {left} left</span>"


def show_chat(collection, llm):
    emp = st.session_state.employee

    # ── Sidebar ──────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(f"""
        <div class='emp-card'>
            <b>👤 {emp['name']}</b><br>
            {emp['designation']}<br>
            {emp['department']} · {emp['location']}<br>
            <small>ID: {emp['employee_id']} | Grade: {emp['grade']}</small>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("**Leave Balance**")
        st.markdown(
            _leave_pill("Annual", emp["annual_leave_used"], emp["annual_leave_quota"]) +
            _leave_pill("Sick", emp["sick_leave_used"], emp["sick_leave_quota"]) +
            _leave_pill("Casual", emp["casual_leave_used"], emp["casual_leave_quota"]),
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown("**Quick questions to try:**")
        quick_qs = [
            "How many annual leaves do I have left?",
            "Am I eligible for work from home?",
            "What is my notice period?",
            "What is the leave encashment policy?",
            "Can I carry forward unused leaves?",
            "What are the travel reimbursement rules?",
            "What does the code of conduct say about conflicts of interest?",
        ]
        for q in quick_qs:
            if st.button(q, key=f"quick_{q}", use_container_width=True):
                _process_message(q, collection, llm)

        st.markdown("---")
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.employee = None
            st.session_state.chat_history = []
            st.rerun()

    # ── Header ───────────────────────────────────────────────────────
    st.markdown(f"## ⚡ HR Assistant")
    st.markdown(f"Hello **{emp['name'].split()[0]}**! Ask me anything about company policies or your HR details.")
    st.markdown("---")

    # ── Chat history ─────────────────────────────────────────────────
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(
                    f"<div class='user-bubble'>{msg['content']}</div><div class='chat-clearfix'></div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"<div class='bot-bubble'>{msg['content']}</div><div class='chat-clearfix'></div>",
                    unsafe_allow_html=True,
                )

    # ── Input ────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    with st.form("chat_form", clear_on_submit=True):
        cols = st.columns([9, 1])
        user_input = cols[0].text_input(
            "Message",
            placeholder="Ask about your leaves, policies, eligibility…",
            label_visibility="collapsed",
        )
        submitted = cols[1].form_submit_button("➤", use_container_width=True)

    if submitted and user_input.strip():
        _process_message(user_input.strip(), collection, llm)


def _process_message(user_input: str, collection, llm):
    """Add user message, get bot reply, update history, rerun."""
    emp = st.session_state.employee
    emp_ctx = format_employee_context(emp)

    # Append user message
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    # Show spinner while generating
    with st.spinner("Thinking…"):
        reply = chat(
            employee_context=emp_ctx,
            collection=collection,
            llm=llm,
            chat_history=st.session_state.chat_history,
            user_query=user_input,
        )

    st.session_state.chat_history.append({"role": "assistant", "content": reply})
    st.rerun()


# ════════════════════════════════════════════════════════════════════
# ROUTER
# ════════════════════════════════════════════════════════════════════
if not st.session_state.logged_in:
    show_login()
else:
    collection, llm = load_rag_resources()
    show_chat(collection, llm)
