"""Streamlit chat UI — a thin client of the access-plane API.

This UI contains **no business logic**. It is purely a presentation layer that
talks to the FastAPI access plane over HTTP. It does not import the agent,
auth, or session services and has no knowledge of how responses are produced;
it only knows the public API contract (``/chat``, ``/health``).

Run with::

    streamlit run app/ui_streamlit.py

Configure the backend URL via the sidebar or the ``APP_BACKEND_URL`` env var.
"""

from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st

DEFAULT_BACKEND_URL = os.getenv("APP_BACKEND_URL", "http://localhost:8000")
REQUEST_TIMEOUT = 60


# --------------------------------------------------------------------------- #
# API client helpers (the only place this UI touches the network)
# --------------------------------------------------------------------------- #
def _headers(token: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def check_health(backend_url: str) -> tuple[bool, str]:
    """Return (ok, detail) for the backend health endpoint."""
    try:
        resp = requests.get(f"{backend_url}/health", timeout=5)
        resp.raise_for_status()
        data = resp.json()
        return True, f"{data.get('status', 'ok')} · {data.get('environment', '?')}"
    except requests.RequestException as exc:
        return False, str(exc)


def send_chat(
    backend_url: str, message: str, session_id: str | None, token: str | None
) -> dict[str, Any]:
    """POST a chat turn and return the parsed JSON response."""
    payload = {"message": message, "session_id": session_id, "stream": False}
    resp = requests.post(
        f"{backend_url}/chat",
        json=payload,
        headers=_headers(token),
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
def _init_state() -> None:
    st.session_state.setdefault("messages", [])  # list[{role, content}]
    st.session_state.setdefault("session_id", None)


def render() -> None:
    """Render the Streamlit page."""
    st.set_page_config(page_title="Agentic RAG", page_icon="🧠", layout="centered")
    _init_state()

    with st.sidebar:
        st.header("Connection")
        backend_url = st.text_input("Backend URL", value=DEFAULT_BACKEND_URL).rstrip("/")
        token = st.text_input("Access token", type="password", value="")

        ok, detail = check_health(backend_url)
        if ok:
            st.success(f"Backend healthy · {detail}")
            st.caption("Authenticated" if token else "Anonymous (placeholder auth)")
        else:
            st.error(f"Backend unreachable: {detail}")

        st.divider()
        if st.button("New conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.session_id = None
            st.rerun()
        st.caption(f"Session: {st.session_state.session_id or '— (new)'}")

    st.title("🧠 Agentic RAG")
    st.caption("Client & Access Plane · streaming-ready chat UI")

    # Replay history.
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask something…")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()  # streaming placeholder (token updates land here)
        placeholder.markdown("_Thinking…_")
        try:
            data = send_chat(
                backend_url, prompt, st.session_state.session_id, token or None
            )
        except requests.RequestException as exc:
            placeholder.error(f"Request failed: {exc}")
            return

        st.session_state.session_id = data.get("session_id")
        answer = data.get("message", {}).get("content", "(no content)")
        placeholder.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    render()
