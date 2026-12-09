"""Streamlit UI for the Retail Agentic Decision Assistant.

Bring-your-own-key: each visitor pastes their own Anthropic API key in the
sidebar, so hosting the app costs the deployer nothing.
"""
import os

import streamlit as st

from retail_agent.knowledge_base import ensure_knowledge_base_built
from retail_agent.rag_chain import answer_question

st.set_page_config(page_title="Retail Decision Assistant", page_icon="🛒", layout="centered")


@st.cache_resource(show_spinner="Setting up knowledge base (first run only)...")
def _bootstrap():
    ensure_knowledge_base_built()


_bootstrap()


def _local_default_key() -> str:
    """Pre-fill the sidebar from env/secrets for local development only."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"]
    try:
        return st.secrets["ANTHROPIC_API_KEY"]
    except (FileNotFoundError, KeyError, st.errors.StreamlitSecretNotFoundError):
        return ""


def render_text(text: str):
    # Escape "$" so Streamlit doesn't render a pair of dollar amounts as LaTeX.
    st.markdown(text.replace("$", "\\$"))


def render_sources(docs):
    with st.expander(f"📚 {len(docs)} source(s) retrieved", expanded=False):
        for d in docs:
            st.markdown(
                f"**{d.metadata['source']}** — _{d.metadata['section']}_ "
                f"(distance: {d.metadata.get('distance', 0):.3f})"
            )
            st.text(d.page_content)
            st.divider()


with st.sidebar:
    st.header("Your Anthropic API key")
    api_key = st.text_input(
        "API key",
        value=_local_default_key(),
        type="password",
        placeholder="sk-ant-...",
        help="Used only for your requests in this browser session; never stored or logged.",
        label_visibility="collapsed",
    )
    st.caption("Get a key at [console.anthropic.com](https://console.anthropic.com).")

st.title("🛒 Retail Decision Assistant")
st.caption("LangChain RAG over retail policies, glossaries and store profiles.")

if not api_key:
    st.info("👈 Paste your Anthropic API key in the sidebar to start.", icon="🔑")
    st.stop()

st.session_state.setdefault("rag_turns", [])

for turn in st.session_state.rag_turns:
    with st.chat_message(turn["role"]):
        if turn.get("docs"):
            render_sources(turn["docs"])
        render_text(turn["content"])

if prompt := st.chat_input("Ask about retail operations..."):
    st.session_state.rag_turns.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        render_text(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Searching the knowledge base..."):
            try:
                result = answer_question(prompt, api_key=api_key)
            except Exception as exc:
                st.error(f"Error: {exc}")
                st.stop()
        render_sources(result.docs)
        render_text(result.answer)
    st.session_state.rag_turns.append(
        {"role": "assistant", "content": result.answer, "docs": result.docs}
    )
