"""Streamlit UI for the Retail Agentic Decision Assistant.

Two modes:
- Decision agent (V3): the LangGraph agent, with a live trace of every tool call.
- Knowledge base only (V2): the LangChain RAG chain, with retrieved sources.

Bring-your-own-key: each visitor pastes their own Anthropic API key in the
sidebar, so hosting the app costs the deployer nothing.
"""
import json
import os

import streamlit as st

from retail_agent.agent_graph import stream_agent
from retail_agent.data import ensure_sqlite_db
from retail_agent.knowledge_base import ensure_knowledge_base_built
from retail_agent.rag_chain import answer_question
from retail_agent.tracing import tracing_enabled

st.set_page_config(page_title="Retail Decision Assistant", page_icon="🛒", layout="centered")

AGENT_MODE = "Decision agent (LangGraph)"
RAG_MODE = "Knowledge base only (RAG)"

AGENT_EXAMPLES = [
    "Does Store 20 need more inventory for Department 5 over the next month?",
    "Why might sales be declining at Store 36, and what should we do about it?",
    "Which 5 stores had the highest holiday-week sales, and what format are they?",
]
RAG_EXAMPLES = [
    "Why was Random Forest chosen over Extra Trees?",
    "How does Store 20 perform during holidays?",
]


@st.cache_resource(show_spinner="Setting up knowledge base and data (first run only)...")
def _bootstrap():
    ensure_knowledge_base_built()
    ensure_sqlite_db()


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


def render_tool_call(call):
    st.markdown(f"**`{call.name}`** `{json.dumps(call.args)}`")
    output = call.output
    try:
        output = json.dumps(json.loads(output), indent=2)
    except (TypeError, ValueError):
        pass
    st.code(output[:4000] + ("\n…" if len(output) > 4000 else ""), language="json")


def render_trace(calls, expanded=False):
    with st.expander(f"🛠️ {len(calls)} tool call(s)", expanded=expanded):
        for call in calls:
            render_tool_call(call)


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
    if tracing_enabled():
        st.caption(
            "🔎 Tracing is on: questions and answers are logged to the app owner's "
            "LangSmith project for debugging and evaluation."
        )
    mode = st.radio("Mode", [AGENT_MODE, RAG_MODE])
    if st.button("Clear conversation"):
        st.session_state.turns = {AGENT_MODE: [], RAG_MODE: []}
        st.session_state.agent_history = []
        st.rerun()
    st.header("About")
    st.write(
        "The decision agent combines a RAG knowledge base, read-only SQL, a trained "
        "demand-forecasting model and anomaly detection. A LangGraph state machine lets "
        "Claude decide which tools to call, loops until it has enough evidence, and "
        "answers with every number traced to a tool result."
    )

st.title("🛒 Retail Decision Assistant")
st.caption(
    "Agentic RAG over Walmart store sales: LangGraph + LangChain + ChromaDB + "
    "a Random Forest forecaster, powered by Claude."
)

if not api_key:
    st.info("👈 Paste your Anthropic API key in the sidebar to start.", icon="🔑")
    st.stop()

st.session_state.setdefault("turns", {AGENT_MODE: [], RAG_MODE: []})
st.session_state.setdefault("agent_history", [])
turns = st.session_state.turns[mode]

if not turns:
    st.markdown("**Try asking:**")
    for example in AGENT_EXAMPLES if mode == AGENT_MODE else RAG_EXAMPLES:
        if st.button(example, key=f"ex-{example}"):
            st.session_state.pending_prompt = example
            st.rerun()

for turn in turns:
    with st.chat_message(turn["role"]):
        if turn.get("tool_calls"):
            render_trace(turn["tool_calls"])
        if turn.get("docs"):
            render_sources(turn["docs"])
        render_text(turn["content"])

prompt = st.chat_input("Ask a question...") or st.session_state.pop("pending_prompt", None)

if prompt:
    turns.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        render_text(prompt)

    with st.chat_message("assistant"):
        try:
            if mode == AGENT_MODE:
                calls, answer = [], None
                with st.status("Thinking...", expanded=True) as status:
                    for event in stream_agent(
                        prompt, history=st.session_state.agent_history, api_key=api_key
                    ):
                        if event.kind == "tool_call":
                            status.update(label=f"Calling `{event.tool_call.name}`...")
                            st.markdown(f"→ `{event.tool_call.name}` `{json.dumps(event.tool_call.args)}`")
                        elif event.kind == "tool_result":
                            calls.append(event.tool_call)
                        else:
                            answer = event.text
                            st.session_state.agent_history = event.messages
                    status.update(
                        label=f"Done: {len(calls)} tool call(s)", state="complete", expanded=False
                    )
                if calls:
                    render_trace(calls)
                render_text(answer)
                turns.append({"role": "assistant", "content": answer, "tool_calls": calls})
            else:
                with st.spinner("Searching the knowledge base..."):
                    result = answer_question(prompt, api_key=api_key)
                render_sources(result.docs)
                render_text(result.answer)
                turns.append({"role": "assistant", "content": result.answer, "docs": result.docs})
        except Exception as exc:
            turns.pop()
            st.error(f"Error: {exc}")
