"""V4: LangSmith tracing, switched on by environment variables only.

LangChain and LangGraph send a trace of every run (each LLM call, retriever
call and tool call, with inputs, outputs, latency and token usage) to
LangSmith when these are set:

    LANGSMITH_TRACING=true
    LANGSMITH_API_KEY=lsv2_...
    LANGSMITH_PROJECT=retail-agentic-decision-assistant   # optional

Nothing here is needed to make tracing work; this module just names the
runs and tags them so they are easy to filter in the LangSmith UI.

Privacy: with tracing on, every question and answer goes to the LangSmith
account of whoever deployed the app. The Streamlit app says so in its
sidebar when tracing is enabled.
"""
from __future__ import annotations

import os

APP_VERSION = "v5"


def tracing_enabled() -> bool:
    flag = os.environ.get("LANGSMITH_TRACING", os.environ.get("LANGCHAIN_TRACING_V2", ""))
    key = os.environ.get("LANGSMITH_API_KEY", os.environ.get("LANGCHAIN_API_KEY", ""))
    return flag.lower() in {"true", "1"} and bool(key)


def run_config(run_name: str, source: str = "app", **metadata) -> dict:
    """LangChain run config: a readable run name plus tags/metadata for filtering."""
    return {
        "run_name": run_name,
        "tags": [run_name, source, APP_VERSION],
        "metadata": {"source": source, "app_version": APP_VERSION, **metadata},
    }
