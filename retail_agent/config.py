"""Shared paths, model settings and the LangChain chat-model factory."""
from __future__ import annotations

import os
from pathlib import Path

from langchain_anthropic import ChatAnthropic

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "knowledge_base" / "docs"
STORE_PROFILES_DIR = DOCS_DIR / "store_profiles"
CHROMA_DIR = ROOT / "chroma_db"
SQLITE_PATH = DATA_DIR / "retail.db"

COLLECTION_NAME = "retail_knowledge_base"

MODEL = os.environ.get("AGENT_MODEL", "claude-opus-5-5")
MAX_TOKENS = 16000


def get_api_key(api_key: str | None = None) -> str:
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError(
            "No Anthropic API key provided. Paste one into the Streamlit sidebar, "
            "or set ANTHROPIC_API_KEY for local development."
        )
    return key


def get_llm(api_key: str | None = None, effort: str = "medium") -> ChatAnthropic:
    """Return a LangChain chat model backed by Claude.

    `effort` sets output_config.effort -- how much the model thinks before
    answering. Grounded RAG answers need little ("low"); the agent, which
    has to plan which tools to call, gets "medium".
    """
    return ChatAnthropic(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        effort=effort,
        api_key=get_api_key(api_key),
    )
