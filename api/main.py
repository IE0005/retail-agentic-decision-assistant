"""V5: REST API for the decision agent, RAG chain and forecasting tools (FastAPI).

    uvicorn api.main:app --reload
    open http://localhost:8000/docs      # interactive OpenAPI docs

Endpoints
- GET  /health
- POST /rag/ask        knowledge-base answer with sources            (uses Claude)
- POST /agent/ask      LangGraph agent answer with its tool calls    (uses Claude)
- GET  /stores/{store}/departments/{dept}/history|forecast|anomalies (no LLM)

Claude-backed endpoints take the caller's key in the `X-Anthropic-Api-Key`
header (bring-your-own-key, like the Streamlit app). If the header is
absent, the server's ANTHROPIC_API_KEY is used; if neither is set, 401.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Path, Query
from langchain_core.messages import AIMessage, HumanMessage

from retail_agent.agent_graph import stream_agent
from retail_agent.config import MODEL
from retail_agent.data import ensure_sqlite_db
from retail_agent.knowledge_base import ensure_knowledge_base_built
from retail_agent.rag_chain import answer_question
from retail_agent.tools import detect_anomalies, forecast_demand, query_sales_history
from retail_agent.tracing import APP_VERSION, tracing_enabled

from .schemas import AgentRequest, AgentResponse, AskRequest, Health, RagResponse, Source, ToolCallOut


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_knowledge_base_built()
    ensure_sqlite_db()
    yield


app = FastAPI(
    title="Retail Agentic Decision Assistant API",
    version=APP_VERSION,
    description="Agentic RAG over Walmart store sales: LangGraph agent, LangChain RAG, "
    "Random Forest demand forecasts and anomaly detection.",
    lifespan=lifespan,
)

ApiKeyHeader = Annotated[
    str | None,
    Header(alias="X-Anthropic-Api-Key", description="Your Anthropic API key (optional if the server has one)"),
]
Store = Annotated[int, Path(ge=1, le=45, description="Store number, 1-45")]
Dept = Annotated[int, Path(ge=1, le=99, description="Department number")]


def _resolve_key(header_key: str | None) -> str:
    key = header_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise HTTPException(
            status_code=401,
            detail="Send your Anthropic API key in the X-Anthropic-Api-Key header.",
        )
    return key


def _tool_result(result: dict) -> dict:
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result


@app.get("/health", response_model=Health)
def health() -> Health:
    return Health(status="ok", model=MODEL, version=APP_VERSION, tracing=tracing_enabled())


@app.post("/rag/ask", response_model=RagResponse)
def rag_ask(body: AskRequest, x_anthropic_api_key: ApiKeyHeader = None) -> RagResponse:
    """Answer from the knowledge base only, with the excerpts the answer is based on."""
    result = answer_question(body.question, api_key=_resolve_key(x_anthropic_api_key), source="api")
    return RagResponse(
        answer=result.answer,
        sources=[
            Source(
                source=d.metadata["source"],
                section=d.metadata["section"],
                distance=d.metadata.get("distance"),
                text=d.page_content,
            )
            for d in result.docs
        ],
    )


@app.post("/agent/ask", response_model=AgentResponse)
def agent_ask(body: AgentRequest, x_anthropic_api_key: ApiKeyHeader = None) -> AgentResponse:
    """Run the LangGraph decision agent and return its answer and every tool call it made."""
    key = _resolve_key(x_anthropic_api_key)
    history = [
        HumanMessage(t.content) if t.role == "user" else AIMessage(t.content) for t in body.history
    ]
    calls: list[ToolCallOut] = []
    answer = ""
    for event in stream_agent(body.question, history=history, api_key=key, source="api"):
        if event.kind == "tool_result":
            calls.append(
                ToolCallOut(name=event.tool_call.name, args=event.tool_call.args, output=event.tool_call.output)
            )
        elif event.kind == "answer":
            answer = event.text
    return AgentResponse(answer=answer, tool_calls=calls)


@app.get("/stores/{store}/departments/{dept}/history")
def sales_history(store: Store, dept: Dept, weeks: Annotated[int, Query(ge=1, le=143)] = 26) -> dict:
    """Recent weekly sales and summary statistics. No LLM involved."""
    return _tool_result(query_sales_history.invoke({"store": store, "dept": dept, "weeks": weeks}))


@app.get("/stores/{store}/departments/{dept}/forecast")
def forecast(store: Store, dept: Dept, horizon_weeks: Annotated[int, Query(ge=1, le=39)] = 8) -> dict:
    """Random Forest demand forecast for upcoming weeks. No LLM involved."""
    return _tool_result(
        forecast_demand.invoke({"store": store, "dept": dept, "horizon_weeks": horizon_weeks})
    )


@app.get("/stores/{store}/departments/{dept}/anomalies")
def anomalies(
    store: Store,
    dept: Dept,
    lookback_weeks: Annotated[int, Query(ge=4, le=143)] = 16,
    z_threshold: Annotated[float, Query(gt=0, le=10)] = 2.0,
) -> dict:
    """Z-score check for unusual recent weeks. No LLM involved."""
    return _tool_result(
        detect_anomalies.invoke(
            {"store": store, "dept": dept, "lookback_weeks": lookback_weeks, "z_threshold": z_threshold}
        )
    )
