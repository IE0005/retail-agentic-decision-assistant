"""V3: the decision agent as an explicit LangGraph state machine.

                 ┌──────────────────────────────────────────┐
                 ▼                                          │
    START ──> agent ──(tool calls?)── yes ──> tools ──(budget left?)── yes
                 │                                │
                 no                               no
                 ▼                                ▼
                END <──────────────────────── finalize

- agent:    Claude, with the five tools bound, decides what evidence it needs.
- tools:    runs the requested tools (in parallel when Claude asks for several).
- finalize: if the tool budget runs out, Claude must answer with what it has.

The "is the evidence sufficient?" decision lives in the agent node: Claude
keeps calling tools until it can answer, and the conditional edges route on
what it returned.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from .config import get_llm
from .tools import TOOLS
from .tracing import run_config

MAX_TOOL_ROUNDS = 6

SYSTEM_PROMPT = """You are a retail decision-support assistant for Walmart store and inventory
managers. You answer questions about sales performance, demand, inventory and policy by
gathering evidence with your tools, never from guesswork.

Tools:
- search_knowledge_base: company policy (e.g. inventory replenishment rules), forecasting and
  anomaly-detection methodology, glossaries, and a data-driven profile for each store.
- run_sql_query: read-only SQL over the raw sales, stores and features tables.
- query_sales_history: recent weekly sales and summary stats for a store + department.
- forecast_demand: the trained Random Forest forecast for upcoming weeks.
- detect_anomalies: z-score check for unusual recent spikes or drops.

How to work:
- Plan which evidence the question needs, then call the tools. Call independent tools in
  parallel in the same turn.
- For a store + department demand or restocking question, use the sales history and the
  forecast, check anomalies before trusting a recent change, and look up the replenishment
  policy in the knowledge base before recommending an action.
- If a question names a store but no department, use run_sql_query to find the relevant
  departments (for example the largest by sales) rather than asking the user.
- Every number in your answer must come from a tool result. Cite knowledge-base sources as
  (Source: <filename>).
- If something doesn't exist in the data, say so plainly.

Answer for a busy manager: lead with the recommendation or direct answer, then the key
numbers behind it, then any caveats. Keep it short."""

FINALIZE_NOTE = (
    "Tool budget reached. Do not call more tools. Answer now with the evidence you already "
    "have, and say what you could not check."
)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    tool_rounds: int


def build_agent_graph(api_key: str | None = None, effort: str = "medium"):
    llm = get_llm(api_key, effort=effort)
    llm_with_tools = llm.bind_tools(TOOLS)
    tool_node = ToolNode(TOOLS)

    def agent(state: AgentState) -> dict:
        response = llm_with_tools.invoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])
        return {"messages": [response]}

    def tools(state: AgentState) -> dict:
        result = tool_node.invoke({"messages": state["messages"]})
        return {"messages": result["messages"], "tool_rounds": state.get("tool_rounds", 0) + 1}

    def finalize(state: AgentState) -> dict:
        # The note is saved into state too, so the history sent on later turns
        # matches what Claude actually saw (conversation history stays append-only).
        note = HumanMessage(FINALIZE_NOTE)
        response = llm_with_tools.invoke([SystemMessage(SYSTEM_PROMPT), *state["messages"], note])
        # If Claude still asks for a tool, keep only its text so the turn ends cleanly.
        if response.tool_calls:
            response = AIMessage(content=response.text or "I ran out of tool budget before finishing.")
        return {"messages": [note, response]}

    def route_after_agent(state: AgentState) -> str:
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

    def route_after_tools(state: AgentState) -> str:
        return "finalize" if state["tool_rounds"] >= MAX_TOOL_ROUNDS else "agent"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("tools", tools)
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route_after_agent, ["tools", END])
    graph.add_conditional_edges("tools", route_after_tools, ["agent", "finalize"])
    graph.add_edge("finalize", END)
    return graph.compile()


@dataclass
class ToolCall:
    name: str
    args: dict
    output: str = ""


@dataclass
class AgentEvent:
    """One step of a run, for showing progress in the UI."""

    kind: str  # "tool_call" | "tool_result" | "answer"
    tool_call: ToolCall | None = None
    text: str = ""
    messages: list = field(default_factory=list)


def _answer_text(message: AIMessage) -> str:
    if message.response_metadata.get("stop_reason") == "refusal":
        return "I'm not able to help with that request."
    return message.text or "(no answer returned)"


def stream_agent(
    question: str, history: list | None = None, api_key: str | None = None, source: str = "app"
) -> Iterator[AgentEvent]:
    """Run one user turn, yielding each tool call/result as it happens, then the answer.

    `history` is the list of LangChain messages from earlier turns; the final
    "answer" event carries the updated list to pass into the next turn.
    """
    graph = build_agent_graph(api_key)
    messages = [*(history or []), HumanMessage(question)]
    pending: dict[str, ToolCall] = {}

    for update in graph.stream(
        {"messages": messages, "tool_rounds": 0},
        stream_mode="updates",
        config={"recursion_limit": 4 * MAX_TOOL_ROUNDS, **run_config("decision-agent", source)},
    ):
        for node_output in update.values():
            for msg in node_output.get("messages", []):
                messages.append(msg)
                if isinstance(msg, AIMessage):
                    for tc in msg.tool_calls:
                        pending[tc["id"]] = ToolCall(name=tc["name"], args=tc["args"])
                        yield AgentEvent(kind="tool_call", tool_call=pending[tc["id"]])
                elif isinstance(msg, ToolMessage) and msg.tool_call_id in pending:
                    call = pending.pop(msg.tool_call_id)
                    call.output = msg.text
                    yield AgentEvent(kind="tool_result", tool_call=call)

    yield AgentEvent(kind="answer", text=_answer_text(messages[-1]), messages=messages)
