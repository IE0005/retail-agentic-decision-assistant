"""Graph routing tests with a scripted stand-in for Claude (no API key needed)."""
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from retail_agent import agent_graph


class ScriptedLLM:
    """Returns pre-written AIMessages in order; records what it was sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        return self.replies.pop(0)


def _tool_call(name, args, call_id):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def _run(monkeypatch, replies):
    llm = ScriptedLLM(replies)
    monkeypatch.setattr(agent_graph, "get_llm", lambda api_key, effort: llm)
    events = list(agent_graph.stream_agent("Does Store 20 Dept 5 need a restock?", api_key="x"))
    return llm, events


def test_agent_calls_tools_then_answers(monkeypatch):
    llm, events = _run(
        monkeypatch,
        [
            _tool_call("query_sales_history", {"store": 20, "dept": 5, "weeks": 4}, "c1"),
            AIMessage(content="Yes, restock: forecast is above recent sales."),
        ],
    )
    kinds = [e.kind for e in events]
    assert kinds == ["tool_call", "tool_result", "answer"]
    assert events[1].tool_call.name == "query_sales_history"
    assert '"store": 20' in events[1].tool_call.output
    assert events[-1].text.startswith("Yes, restock")
    # Second model call saw the tool result.
    assert isinstance(llm.calls[1][-1], ToolMessage)


def test_tool_errors_are_returned_to_the_model(monkeypatch):
    _, events = _run(
        monkeypatch,
        [
            _tool_call("forecast_demand", {"store": 99, "dept": 5}, "c1"),
            AIMessage(content="Store 99 doesn't exist."),
        ],
    )
    assert "does not exist" in events[1].tool_call.output


def test_tool_budget_forces_final_answer(monkeypatch):
    loop = [
        _tool_call("detect_anomalies", {"store": 1, "dept": 1}, f"c{i}")
        for i in range(agent_graph.MAX_TOOL_ROUNDS)
    ]
    llm, events = _run(monkeypatch, [*loop, AIMessage(content="Best answer with what I have.")])
    assert sum(e.kind == "tool_result" for e in events) == agent_graph.MAX_TOOL_ROUNDS
    assert events[-1].text == "Best answer with what I have."
    # The finalize note was sent and kept in history.
    assert llm.calls[-1][-1].content == agent_graph.FINALIZE_NOTE
    assert any(
        isinstance(m, HumanMessage) and m.content == agent_graph.FINALIZE_NOTE
        for m in events[-1].messages
    )


def test_history_carries_into_next_turn(monkeypatch):
    llm, events = _run(monkeypatch, [AIMessage(content="Hello.")])
    history = events[-1].messages
    llm2 = ScriptedLLM([AIMessage(content="Second answer.")])
    monkeypatch.setattr(agent_graph, "get_llm", lambda api_key, effort: llm2)
    out = list(agent_graph.stream_agent("Follow-up?", history=history, api_key="x"))
    assert out[-1].text == "Second answer."
    sent = llm2.calls[0]
    assert [m.content for m in sent[1:]] == [
        "Does Store 20 Dept 5 need a restock?",
        "Hello.",
        "Follow-up?",
    ]


def test_runs_are_named_and_tagged_for_tracing(monkeypatch):
    """LangSmith shows runs under these names/tags; checked locally, nothing is sent."""
    from langchain_core.tracers.context import collect_runs

    from retail_agent.tracing import APP_VERSION

    with collect_runs() as cb:
        _run(monkeypatch, [AIMessage(content="Hi.")])
    root = cb.traced_runs[0]
    assert root.name == "decision-agent"
    assert {"decision-agent", "app", APP_VERSION} <= set(root.tags)
    assert root.extra["metadata"]["app_version"] == APP_VERSION
