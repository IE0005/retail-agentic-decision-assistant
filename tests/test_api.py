"""API tests: validation, auth, the no-LLM endpoints, and the agent endpoint with a scripted model."""
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from api.main import app
from retail_agent import agent_graph
from tests.test_agent_graph import ScriptedLLM, _tool_call


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs the startup hook (index + SQLite)
        yield c


@pytest.fixture
def no_server_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model"]


def test_forecast_endpoint(client):
    r = client.get("/stores/20/departments/5/forecast", params={"horizon_weeks": 3})
    assert r.status_code == 200
    assert len(r.json()["forecast"]) == 3


@pytest.mark.parametrize(
    "url",
    [
        "/stores/0/departments/5/forecast",
        "/stores/46/departments/5/forecast",
        "/stores/20/departments/5/forecast?horizon_weeks=500",
        "/stores/abc/departments/5/history",
    ],
)
def test_invalid_input_is_rejected_before_running(client, url):
    assert client.get(url).status_code == 422


def test_unknown_department_is_404(client):
    r = client.get("/stores/1/departments/15/anomalies")
    assert r.status_code == 404 and "not found" in r.json()["detail"]


def test_llm_endpoints_need_a_key(client, no_server_key):
    assert client.post("/rag/ask", json={"question": "What is WMAE?"}).status_code == 401
    assert client.post("/agent/ask", json={"question": "Forecast Store 1 Dept 1"}).status_code == 401


def test_question_validation(client):
    assert client.post("/rag/ask", json={"question": ""}).status_code == 422
    bad_role = {"question": "Hi there", "history": [{"role": "system", "content": "x"}]}
    assert client.post("/agent/ask", json=bad_role).status_code == 422


def test_agent_endpoint_returns_answer_and_tool_calls(client, monkeypatch):
    llm = ScriptedLLM(
        [
            _tool_call("forecast_demand", {"store": 20, "dept": 5, "horizon_weeks": 2}, "c1"),
            AIMessage(content="Forecast is about $45k/week."),
        ]
    )
    monkeypatch.setattr(agent_graph, "get_llm", lambda api_key, effort: llm)
    r = client.post(
        "/agent/ask",
        headers={"X-Anthropic-Api-Key": "sk-ant-test"},
        json={
            "question": "Forecast Store 20 Dept 5",
            "history": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello, how can I help?"},
            ],
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Forecast is about $45k/week."
    assert body["tool_calls"][0]["name"] == "forecast_demand"
    assert '"total_forecast_sales"' in body["tool_calls"][0]["output"]
    # Earlier turns reached the model in order.
    assert [m.content for m in llm.calls[0][1:]] == ["Hi", "Hello, how can I help?", "Forecast Store 20 Dept 5"]
