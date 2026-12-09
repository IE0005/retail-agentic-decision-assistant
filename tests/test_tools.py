"""Tool and retriever tests. They run on the real data and index; no API key needed."""
import pytest

from retail_agent.knowledge_base import ensure_knowledge_base_built
from retail_agent.retriever import stores_named
from retail_agent.tools import (
    detect_anomalies,
    forecast_demand,
    query_sales_history,
    run_sql_query,
    search_knowledge_base,
)


@pytest.fixture(scope="session", autouse=True)
def _kb():
    ensure_knowledge_base_built()


def test_store_question_retrieves_that_store_profile_not_a_neighbour():
    sources = [r["source"] for r in search_knowledge_base.invoke({"query": "How does Store 20 do at Christmas?"})]
    assert "store_profiles/store_20.md" in sources
    assert not any(s.startswith("store_profiles/") and s != "store_profiles/store_20.md" for s in sources)


def test_policy_question_retrieves_policy_doc():
    sources = [r["source"] for r in search_knowledge_base.invoke({"query": "safety stock replenishment rule"})]
    assert sources[0] == "inventory_replenishment_policy.md"


def test_trend_question_is_not_crowded_out_by_store_profiles():
    # Regression: before V4, this returned five store profiles and no policy doc.
    sources = [
        r["source"]
        for r in search_knowledge_base.invoke(
            {"query": "Should a sales trend driven by one unusually high week be trusted?"}
        )
    ]
    assert "inventory_replenishment_policy.md" in sources
    assert not any(s.startswith("store_profiles/") for s in sources)


def test_store_question_also_gets_reference_docs():
    # Regression: before V4, the Store 33 type/size question missed the format guide.
    sources = [
        r["source"]
        for r in search_knowledge_base.invoke({"query": "Is Store 33's size consistent with its store type?"})
    ]
    assert "store_profiles/store_33.md" in sources and "store_format_guide.md" in sources


@pytest.mark.parametrize(
    "query,expected",
    [
        ("Compare Store 4 and Store 5", [4, 5]),
        ("Stores 4 and 5 vs 12", [4, 5, 12]),
        ("store #7 sales", [7]),
        ("a 15% lift over 4 weeks", []),
        ("Store 99", []),
    ],
)
def test_store_numbers_parsed_from_question(query, expected):
    assert stores_named(query) == expected


def test_sales_history_and_forecast():
    hist = query_sales_history.invoke({"store": 20, "dept": 5, "weeks": 8})
    assert len(hist["weekly_sales"]) == 8
    fc = forecast_demand.invoke({"store": 20, "dept": 5, "horizon_weeks": 4})
    assert len(fc["forecast"]) == 4 and fc["total_forecast_sales"] > 0


def test_unknown_store_returns_error_not_exception():
    assert "error" in forecast_demand.invoke({"store": 99, "dept": 1})
    assert "error" in detect_anomalies.invoke({"store": 1, "dept": 999})


@pytest.mark.parametrize(
    "sql",
    ["DELETE FROM sales", "SELECT 1; DROP TABLE sales", "WITH x AS (SELECT 1) DELETE FROM sales"],
)
def test_sql_tool_cannot_write(sql):
    assert "error" in run_sql_query.invoke({"sql": sql})
    assert run_sql_query.invoke({"sql": "SELECT COUNT(*) FROM sales"})["rows"][0][0] > 400_000


def test_sql_results_are_capped():
    out = run_sql_query.invoke({"sql": "SELECT * FROM sales"})
    assert len(out["rows"]) == 200 and out["truncated"]
