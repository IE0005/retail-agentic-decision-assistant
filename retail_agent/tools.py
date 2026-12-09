"""V3: the agent's tools, defined with LangChain's @tool decorator.

The decorator turns each function's signature and docstring into the JSON
schema Claude sees, which is how function calling works: the model reads
the tool descriptions, decides which to call and with what arguments, and
the graph runs the Python function and returns the result.

Five tools, covering the three earlier projects:
- search_knowledge_base  -> the V2 RAG retriever (policies, glossaries, store profiles)
- run_sql_query          -> read-only SQL over the raw sales tables
- query_sales_history    -> recent weekly sales + summary stats
- forecast_demand        -> the trained Random Forest model
- detect_anomalies       -> z-score spike/drop detection
"""
from __future__ import annotations

import re
import sqlite3
import time
from functools import lru_cache

from langchain_core.tools import tool

from .config import SQLITE_PATH
from .data import FEATURE_COLS, SQL_SCHEMA, TYPE_LABELS, build_datasets, ensure_sqlite_db, get_model
from .rag_chain import get_retriever

MAX_SQL_ROWS = 200
SQL_TIMEOUT_SECONDS = 5


@lru_cache(maxsize=1)
def _retriever():
    return get_retriever(k=5)


def _validate_store_dept(store: int, dept: int) -> str | None:
    history, _ = build_datasets()
    if store not in set(history["Store"]):
        return f"Store {store} does not exist in the dataset (stores are 1-45)."
    if dept not in set(history.loc[history["Store"] == store, "Dept"]):
        return f"Department {dept} was not found at Store {store}."
    return None


@tool
def search_knowledge_base(query: str) -> list[dict]:
    """Search the retail knowledge base: inventory replenishment policy, forecasting
    methodology, anomaly detection methods, holiday and markdown glossaries, store
    format guide, data dictionary, and one data-driven profile per store (1-45).
    Use this for policy, definitions, methodology, and store background. A store's
    profile is returned only when the query names it, e.g. "Store 20 holiday sales".
    Cite the returned `source` when you use an excerpt."""
    return [
        {"source": d.metadata["source"], "section": d.metadata["section"], "text": d.page_content}
        for d in _retriever().invoke(query)
    ]


@tool(description=f"""Run one read-only SQL SELECT query against the raw sales data and
return up to {MAX_SQL_ROWS} rows. Use this for aggregations and comparisons the other tools
don't cover (e.g. ranking stores, year-over-year totals, department mix).

{SQL_SCHEMA}""")
def run_sql_query(sql: str) -> dict:
    statement = sql.strip().rstrip(";").strip()
    if not re.match(r"^(select|with)\b", statement, re.IGNORECASE) or ";" in statement:
        return {"error": "Only a single SELECT (or WITH ... SELECT) statement is allowed."}

    ensure_sqlite_db()
    # mode=ro: the connection itself cannot write, whatever the SQL says.
    conn = sqlite3.connect(f"file:{SQLITE_PATH}?mode=ro", uri=True)
    deadline = time.monotonic() + SQL_TIMEOUT_SECONDS
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    try:
        cur = conn.execute(statement)
        columns = [c[0] for c in cur.description]
        rows = cur.fetchmany(MAX_SQL_ROWS + 1)
    except sqlite3.Error as exc:
        return {"error": f"SQL error: {exc}"}
    finally:
        conn.close()
    return {
        "columns": columns,
        "rows": [list(r) for r in rows[:MAX_SQL_ROWS]],
        "truncated": len(rows) > MAX_SQL_ROWS,
    }


@tool
def query_sales_history(store: int, dept: int, weeks: int = 26) -> dict:
    """Get recent weekly sales for one store and department, with store type/size and
    summary statistics (mean, std, min, max, last week, trailing 4-week average).
    Call this first to see the recent trend before forecasting."""
    if error := _validate_store_dept(store, dept):
        return {"error": error}
    history, _ = build_datasets()
    hist = (
        history[(history["Store"] == store) & (history["Dept"] == dept)]
        .sort_values("Date")
        .tail(weeks)
    )
    sales = hist["Weekly_Sales"].to_numpy()
    last = hist.iloc[-1]
    return {
        "store": store,
        "dept": dept,
        "store_type": TYPE_LABELS.get(int(last["Type"]), "unknown"),
        "store_size_sqft": int(last["Size"]),
        "weekly_sales": [
            {
                "date": r.Date.strftime("%Y-%m-%d"),
                "weekly_sales": round(float(r.Weekly_Sales), 2),
                "is_holiday": bool(r.IsHoliday),
            }
            for r in hist.itertuples()
        ],
        "summary": {
            "mean": round(float(sales.mean()), 2),
            "std": round(float(sales.std()), 2),
            "min": round(float(sales.min()), 2),
            "max": round(float(sales.max()), 2),
            "last_week": round(float(sales[-1]), 2),
            "trailing_4wk_avg": round(float(sales[-4:].mean()), 2),
        },
    }


@tool
def forecast_demand(store: int, dept: int, horizon_weeks: int = 8) -> dict:
    """Forecast upcoming weekly sales for one store and department with the trained
    Random Forest model (validation R^2 0.977, WMAE ~1,623). Uses the known future
    calendar, holiday and economic features for the forecast weeks."""
    if error := _validate_store_dept(store, dept):
        return {"error": error}
    _, future = build_datasets()
    rows = (
        future[(future["Store"] == store) & (future["Dept"] == dept)]
        .sort_values("Date")
        .head(max(1, min(horizon_weeks, 39)))
    )
    if rows.empty:
        return {"error": f"No forecast-period rows for Store {store} / Dept {dept}."}
    preds = get_model().predict(rows[FEATURE_COLS])
    return {
        "store": store,
        "dept": dept,
        "forecast": [
            {
                "date": r.Date.strftime("%Y-%m-%d"),
                "forecast_sales": round(float(p), 2),
                "is_holiday": bool(r.IsHoliday),
            }
            for r, p in zip(rows.itertuples(), preds)
        ],
        "total_forecast_sales": round(float(preds.sum()), 2),
        "avg_weekly_forecast": round(float(preds.mean()), 2),
    }


@tool
def detect_anomalies(
    store: int, dept: int, lookback_weeks: int = 16, z_threshold: float = 2.0
) -> dict:
    """Flag statistically unusual recent weeks (spikes or drops) for one store and
    department using z-scores against a non-holiday baseline. Use this to judge
    whether a recent change is a one-off or a real trend before recommending action."""
    if error := _validate_store_dept(store, dept):
        return {"error": error}
    history, _ = build_datasets()
    hist = (
        history[(history["Store"] == store) & (history["Dept"] == dept)]
        .sort_values("Date")
        .tail(lookback_weeks)
    )
    if len(hist) < 4:
        return {"error": "Not enough history to evaluate anomalies (need at least 4 weeks)."}
    non_holiday = hist.loc[~hist["IsHoliday"].astype(bool), "Weekly_Sales"]
    baseline = non_holiday if len(non_holiday) >= 4 else hist["Weekly_Sales"]
    mean, std = float(baseline.mean()), float(baseline.std())
    anomalies = []
    for r in hist.itertuples():
        z = 0.0 if std == 0 else (r.Weekly_Sales - mean) / std
        if abs(z) >= z_threshold:
            anomalies.append(
                {
                    "date": r.Date.strftime("%Y-%m-%d"),
                    "weekly_sales": round(float(r.Weekly_Sales), 2),
                    "z_score": round(float(z), 2),
                    "direction": "spike" if z > 0 else "drop",
                    "is_holiday": bool(r.IsHoliday),
                }
            )
    return {
        "store": store,
        "dept": dept,
        "weeks_evaluated": len(hist),
        "baseline_mean": round(mean, 2),
        "baseline_std": round(std, 2),
        "anomalies": anomalies,
    }


TOOLS = [search_knowledge_base, run_sql_query, query_sales_history, forecast_demand, detect_anomalies]
