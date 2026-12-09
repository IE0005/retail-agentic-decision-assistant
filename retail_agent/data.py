"""Sales data: feature engineering for the forecast model, and a SQLite copy for SQL.

`build_datasets` mirrors the feature engineering used to train
models/sales_model.pkl (from the walmart-sales-forecast-agent project), so
the forecast tool feeds the model exactly the features it was trained on.
"""
from __future__ import annotations

import sqlite3
from functools import lru_cache

import joblib
import pandas as pd

from .config import DATA_DIR, MODELS_DIR, SQLITE_PATH

MARKDOWN_COLS = ["MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5"]
FEATURE_COLS = [
    "Store", "Dept", "IsHoliday", "Size", "Week", "Type", "Year", "Day",
    "Month", "Temperature", "Fuel_Price", "CPI", "Unemployment",
    "SuperBowlWeek", "LaborDay", "Thanksgiving", "Christmas",
    "MarkdownsSum",
]
TYPE_MAP = {"A": 1, "B": 2, "C": 3}
TYPE_LABELS = {v: k for k, v in TYPE_MAP.items()}


def _load_raw():
    return (
        pd.read_csv(DATA_DIR / "train.csv"),
        pd.read_csv(DATA_DIR / "test.csv"),
        pd.read_csv(DATA_DIR / "features.csv"),
        pd.read_csv(DATA_DIR / "stores.csv"),
    )


def _engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["SuperBowlWeek"] = (df["Week"] == 6).astype(int)
    df["LaborDay"] = (df["Week"] == 36).astype(int)
    df["Thanksgiving"] = (df["Week"] == 47).astype(int)
    df["Christmas"] = (df["Week"] == 52).astype(int)
    df["MarkdownsSum"] = df[MARKDOWN_COLS].sum(axis=1)
    df["Type"] = df["Type"].map(TYPE_MAP)
    df["IsHoliday"] = df["IsHoliday"].astype(int)
    return df


@lru_cache(maxsize=1)
def build_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (history with Weekly_Sales, future weeks to forecast), both feature-engineered."""
    train, test, features, stores = _load_raw()

    features = features.copy()
    features[MARKDOWN_COLS] = features[MARKDOWN_COLS].fillna(0)
    features["CPI"] = features["CPI"].fillna(features["CPI"].median())
    features["Unemployment"] = features["Unemployment"].fillna(features["Unemployment"].median())

    fs = features.merge(stores, on="Store")
    fs["Date"] = pd.to_datetime(fs["Date"])
    fs["Year"] = fs["Date"].dt.year
    fs["Month"] = fs["Date"].dt.month
    fs["Week"] = fs["Date"].dt.isocalendar().week.astype(int)
    fs["Day"] = fs["Date"].dt.day

    train["Date"] = pd.to_datetime(train["Date"])
    test["Date"] = pd.to_datetime(test["Date"])
    keys = ["Store", "Date", "IsHoliday"]
    return (
        _engineer(train.merge(fs, how="inner", on=keys)),
        _engineer(test.merge(fs, how="inner", on=keys)),
    )


@lru_cache(maxsize=1)
def get_model():
    return joblib.load(MODELS_DIR / "sales_model.pkl")


def ensure_sqlite_db() -> None:
    """Load the raw CSVs into a local SQLite file for the SQL tool (first run only)."""
    if SQLITE_PATH.exists():
        return
    train, _, features, stores = _load_raw()
    tmp = SQLITE_PATH.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    with sqlite3.connect(tmp) as conn:
        train.to_sql("sales", conn, index=False)
        stores.to_sql("stores", conn, index=False)
        features.to_sql("features", conn, index=False)
        conn.execute("CREATE INDEX idx_sales_store_dept ON sales(Store, Dept)")
    tmp.replace(SQLITE_PATH)


SQL_SCHEMA = """Tables (SQLite):
- sales(Store INTEGER, Dept INTEGER, Date TEXT 'YYYY-MM-DD', Weekly_Sales REAL, IsHoliday INTEGER 0/1)
  weekly sales per store and department, 2010-02-05 to 2012-10-26
- stores(Store INTEGER, Type TEXT 'A'/'B'/'C', Size INTEGER square feet)
- features(Store INTEGER, Date TEXT, Temperature REAL, Fuel_Price REAL,
  MarkDown1..MarkDown5 REAL (promotional markdowns, often NULL), CPI REAL,
  Unemployment REAL, IsHoliday INTEGER)"""
