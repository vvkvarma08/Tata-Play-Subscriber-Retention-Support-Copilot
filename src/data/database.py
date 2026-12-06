"""SQLite storage and SQL query execution for Part A Task 5."""
import os
import sqlite3
import pandas as pd


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS recharges;
DROP TABLE IF EXISTS subscribers;
DROP TABLE IF EXISTS plans;

CREATE TABLE plans (
    plan_id TEXT PRIMARY KEY,
    plan_name TEXT NOT NULL,
    monthly_price_inr INTEGER NOT NULL,
    hd_included INTEGER NOT NULL,
    channel_count INTEGER NOT NULL
);

CREATE TABLE subscribers (
    subscriber_id TEXT PRIMARY KEY,
    city TEXT NOT NULL,
    plan_id TEXT NOT NULL,
    tenure_months INTEGER NOT NULL,
    age REAL,
    payment_mode TEXT,
    auto_renew TEXT NOT NULL,
    add_on_count INTEGER NOT NULL,
    monthly_recharge_inr INTEGER NOT NULL,
    hours_watched_per_week REAL NOT NULL,
    hd_hours_per_week REAL NOT NULL,
    sports_hours_per_week REAL NOT NULL,
    channels_watched INTEGER NOT NULL,
    support_calls_90d INTEGER NOT NULL,
    closure_request_logged TEXT NOT NULL,
    next_cycle_recharge_inr REAL,
    churned INTEGER NOT NULL,
    FOREIGN KEY (plan_id) REFERENCES plans (plan_id)
);

CREATE TABLE recharges (
    recharge_id TEXT PRIMARY KEY,
    subscriber_id TEXT NOT NULL,
    recharge_date TEXT NOT NULL,
    amount_inr INTEGER NOT NULL,
    status TEXT NOT NULL,
    channel TEXT NOT NULL,
    FOREIGN KEY (subscriber_id) REFERENCES subscribers (subscriber_id)
);
"""


def build_sqlite_database(
    clean_dir: str = "data/clean",
    db_path: str = "data/tataplay.db",
) -> None:
    """Create data/tataplay.db with primary/foreign keys and load clean CSV tables via to_sql."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    plans = pd.read_csv(f"{clean_dir}/plans.csv")
    subscribers = pd.read_csv(f"{clean_dir}/subscribers.csv")
    recharges = pd.read_csv(f"{clean_dir}/recharges.csv")

    with sqlite3.connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        plans.to_sql("plans", conn, if_exists="append", index=False)
        subscribers.to_sql("subscribers", conn, if_exists="append", index=False)
        recharges.to_sql("recharges", conn, if_exists="append", index=False)


def parse_named_queries(sql_path: str = "sql/queries.sql") -> dict[str, str]:
    """Read Q1..Q4 statements from sql/queries.sql."""
    with open(sql_path, "r", encoding="utf-8") as f:
        text = f.read()

    queries = {}
    current_name = None
    current_lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("-- Q"):
            if current_name and current_lines:
                queries[current_name] = "\n".join(current_lines).strip()
            current_name = stripped.split(":")[0].replace("-- ", "").strip()
            current_lines = []
        elif not stripped.startswith("--"):
            if current_name is not None:
                current_lines.append(line)
    if current_name and current_lines:
        queries[current_name] = "\n".join(current_lines).strip()
    return queries


def run_sql_queries(
    db_path: str = "data/tataplay.db",
    sql_path: str = "sql/queries.sql",
    clean_dir: str = "data/clean",
) -> dict:
    """Execute Q1..Q4 from sql/queries.sql and verify Q1 against a pandas groupby."""
    queries = parse_named_queries(sql_path)
    results = {}
    with sqlite3.connect(db_path) as conn:
        for name, sql in queries.items():
            results[name] = pd.read_sql_query(sql, conn)

    # Confirm one row of Q1 using pandas groupby
    subs = pd.read_csv(f"{clean_dir}/subscribers.csv")
    plans = pd.read_csv(f"{clean_dir}/plans.csv")
    rech = pd.read_csv(f"{clean_dir}/recharges.csv")
    succ = rech[rech["status"] == "success"]
    merged = succ.merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id").merge(
        plans[["plan_id", "plan_name"]], on="plan_id"
    )
    pandas_q1 = (
        merged.groupby("plan_name", as_index=False)
        .agg(
            total_revenue_inr=("amount_inr", "sum"),
            avg_recharge_inr=("amount_inr", "mean"),
            distinct_subscribers=("subscriber_id", "nunique"),
        )
        .sort_values("total_revenue_inr", ascending=False)
    )
    pandas_q1["avg_recharge_inr"] = pandas_q1["avg_recharge_inr"].round(2)

    return {"sql_results": results, "pandas_q1_check": pandas_q1}
