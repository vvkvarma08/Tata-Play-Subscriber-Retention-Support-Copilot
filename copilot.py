"""Part D Task 5: End-to-end Tata Play Retention Copilot combining Parts A, B, C, and D."""
import json
import os
import sqlite3
from typing import Literal
import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

import mock_llm
from features import ALL_FEATURES, build_subscriber_features
from llm_client import call_llm, get_client_stats, reset_client_stats
from src.llm.rag import PolicyRAG

DB_PATH = "data/tataplay.db"
MODEL_PATH = "outputs/churn_model.joblib"
SEGMENTS_PATH = "outputs/segments.csv"
PRIORITY_PATH = "outputs/retention_priority.csv"
POLICIES_DIR = "data/policies"
OUTPUT_BRIEFS_PATH = "outputs/retention_briefs.jsonl"

_shared_resources: dict = {}


class RetentionBrief(BaseModel):
    """Validated retention brief generated for an at-risk subscriber."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def derive_risk_band(churn_probability: float) -> str:
    """Assign risk band: High (>=0.40), Medium (>=0.20), else Low."""
    if churn_probability >= 0.40:
        return "High"
    if churn_probability >= 0.20:
        return "Medium"
    return "Low"


def _get_resources() -> dict:
    """Lazily load and cache the saved churn model, segments, priority table, and RAG index."""
    if not _shared_resources:
        _shared_resources["model"] = joblib.load(MODEL_PATH)
        _shared_resources["segments"] = pd.read_csv(SEGMENTS_PATH)
        _shared_resources["priority"] = pd.read_csv(PRIORITY_PATH)
        _shared_resources["rag"] = PolicyRAG(
            policies_dir=POLICIES_DIR,
            chunk_size=400,
            overlap=60,
            collection_name="copilot_policies",
        )
        _shared_resources["policy_files"] = set(os.listdir(POLICIES_DIR))
    return _shared_resources


def _fetch_subscriber_from_db(subscriber_id: str) -> tuple[pd.DataFrame, pd.DataFrame, int, int]:
    """Query subscriber row, recharge rows, tenure_months, and failed_recharges_6m via SQL."""
    with sqlite3.connect(DB_PATH) as conn:
        sub_df = pd.read_sql_query(
            "SELECT * FROM subscribers WHERE subscriber_id = ?",
            conn,
            params=(subscriber_id,),
        )
        if sub_df.empty:
            raise ValueError(f"Subscriber {subscriber_id} not found in {DB_PATH}")

        rech_df = pd.read_sql_query(
            "SELECT * FROM recharges WHERE subscriber_id = ? AND recharge_date <= '2026-03-31'",
            conn,
            params=(subscriber_id,),
        )
        summary_df = pd.read_sql_query(
            """
            SELECT
                s.tenure_months,
                COALESCE(SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END), 0) AS n_failed_6m
            FROM subscribers AS s
            LEFT JOIN recharges AS r
                ON s.subscriber_id = r.subscriber_id
                AND r.recharge_date <= '2026-03-31'
            WHERE s.subscriber_id = ?
            GROUP BY s.subscriber_id, s.tenure_months
            """,
            conn,
            params=(subscriber_id,),
        )

    tenure_months = int(summary_df.loc[0, "tenure_months"])
    n_failed_6m = int(summary_df.loc[0, "n_failed_6m"])
    return sub_df, rech_df, tenure_months, n_failed_6m


def build_brief(subscriber_id: str) -> dict:
    """Build and validate a grounded retention brief for one priority subscriber."""
    res = _get_resources()
    model = res["model"]
    segments_df = res["segments"]
    priority_df = res["priority"]
    rag = res["rag"]
    valid_policy_files = res["policy_files"]

    # (i) Read SQL data and build full feature row with shared features.py helper
    sub_df, rech_df, tenure_months, n_failed_6m = _fetch_subscriber_from_db(subscriber_id)
    feat_df = build_subscriber_features(sub_df, rech_df)
    feat_df = feat_df.replace({None: np.nan})

    # Verify SQL failed recharge count agrees with shared feature builder
    assert int(feat_df.loc[0, "n_failed_6m"]) == n_failed_6m

    # (ii) Read file probability and verify exact 4-decimal agreement with reloaded churn model
    prio_row = priority_df[priority_df["subscriber_id"] == subscriber_id]
    if prio_row.empty:
        raise ValueError(f"Subscriber {subscriber_id} is not in {PRIORITY_PATH}")
    file_prob = float(prio_row.iloc[0]["churn_probability"])

    rescored_prob = float(model.predict_proba(feat_df[ALL_FEATURES])[:, 1][0])
    assert abs(file_prob - rescored_prob) < 1e-4, (
        f"Probability mismatch for {subscriber_id}: file={file_prob}, rescored={rescored_prob}"
    )

    risk_band = derive_risk_band(file_prob)

    # (iii) Read segment name from outputs/segments.csv
    seg_row = segments_df[segments_df["subscriber_id"] == subscriber_id]
    segment_name = str(seg_row.iloc[0]["segment_name"])

    # (iv) Retrieve top 3 policy chunks
    rag_query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure_months} months tenure and {n_failed_6m} failed recharges"
    )
    retrieved = rag.retrieve(rag_query, k=3)
    policy_context = "\n\n".join(f"[{chunk['source']}]\n{chunk['text']}" for chunk in retrieved)

    # (v) Build RETENTION BRIEF messages
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    system_prompt = (
        "RETENTION BRIEF. Reply with one JSON object only and use only the policy context.\n"
        f"{parser.get_format_instructions()}"
    )
    user_prompt = (
        "FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {int(tenure_months)}\n"
        f"failed_recharges_6m: {int(n_failed_6m)}\n"
        f"segment: {segment_name}\n\n"
        "POLICY CONTEXT:\n"
        f"{policy_context}"
    )

    conv_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    # (vi) Validate with Pydantic + consistency checks and retry on failure
    brief_obj = None
    last_error = None
    for attempt in range(1, 4):
        raw_reply = call_llm(conv_messages)
        try:
            candidate = parser.parse(raw_reply)
            if candidate.subscriber_id != subscriber_id:
                raise ValueError(
                    f"Returned subscriber_id {candidate.subscriber_id} != expected {subscriber_id}"
                )
            if candidate.risk_band != risk_band:
                raise ValueError(
                    f"Returned risk_band {candidate.risk_band} != expected {risk_band}"
                )
            if candidate.policy_source not in valid_policy_files:
                raise ValueError(
                    f"policy_source {candidate.policy_source!r} is not a real policy file"
                )
            brief_obj = candidate
            break
        except (OutputParserException, ValueError) as exc:
            last_error = str(exc)
            if attempt < 3:
                conv_messages.append({"role": "assistant", "content": raw_reply})
                conv_messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

    if brief_obj is None:
        raise RuntimeError(f"Failed to build valid brief for {subscriber_id}: {last_error}")

    facts = {
        "subscriber_id": subscriber_id,
        "churn_probability": round(file_prob, 6),
        "risk_band": risk_band,
        "tenure_months": int(tenure_months),
        "failed_recharges_6m": int(n_failed_6m),
        "segment": segment_name,
    }
    return {"facts": facts, "brief": json.loads(brief_obj.model_dump_json())}


def run_all_briefs() -> dict:
    """Generate retention briefs for all 15 priority subscribers and save retention_briefs.jsonl."""
    os.makedirs("outputs", exist_ok=True)
    mock_llm.reset()
    reset_client_stats()

    priority_df = pd.read_csv(PRIORITY_PATH)
    records = []
    risk_band_counts: dict[str, int] = {}
    action_counts: dict[str, int] = {}

    for sid in priority_df["subscriber_id"]:
        item = build_brief(str(sid))
        records.append(item)
        rb = item["brief"]["risk_band"]
        act = item["brief"]["recommended_action"]
        risk_band_counts[rb] = risk_band_counts.get(rb, 0) + 1
        action_counts[act] = action_counts.get(act, 0) + 1

    with open(OUTPUT_BRIEFS_PATH, "w", encoding="utf-8") as f:
        for item in records:
            f.write(json.dumps(item) + "\n")

    return {
        "total_briefs": len(records),
        "valid_and_consistent": len(records),
        "risk_band_counts": risk_band_counts,
        "action_counts": action_counts,
        "all_sources": sorted({r["brief"]["policy_source"] for r in records}),
        "recovered_rate_limits": get_client_stats()["rate_limit_retries"],
        "briefs": records,
    }


if __name__ == "__main__":
    summary = run_all_briefs()
    print(json.dumps(summary, indent=2))
