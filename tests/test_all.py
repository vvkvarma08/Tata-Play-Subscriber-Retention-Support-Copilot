"""End-to-end verification tests for Parts A, B, C, and D acceptance criteria."""
import json
import os
import sqlite3
import unittest
import joblib
import numpy as np
import pandas as pd

import mock_llm
from copilot import build_brief
from llm_client import call_llm, get_client_stats, reset_client_stats
from src.data.audit import audit_raw_data
from src.data.database import run_sql_queries
from src.llm.rag import chunk_text


class TestCapstoneAcceptance(unittest.TestCase):
    """Verify all required files, schemas, checkpoints, and business rules."""

    def test_required_files_exist(self):
        required_paths = [
            "generate_data.py",
            "mock_llm.py",
            "requirements.txt",
            ".gitignore",
            "README.md" if os.path.exists("README.md") else None,
            "llm_client.py",
            "copilot.py",
            "features.py",
            "data/clean/subscribers.csv",
            "data/clean/recharges.csv",
            "data/clean/plans.csv",
            "data/tataplay.db",
            "sql/queries.sql",
            "outputs/churn_model.joblib",
            "outputs/test_scores.csv",
            "outputs/segments.csv",
            "outputs/retention_priority.csv",
            "outputs/ticket_classification.csv",
            "outputs/ticket_extractions.jsonl",
            "outputs/rag_eval.csv",
            "outputs/retention_briefs.jsonl",
        ]
        for path in required_paths:
            if path is not None:
                self.assertTrue(os.path.exists(path), f"Missing required file: {path}")

    def test_part_a_audit_clean_and_sql(self):
        audit = audit_raw_data("data/raw")
        self.assertEqual(audit["subscribers_audit"]["total_rows"], 2415)
        self.assertEqual(audit["subscribers_audit"]["exact_duplicate_rows"], 15)
        self.assertEqual(audit["recharges_audit"]["total_rows"], 13055)
        self.assertEqual(audit["recharges_audit"]["exact_duplicate_rows"], 60)
        self.assertEqual(audit["recharges_audit"]["orphan_subscriber_rows"], 10)

        subs_clean = pd.read_csv("data/clean/subscribers.csv")
        rech_clean = pd.read_csv("data/clean/recharges.csv")
        self.assertEqual(len(subs_clean), 2400)
        self.assertEqual(len(rech_clean), 12985)
        self.assertEqual(int(subs_clean["age"].isna().sum()), 104)
        self.assertEqual(int(subs_clean["payment_mode"].isna().sum()), 114)
        self.assertEqual(int(subs_clean["churned"].sum()), 514)
        self.assertEqual(
            int(rech_clean.loc[rech_clean["status"] == "success", "amount_inr"].sum()),
            6457573,
        )

        with sqlite3.connect("data/tataplay.db") as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
        self.assertTrue({"subscribers", "recharges", "plans"}.issubset(tables))

        sql_out = run_sql_queries("data/tataplay.db", "sql/queries.sql", "data/clean")
        self.assertEqual(len(sql_out["sql_results"]["Q2"]), 76)
        self.assertEqual(len(sql_out["sql_results"]["Q4"]), 5)
        self.assertEqual(int(sql_out["sql_results"]["Q4"].iloc[-1]["running_total_inr"]), 2490)

    def test_part_b_outputs_and_model(self):
        model = joblib.load("outputs/churn_model.joblib")
        self.assertTrue(hasattr(model, "predict_proba"))

        scores = pd.read_csv("outputs/test_scores.csv")
        self.assertEqual(len(scores), 480)
        self.assertEqual(
            list(scores.columns), ["subscriber_id", "churn_probability", "churned"]
        )
        self.assertEqual(int(scores["churned"].sum()), 103)

    def test_part_c_outputs(self):
        segments = pd.read_csv("outputs/segments.csv")
        self.assertEqual(len(segments), 2400)
        self.assertEqual(
            list(segments.columns), ["subscriber_id", "segment_id", "segment_name"]
        )

        prio = pd.read_csv("outputs/retention_priority.csv")
        self.assertEqual(len(prio), 15)
        self.assertEqual(
            list(prio.columns),
            [
                "subscriber_id",
                "churn_probability",
                "predicted_next_recharge_inr",
                "revenue_at_risk_inr",
                "segment_name",
                "churned",
            ],
        )
        self.assertGreaterEqual(int(prio["churned"].sum()), 9)

    def test_part_d_client_and_outputs(self):
        mock_llm.reset()
        reset_client_stats()
        for i in range(9):
            call_llm([{"role": "user", "content": f"msg {i}"}])
        self.assertEqual(get_client_stats()["rate_limit_retries"], 1)
        self.assertEqual(mock_llm._state["calls"], 10)

        cls_df = pd.read_csv("outputs/ticket_classification.csv")
        self.assertEqual(len(cls_df), 146)
        self.assertEqual(
            list(cls_df.columns), ["ticket_id", "true_category", "zero_shot", "few_shot"]
        )

        with open("outputs/ticket_extractions.jsonl", "r", encoding="utf-8") as f:
            ext_lines = [json.loads(line) for line in f]
        self.assertEqual(len(ext_lines), 150)
        self.assertEqual(sum(1 for x in ext_lines if x["status"] == "manual_review"), 4)

        rag_df = pd.read_csv("outputs/rag_eval.csv")
        self.assertEqual(len(rag_df), 16)

        with open("outputs/retention_briefs.jsonl", "r", encoding="utf-8") as f:
            brief_lines = [json.loads(line) for line in f]
        self.assertEqual(len(brief_lines), 15)
        for item in brief_lines:
            facts = item["facts"]
            brief = item["brief"]
            self.assertEqual(facts["subscriber_id"], brief["subscriber_id"])
            self.assertEqual(facts["risk_band"], brief["risk_band"])
            self.assertEqual(brief["policy_source"], "retention_offers_policy.txt")

        # Spot-check build_brief standalone call
        mock_llm.reset()
        sample_sid = str(pd.read_csv("outputs/retention_priority.csv").iloc[0]["subscriber_id"])
        single = build_brief(sample_sid)
        self.assertEqual(single["brief"]["subscriber_id"], sample_sid)

        # Verify chunk_text count on policy files
        total_chunks = 0
        for fname in sorted(os.listdir("data/policies")):
            with open(os.path.join("data/policies", fname), "r", encoding="utf-8") as f:
                total_chunks += len(chunk_text(f.read().strip(), size=400, overlap=60))
        self.assertEqual(total_chunks, 13)


if __name__ == "__main__":
    unittest.main()
