"""Shared feature engineering for Part B (churn training/scoring) and Part D (copilot)."""
import numpy as np
import pandas as pd

SNAPSHOT_DATE = "2026-03-31"

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LEAKAGE_COLUMNS = ["closure_request_logged", "next_cycle_recharge_inr"]


def build_subscriber_features(
    subscribers_df: pd.DataFrame,
    recharges_df: pd.DataFrame,
    snapshot_date: str = SNAPSHOT_DATE,
) -> pd.DataFrame:
    """Join recharge-derived features (n_success_6m, n_failed_6m, recency_days) to subscribers.

    Args:
        subscribers_df: Subscriber rows containing subscriber_id and static/viewing columns.
        recharges_df: Clean recharge rows containing subscriber_id, recharge_date, status.
        snapshot_date: Observation cutoff date (YYYY-MM-DD). Only recharges on or before this
            date are aggregated to prevent future data leakage.

    Returns:
        Copy of subscribers_df with n_success_6m, n_failed_6m, and recency_days joined.
        Python None values are converted to np.nan for consistent sklearn imputation.
    """
    subs = subscribers_df.copy()
    rech = recharges_df.copy()

    # Keep only recharges inside the observation window
    snap_ts = pd.Timestamp(snapshot_date)
    rech["recharge_date_dt"] = pd.to_datetime(rech["recharge_date"])
    rech = rech[rech["recharge_date_dt"] <= snap_ts].copy()

    # Aggregate successful and failed recharge counts + last successful recharge date
    rech["is_success"] = (rech["status"] == "success").astype(int)
    rech["is_failed"] = (rech["status"] == "failed").astype(int)
    rech["success_date"] = rech["recharge_date_dt"].where(rech["status"] == "success")

    agg = (
        rech.groupby("subscriber_id", as_index=False)
        .agg(
            n_success_6m=("is_success", "sum"),
            n_failed_6m=("is_failed", "sum"),
            last_success_date=("success_date", "max"),
        )
    )

    merged = subs.merge(agg, on="subscriber_id", how="left")
    merged["n_success_6m"] = merged["n_success_6m"].fillna(0).astype(int)
    merged["n_failed_6m"] = merged["n_failed_6m"].fillna(0).astype(int)
    merged["recency_days"] = (snap_ts - merged["last_success_date"]).dt.days
    merged = merged.drop(columns=["last_success_date"])

    # Ensure SQLite None values become np.nan so SimpleImputer and OneHotEncoder treat them as missing
    merged = merged.replace({None: np.nan})
    for col in NUMERIC_FEATURES:
        if col in merged.columns:
            merged[col] = pd.to_numeric(merged[col], errors="coerce")

    return merged
