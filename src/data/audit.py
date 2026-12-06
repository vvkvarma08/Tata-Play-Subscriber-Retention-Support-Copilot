"""Audit raw CSV tables before cleaning (Part A Task 2)."""
import pandas as pd


def summarize_table(df: pd.DataFrame, table_name: str) -> dict:
    """Return shape, dtypes, and missing-value count and percentage for every column."""
    missing_rows = []
    n_rows = len(df)
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        null_pct = round((null_count / n_rows) * 100.0, 2) if n_rows > 0 else 0.0
        missing_rows.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "missing_count": null_count,
                "missing_pct": null_pct,
            }
        )
    return {
        "table_name": table_name,
        "shape": df.shape,
        "columns": missing_rows,
    }


def audit_raw_data(raw_dir: str = "data/raw") -> dict:
    """Load raw subscribers.csv and recharges.csv and compute all Part A audit checks."""
    subs_raw = pd.read_csv(f"{raw_dir}/subscribers.csv")
    rech_raw = pd.read_csv(f"{raw_dir}/recharges.csv")

    # Age values outside 10-100 (excluding already-missing ages)
    age_numeric = pd.to_numeric(subs_raw["age"], errors="coerce")
    invalid_age_mask = age_numeric.notna() & ((age_numeric < 10) | (age_numeric > 100))

    # Raw amount_inr values that are not plain numbers
    amount_numeric = pd.to_numeric(rech_raw["amount_inr"], errors="coerce")
    non_numeric_amount_count = int(amount_numeric.isna().sum())

    # Recharge rows whose subscriber_id does not exist in subscribers.csv
    valid_subs = set(subs_raw["subscriber_id"].dropna().astype(str))
    orphan_recharges = int((~rech_raw["subscriber_id"].astype(str).isin(valid_subs)).sum())

    return {
        "subscribers_summary": summarize_table(subs_raw, "subscribers.csv"),
        "recharges_summary": summarize_table(rech_raw, "recharges.csv"),
        "subscribers_audit": {
            "total_rows": int(len(subs_raw)),
            "exact_duplicate_rows": int(subs_raw.duplicated().sum()),
            "distinct_subscriber_id": int(subs_raw["subscriber_id"].nunique()),
            "blank_age": int(subs_raw["age"].isna().sum()),
            "age_outside_10_100": int(invalid_age_mask.sum()),
            "blank_payment_mode": int(subs_raw["payment_mode"].isna().sum()),
            "distinct_raw_city_spellings": int(subs_raw["city"].nunique(dropna=True)),
            "raw_city_values": sorted(subs_raw["city"].dropna().unique().tolist()),
            "distinct_raw_auto_renew_spellings": int(subs_raw["auto_renew"].nunique(dropna=True)),
            "raw_auto_renew_values": sorted(subs_raw["auto_renew"].dropna().unique().tolist()),
            "blank_next_cycle_recharge_inr": int(subs_raw["next_cycle_recharge_inr"].isna().sum()),
        },
        "recharges_audit": {
            "total_rows": int(len(rech_raw)),
            "exact_duplicate_rows": int(rech_raw.duplicated().sum()),
            "distinct_recharge_id": int(rech_raw["recharge_id"].nunique()),
            "non_plain_number_amount_inr": non_numeric_amount_count,
            "distinct_raw_status_spellings": int(rech_raw["status"].nunique(dropna=True)),
            "raw_status_values": sorted(rech_raw["status"].dropna().unique().tolist()),
            "orphan_subscriber_rows": orphan_recharges,
        },
    }
