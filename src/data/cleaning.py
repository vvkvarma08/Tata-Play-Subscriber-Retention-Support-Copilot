"""Clean raw subscribers, recharges, and plans tables (Part A Tasks 3-4).

Note: Missing values (such as age and payment_mode) are intentionally NOT filled here.
Imputation belongs inside the Part B scikit-learn pipeline after train/validation/test
splitting so that no validation or test row can influence training statistics.
"""
import os
import shutil
import pandas as pd


CITY_MAPPING = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "chennai": "Chennai",
    "madras": "Chennai",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
}

AUTO_RENEW_MAPPING = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No",
}


def clean_subscribers(subs_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean raw subscribers without filling missing values."""
    df = subs_raw.copy()
    rules_log = {}

    # 1. Remove exact duplicate rows
    before_dups = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    rules_log["exact_duplicates_removed"] = int(before_dups - len(df))

    # 2. Standardise city names (trim spaces, case-insensitive, map aliases)
    raw_city = df["city"].astype(str)
    cleaned_city = raw_city.str.strip().str.lower().map(CITY_MAPPING)
    if cleaned_city.isna().any():
        unknown = df.loc[cleaned_city.isna(), "city"].unique().tolist()
        raise ValueError(f"Unmapped city values found: {unknown}")
    rules_log["city_values_standardized"] = int((raw_city != cleaned_city).sum())
    df["city"] = cleaned_city

    # 3. Map auto_renew to Yes / No
    raw_auto = df["auto_renew"].astype(str)
    cleaned_auto = raw_auto.str.strip().str.lower().map(AUTO_RENEW_MAPPING)
    if cleaned_auto.isna().any():
        unknown = df.loc[cleaned_auto.isna(), "auto_renew"].unique().tolist()
        raise ValueError(f"Unmapped auto_renew values found: {unknown}")
    rules_log["auto_renew_values_standardized"] = int((raw_auto != cleaned_auto).sum())
    df["auto_renew"] = cleaned_auto

    # 4. Turn impossible ages outside [10, 100] into missing values (NaN)
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    invalid_age_mask = df["age"].notna() & ((df["age"] < 10) | (df["age"] > 100))
    rules_log["ages_outside_10_100_set_to_nan"] = int(invalid_age_mask.sum())
    df.loc[invalid_age_mask, "age"] = float("nan")

    # Ensure numeric types remain clean without imputing missing values
    df["next_cycle_recharge_inr"] = pd.to_numeric(df["next_cycle_recharge_inr"], errors="coerce")

    return df, rules_log


def clean_recharges(rech_raw: pd.DataFrame, subs_clean: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean raw recharges using cleaned subscribers for orphan removal and amount rebuilding."""
    df = rech_raw.copy()
    rules_log = {}

    # 1. Remove exact duplicate rows
    before_dups = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    rules_log["exact_duplicates_removed"] = int(before_dups - len(df))

    # 2. Remove rows whose subscriber_id does not exist in subscribers
    valid_subs = set(subs_clean["subscriber_id"])
    orphan_mask = ~df["subscriber_id"].isin(valid_subs)
    rules_log["orphan_rows_removed"] = int(orphan_mask.sum())
    df = df.loc[~orphan_mask].reset_index(drop=True)

    # 3. Lower-case status
    raw_status = df["status"].astype(str)
    clean_status = raw_status.str.strip().str.lower()
    rules_log["status_values_lowercased"] = int((raw_status != clean_status).sum())
    df["status"] = clean_status

    # 4. Convert amount_inr to numbers; rebuild unparseable values from monthly_recharge_inr
    numeric_amount = pd.to_numeric(df["amount_inr"], errors="coerce")
    unparseable_mask = numeric_amount.isna()
    rules_log["amounts_rebuilt_from_monthly_recharge"] = int(unparseable_mask.sum())

    monthly_lookup = subs_clean.set_index("subscriber_id")["monthly_recharge_inr"]
    rebuilt_values = df.loc[unparseable_mask, "subscriber_id"].map(monthly_lookup)
    numeric_amount.loc[unparseable_mask] = rebuilt_values
    df["amount_inr"] = numeric_amount.astype(int)

    # 5. Parse recharge_date as date and store ISO YYYY-MM-DD strings
    parsed_dates = pd.to_datetime(df["recharge_date"], format="%Y-%m-%d", errors="raise")
    rules_log["dates_parsed"] = int(len(parsed_dates))
    df["recharge_date"] = parsed_dates.dt.strftime("%Y-%m-%d")

    return df, rules_log


def run_cleaning(raw_dir: str = "data/raw", clean_dir: str = "data/clean") -> dict:
    """Load raw files, clean them, save to data/clean/, and return cleaning summary."""
    os.makedirs(clean_dir, exist_ok=True)

    subs_raw = pd.read_csv(f"{raw_dir}/subscribers.csv")
    rech_raw = pd.read_csv(f"{raw_dir}/recharges.csv")

    subs_clean, subs_log = clean_subscribers(subs_raw)
    rech_clean, rech_log = clean_recharges(rech_raw, subs_clean)

    subs_clean.to_csv(f"{clean_dir}/subscribers.csv", index=False)
    rech_clean.to_csv(f"{clean_dir}/recharges.csv", index=False)
    shutil.copyfile(f"{raw_dir}/plans.csv", f"{clean_dir}/plans.csv")

    return {
        "subscribers_rules": subs_log,
        "recharges_rules": rech_log,
        "clean_subscribers_rows": int(len(subs_clean)),
        "clean_recharges_rows": int(len(rech_clean)),
        "city_counts": subs_clean["city"].value_counts().to_dict(),
        "auto_renew_counts": subs_clean["auto_renew"].value_counts().to_dict(),
        "missing_age_after_clean": int(subs_clean["age"].isna().sum()),
        "missing_payment_mode_after_clean": int(subs_clean["payment_mode"].isna().sum()),
        "churned_count": int(subs_clean["churned"].sum()),
        "churn_rate_pct": round(float(subs_clean["churned"].mean() * 100.0), 2),
        "status_counts": rech_clean["status"].value_counts().to_dict(),
        "total_successful_amount_inr": int(
            rech_clean.loc[rech_clean["status"] == "success", "amount_inr"].sum()
        ),
    }
