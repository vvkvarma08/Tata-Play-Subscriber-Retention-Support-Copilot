"""Part A runner: Audit raw data, clean tables, store in SQLite, and run SQL queries."""
import json
from src.data.audit import audit_raw_data
from src.data.cleaning import run_cleaning
from src.data.database import build_sqlite_database, run_sql_queries


def main() -> None:
    """Execute all Part A steps and print verification summaries."""
    print("=== PART A: RAW DATA AUDIT ===")
    audit = audit_raw_data("data/raw")
    for key in ("subscribers_summary", "recharges_summary"):
        summary = audit[key]
        print(f"\nTable: {summary['table_name']} | Shape: {summary['shape']}")
        for col in summary["columns"]:
            print(
                f"  {col['column']:25s} dtype={col['dtype']:10s} "
                f"missing={col['missing_count']:4d} ({col['missing_pct']:5.2f}%)"
            )
    print("\nSubscribers Audit:", json.dumps(audit["subscribers_audit"], indent=2))
    print("Recharges Audit:", json.dumps(audit["recharges_audit"], indent=2))

    print("\n=== PART A: CLEANING ===")
    clean_summary = run_cleaning("data/raw", "data/clean")
    print(json.dumps(clean_summary, indent=2))

    print("\n=== PART A: SQLITE & SQL QUERIES ===")
    build_sqlite_database("data/clean", "data/tataplay.db")
    sql_out = run_sql_queries("data/tataplay.db", "sql/queries.sql", "data/clean")

    q1 = sql_out["sql_results"]["Q1"]
    print("\nQ1 - Revenue by plan (SQL):")
    print(q1.to_string(index=False))
    print("\nQ1 - Pandas groupby check:")
    print(sql_out["pandas_q1_check"].to_string(index=False))

    q2 = sql_out["sql_results"]["Q2"]
    print(f"\nQ2 - Subscribers with 0 successful recharges: {len(q2)} "
          f"(tenure_months=0: {int((q2['tenure_months'] == 0).sum())})")

    q3 = sql_out["sql_results"]["Q3"]
    rank1_counts = q3[q3["rank_val"] == 1].groupby("city")["subscriber_id"].count().to_dict()
    row1_counts = q3[q3["row_num_val"] == 1].groupby("city")["subscriber_id"].count().to_dict()
    print("\nQ3 - RANK()=1 counts per city:", rank1_counts)
    print("Q3 - ROW_NUMBER()=1 counts per city:", row1_counts)
    print("Q3 - Kolkata first 4 rows:")
    print(q3[q3["city"] == "Kolkata"].head(4).to_string(index=False))

    q4 = sql_out["sql_results"]["Q4"]
    print(f"\nQ4 - Running total for TP00010 ({len(q4)} rows):")
    print(q4.to_string(index=False))


if __name__ == "__main__":
    main()
