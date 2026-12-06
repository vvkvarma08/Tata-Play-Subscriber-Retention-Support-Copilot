"""Part B runner: Train, tune, evaluate, explain, and persist the churn prediction model."""
import json
from src.models.churn import run_part_b


def main() -> None:
    """Execute Part B churn workflow and print checkpoints."""
    results = run_part_b("data/clean", "outputs")
    print("=== PART B: CHURN PREDICTION SUMMARY ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
