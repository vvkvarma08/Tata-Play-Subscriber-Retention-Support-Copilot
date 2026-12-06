"""Part C runner: K-means segmentation, spend regression (Ridge/Lasso), and revenue at risk."""
import json
from src.models.segmentation import run_segmentation
from src.models.revenue import run_revenue_and_risk


def main() -> None:
    """Execute all Part C tasks and print results."""
    print("=== PART C: SEGMENTATION ===")
    seg_res = run_segmentation("data/clean", "outputs", chosen_k=4)
    print(json.dumps(seg_res, indent=2))

    print("\n=== PART C: SPEND MODEL & REVENUE AT RISK ===")
    rev_res = run_revenue_and_risk("data/clean", "outputs")
    print(json.dumps(rev_res, indent=2))


if __name__ == "__main__":
    main()
