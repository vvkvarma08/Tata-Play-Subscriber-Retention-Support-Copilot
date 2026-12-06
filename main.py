"""Master entry point running Parts A, B, C, and D sequentially."""
import part_a_data
import part_b_churn
import part_c_segments_spend
import part_d_copilot


def main() -> None:
    """Execute the full Tata Play Retention & Support Copilot pipeline."""
    part_a_data.main()
    part_b_churn.main()
    part_c_segments_spend.main()
    part_d_copilot.main()


if __name__ == "__main__":
    main()
