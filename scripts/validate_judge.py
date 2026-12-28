"""CLI to export a blind 20-answer labeling sheet and score judge agreement."""

import argparse

from policypilot.judge_validation import export_labeling_sheet, score_labeling_sheet


def main() -> None:
    """Export blind labeling CSV or score completed human labels vs LLM judge."""
    parser = argparse.ArgumentParser(description="Validate PolicyPilot LLM judge")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--export",
        action="store_true",
        help="Export 20 blind answers to eval/results/judge_labeling_sheet.csv",
    )
    group.add_argument(
        "--score",
        action="store_true",
        help="Compare completed human labels against LLM judge verdicts",
    )
    args = parser.parse_args()

    if args.export:
        out = export_labeling_sheet()
        print(f"Exported 20 blind answers to {out}")
        print("Fill 'human_faithful' and 'human_correct' with true/false, then run:")
        print("  python scripts/validate_judge.py --score")
        return

    report = score_labeling_sheet()
    print(f"Validated {report['sample_size']} answers against {report['results_source']}:")
    print(
        f" - Faithfulness: agreement={report['faithfulness_agreement']:.2%}, "
        f"kappa={report['faithfulness_kappa']:.4f}"
    )
    print(
        f" - Correctness:  agreement={report['correctness_agreement']:.2%}, "
        f"kappa={report['correctness_kappa']:.4f}"
    )
    print(f" - Disagreements: {report['disagreement_count']}")
    print("Saved report to eval/results/judge_validation.json")


if __name__ == "__main__":
    main()
