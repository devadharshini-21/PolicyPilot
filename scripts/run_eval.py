"""CLI entrypoint to run PolicyPilot evaluations and save results."""

import argparse

from policypilot.eval_runner import PIPELINES, print_report, run_evaluation


def main() -> None:
    """Parse CLI args, run evaluation, print table, and show saved output path."""
    parser = argparse.ArgumentParser(description="Run PolicyPilot evaluation harness")
    parser.add_argument(
        "--mode",
        choices=sorted(PIPELINES),
        default="naive",
        help="Pipeline mode to evaluate",
    )
    parser.add_argument("--top-k", type=int, default=None, help="Top-k sections to retrieve")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional question limit for quick smoke runs",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an interrupted partial checkpoint if present",
    )
    args = parser.parse_args()

    payload = run_evaluation(
        mode=args.mode,
        top_k=args.top_k,
        limit=args.limit,
        resume=args.resume,
    )
    print_report(payload)
    print(f"\nSaved full results to eval/results/{args.mode}.json and eval/results/summary.csv")


if __name__ == "__main__":
    main()
