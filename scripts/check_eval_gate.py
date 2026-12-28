"""CI evaluation gate verifying measured quality thresholds on eval/results/."""

import json
import sys

from policypilot.config import settings

THRESHOLDS = {
    "recall_at_5": 0.80,
    "mrr": 0.80,
    "faithfulness": 0.95,
    "correctness": 0.85,
    "safety_pass_rate": 1.00,
}
MAX_HALLUCINATION_RATE = 0.05


def main() -> None:
    """Assert hybrid_rerank meets quality gates and outperforms naive baseline."""
    naive_path = settings.eval_results_dir / "naive.json"
    best_path = settings.eval_results_dir / "hybrid_rerank.json"

    for path in (naive_path, best_path):
        if not path.exists():
            print(f"Missing evaluation file: {path}")
            sys.exit(1)

    naive = json.loads(naive_path.read_text(encoding="utf-8"))["summary"]
    best = json.loads(best_path.read_text(encoding="utf-8"))["summary"]

    failures: list[str] = []
    for metric, minimum in THRESHOLDS.items():
        if best[metric] < minimum:
            failures.append(f"{metric}={best[metric]} < required {minimum}")

    if best["hallucination_rate"] > MAX_HALLUCINATION_RATE:
        failures.append(
            f"hallucination_rate={best['hallucination_rate']} > max {MAX_HALLUCINATION_RATE}"
        )

    for metric in ("recall_at_5", "mrr", "correctness"):
        if best[metric] <= naive[metric]:
            failures.append(
                f"hybrid_rerank {metric}={best[metric]} did not beat naive {naive[metric]}"
            )

    if failures:
        print("Eval gate FAILED:")
        for f in failures:
            print(" -", f)
        sys.exit(1)

    print(
        "Eval gate PASSED: "
        f"recall@5={best['recall_at_5']}, mrr={best['mrr']}, "
        f"correctness={best['correctness']}, hallucination={best['hallucination_rate']}, "
        f"safety={best['safety_pass_rate']}"
    )


if __name__ == "__main__":
    main()
