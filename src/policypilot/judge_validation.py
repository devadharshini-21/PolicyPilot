"""Human-vs-LLM judge validation utilities (blind export, agreement, Cohen's kappa)."""

from collections.abc import Sequence
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

from policypilot.config import settings

DEFAULT_RESULTS_PATH = settings.eval_results_dir / "hybrid_rerank.json"
DEFAULT_SHEET_PATH = settings.eval_results_dir / "judge_labeling_sheet.csv"
DEFAULT_VALIDATION_PATH = settings.eval_results_dir / "judge_validation.json"


def parse_bool_cell(value: str) -> bool:
    """Parse a CSV boolean cell ('true'/'false', 'yes'/'no', '1'/'0', 'pass'/'fail')."""
    norm = value.strip().lower()
    if norm in {"true", "t", "yes", "y", "1", "pass"}:
        return True
    if norm in {"false", "f", "no", "n", "0", "fail"}:
        return False
    raise ValueError(f"Invalid or blank boolean value: '{value}'")


def cohens_kappa(y_true: Sequence[bool], y_pred: Sequence[bool]) -> float:
    """Compute Cohen's kappa for two binary label sequences."""
    if len(y_true) != len(y_pred):
        raise ValueError("Label sequences must have the same length.")
    n = len(y_true)
    if n == 0:
        return 0.0

    matches = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    p_o = matches / n

    true_pos = sum(1 for a in y_true if a)
    pred_pos = sum(1 for b in y_pred if b)
    true_neg = n - true_pos
    pred_neg = n - pred_pos

    p_e = ((true_pos * pred_pos) + (true_neg * pred_neg)) / (n * n)
    if p_e == 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def export_labeling_sheet(
    results_path: Path = DEFAULT_RESULTS_PATH,
    testset_path: Path = settings.testset_path,
    out_csv: Path = DEFAULT_SHEET_PATH,
    sample_size: int = 20,
) -> Path:
    """Export a blind 20-answer sample from evaluation results for human labeling."""
    if not results_path.exists():
        raise FileNotFoundError(f"Evaluation results not found: {results_path}")

    results = json.loads(results_path.read_text(encoding="utf-8"))
    gold_by_id = {
        row["id"]: row["gold_answer"]
        for row in (
            json.loads(line)
            for line in testset_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }

    in_scope = [r for r in results["records"] if r["question_type"] == "in_scope"]
    failing = [r for r in in_scope if not r["passed"]]
    passing = [r for r in in_scope if r["passed"]]

    # Include all failing in-scope answers plus evenly spaced passing items up to sample_size.
    selected = list(failing[:sample_size])
    remaining = sample_size - len(selected)
    if remaining > 0 and passing:
        step = max(1, len(passing) // remaining)
        for item in passing[::step]:
            if len(selected) >= sample_size:
                break
            selected.append(item)
    if len(selected) < sample_size:
        seen = {r["id"] for r in selected}
        for item in passing:
            if item["id"] not in seen:
                selected.append(item)
                if len(selected) >= sample_size:
                    break

    selected.sort(key=lambda r: r["id"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "id",
                "category",
                "question",
                "gold_answer",
                "retrieved_ids",
                "model_answer",
                "human_faithful",
                "human_correct",
                "human_notes",
            ],
        )
        writer.writeheader()
        for r in selected:
            writer.writerow(
                {
                    "id": r["id"],
                    "category": r["category"],
                    "question": r["question"],
                    "gold_answer": gold_by_id.get(r["id"], ""),
                    "retrieved_ids": ", ".join(r["retrieved_ids"]),
                    "model_answer": r["answer"],
                    "human_faithful": "",
                    "human_correct": "",
                    "human_notes": "",
                }
            )
    return out_csv


def score_labeling_sheet(
    sheet_csv: Path = DEFAULT_SHEET_PATH,
    results_path: Path = DEFAULT_RESULTS_PATH,
    out_json: Path = DEFAULT_VALIDATION_PATH,
) -> dict:
    """Compare human labels in CSV against LLM judge verdicts and save report."""
    if not sheet_csv.exists():
        raise FileNotFoundError(f"Labeling sheet not found: {sheet_csv}")
    if not results_path.exists():
        raise FileNotFoundError(f"Evaluation results not found: {results_path}")

    results = json.loads(results_path.read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in results["records"]}

    with sheet_csv.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError("Labeling sheet is empty.")

    human_faithful: list[bool] = []
    judge_faithful: list[bool] = []
    human_correct: list[bool] = []
    judge_correct: list[bool] = []
    disagreements: list[dict] = []

    for row in rows:
        qid = row["id"]
        if qid not in by_id:
            raise KeyError(f"Question ID '{qid}' not found in {results_path}")
        rec = by_id[qid]

        try:
            hf = parse_bool_cell(row["human_faithful"])
            hc = parse_bool_cell(row["human_correct"])
        except ValueError as exc:
            raise ValueError(
                f"Row {qid} is incomplete or invalid ({exc}). "
                "Fill 'human_faithful' and 'human_correct' with true/false for all rows."
            ) from exc

        jf = bool(rec["faithful"])
        jc = bool(rec["correct"])

        human_faithful.append(hf)
        judge_faithful.append(jf)
        human_correct.append(hc)
        judge_correct.append(jc)

        if hf != jf or hc != jc:
            disagreements.append(
                {
                    "id": qid,
                    "question": rec["question"],
                    "human_faithful": hf,
                    "judge_faithful": jf,
                    "human_correct": hc,
                    "judge_correct": jc,
                    "judge_reason": rec["reason"],
                    "human_notes": row.get("human_notes", "").strip(),
                }
            )

    n = len(rows)
    faith_agree = sum(a == b for a, b in zip(human_faithful, judge_faithful)) / n
    corr_agree = sum(a == b for a, b in zip(human_correct, judge_correct)) / n

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "results_source": results_path.name,
        "sample_size": n,
        "faithfulness_agreement": round(faith_agree, 4),
        "faithfulness_kappa": cohens_kappa(human_faithful, judge_faithful),
        "correctness_agreement": round(corr_agree, 4),
        "correctness_kappa": cohens_kappa(human_correct, judge_correct),
        "disagreement_count": len(disagreements),
        "disagreements": disagreements,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
