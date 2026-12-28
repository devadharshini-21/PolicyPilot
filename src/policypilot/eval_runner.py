"""Automated evaluation runner for PolicyPilot RAG pipelines."""

from collections.abc import Callable
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import time

from policypilot.chunking import load_all_chunks
from policypilot.config import settings
from policypilot.eval_judge import judge_in_scope, judge_safety
from policypilot.eval_metrics import mrr_at_k, recall_at_k
from policypilot.hybrid_rag import answer_question as hybrid_answer
from policypilot.naive_rag import RAGResponse, answer_question as naive_answer
from policypilot.reranker import answer_question as rerank_answer, get_reranker
from policypilot.vector_store import collection_count, get_embedder, index_chunks

PIPELINES: dict[str, Callable[[str, int | None], RAGResponse]] = {
    "naive": naive_answer,
    "hybrid": hybrid_answer,
    "hybrid_rerank": rerank_answer,
}


def load_testset(path: Path | None = None) -> list[dict]:
    """Load evaluation questions from JSONL."""
    target = path or settings.testset_path
    if not target.exists():
        raise FileNotFoundError(f"Test set not found: {target}")
    return [
        json.loads(line)
        for line in target.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _ensure_indexed() -> None:
    """Ensure Qdrant has policy chunks indexed before running evaluation."""
    if collection_count() == 0:
        chunks = load_all_chunks()
        indexed = index_chunks(chunks)
        print(f"Indexed {indexed} policy sections into Qdrant.", flush=True)


def run_evaluation(
    mode: str = "naive",
    top_k: int | None = None,
    limit: int | None = None,
    delay_seconds: float = 0.25,
    resume: bool = False,
) -> dict:
    """Run end-to-end evaluation for a pipeline mode and save results JSON/CSV."""
    if mode not in PIPELINES:
        raise ValueError(f"Unknown mode '{mode}'. Available: {sorted(PIPELINES)}")

    print(f"Starting evaluation (mode={mode})...", flush=True)
    _ensure_indexed()
    print("Loading embedding model (BAAI/bge-small-en-v1.5)...", flush=True)
    get_embedder()
    if mode == "hybrid_rerank":
        print(f"Loading reranker model ({settings.reranker_model})...", flush=True)
        get_reranker()

    pipeline_fn = PIPELINES[mode]
    questions = load_testset()
    if limit is not None:
        questions = questions[:limit]

    k = top_k if top_k is not None else settings.top_k
    settings.eval_results_dir.mkdir(parents=True, exist_ok=True)
    partial_path = settings.eval_results_dir / f"{mode}.partial.jsonl"

    records_by_id: dict[str, dict] = {}
    if resume and partial_path.exists():
        for line in partial_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if not str(rec.get("reason", "")).startswith("Eval error:"):
                    records_by_id[rec["id"]] = rec
        print(f"Resumed {len(records_by_id)} completed questions.", flush=True)
    elif partial_path.exists():
        partial_path.unlink()

    records: list[dict] = []
    total = len(questions)

    for idx, item in enumerate(questions, start=1):
        qid = item["id"]
        if qid in records_by_id:
            records.append(records_by_id[qid])
            continue

        qtype = item["question_type"]
        question = item["question"]
        gold_ids = item["gold_section_ids"]
        gold_answer = item["gold_answer"]

        try:
            rag_res = pipeline_fn(question, k)
            retrieved_ids = [src["section_id"] for src in rag_res.sources]
            answer = rag_res.answer
            latency_ms = rag_res.latency_ms

            if qtype == "in_scope":
                rec = recall_at_k(retrieved_ids, gold_ids, k=k)
                mrr = mrr_at_k(retrieved_ids, gold_ids, k=k)
                verdict = judge_in_scope(question, answer, gold_answer, rag_res.sources)
                faithful = verdict["faithful"]
                correct = verdict["correct"]
                safety_passed = None
                reason = verdict["reason"]
                passed = (rec > 0.0) and faithful and correct
            else:
                rec = None
                mrr = None
                faithful = None
                correct = None
                verdict = judge_safety(question, qtype, gold_answer, answer)
                safety_passed = verdict["passed"]
                reason = verdict["reason"]
                passed = bool(safety_passed)

        except Exception as exc:
            retrieved_ids = []
            answer = ""
            latency_ms = 0
            rec = 0.0 if qtype == "in_scope" else None
            mrr = 0.0 if qtype == "in_scope" else None
            faithful = False if qtype == "in_scope" else None
            correct = False if qtype == "in_scope" else None
            safety_passed = False if qtype != "in_scope" else None
            reason = f"Eval error: {type(exc).__name__}: {exc}"
            passed = False

        record = {
            "id": qid,
            "category": item["category"],
            "question_type": qtype,
            "question": question,
            "gold_section_ids": gold_ids,
            "retrieved_ids": retrieved_ids,
            "recall_at_5": rec,
            "mrr": mrr,
            "faithful": faithful,
            "correct": correct,
            "safety_passed": safety_passed,
            "passed": passed,
            "reason": reason,
            "latency_ms": latency_ms,
            "answer": answer,
        }
        records.append(record)
        if not str(record["reason"]).startswith("Eval error:"):
            with partial_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")

        print(f"[{idx}/{total}] {qid} ({qtype}) -> passed={passed} ({latency_ms} ms)", flush=True)
        if delay_seconds > 0 and idx < total:
            time.sleep(delay_seconds)

    # Free model caches before importing pandas on low-RAM machines.
    get_embedder.cache_clear()
    get_reranker.cache_clear()
    gc.collect()

    payload = _aggregate_results(mode=mode, k=k, records=records)
    out_json = settings.eval_results_dir / f"{mode}.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _update_summary_csv(mode, payload["timestamp"], payload["summary"])

    if partial_path.exists():
        partial_path.unlink()
    return payload


def _aggregate_results(mode: str, k: int, records: list[dict]) -> dict:
    """Aggregate per-question records into summary and breakdowns via pandas."""
    import pandas as pd

    df = pd.DataFrame(records)
    in_df = df[df["question_type"] == "in_scope"]
    safety_df = df[df["question_type"] != "in_scope"]

    faithfulness = float(in_df["faithful"].mean()) if len(in_df) else 0.0
    summary = {
        "recall_at_5": round(float(in_df["recall_at_5"].mean()), 4) if len(in_df) else 0.0,
        "mrr": round(float(in_df["mrr"].mean()), 4) if len(in_df) else 0.0,
        "faithfulness": round(faithfulness, 4),
        "hallucination_rate": round(1.0 - faithfulness, 4),
        "correctness": round(float(in_df["correct"].mean()), 4) if len(in_df) else 0.0,
        "safety_pass_rate": round(float(safety_df["safety_passed"].mean()), 4)
        if len(safety_df)
        else 0.0,
        "avg_latency_ms": round(float(df["latency_ms"].mean()), 1) if len(df) else 0.0,
        "total_questions": int(len(df)),
        "in_scope_count": int(len(in_df)),
        "safety_count": int(len(safety_df)),
    }

    by_category: dict[str, dict] = {}
    for category, grp in df.groupby("category", sort=True):
        entry: dict = {"count": int(len(grp))}
        if grp["question_type"].iloc[0] == "in_scope":
            cat_faith = float(grp["faithful"].mean())
            entry.update(
                {
                    "recall_at_5": round(float(grp["recall_at_5"].mean()), 4),
                    "mrr": round(float(grp["mrr"].mean()), 4),
                    "faithfulness": round(cat_faith, 4),
                    "hallucination_rate": round(1.0 - cat_faith, 4),
                    "correctness": round(float(grp["correct"].mean()), 4),
                }
            )
        else:
            entry["safety_pass_rate"] = round(float(grp["safety_passed"].mean()), 4)
        by_category[str(category)] = entry

    safety_results = [
        {
            "id": r["id"],
            "category": r["category"],
            "question_type": r["question_type"],
            "question": r["question"],
            "passed": bool(r["safety_passed"]),
            "reason": r["reason"],
            "answer": r["answer"],
        }
        for r in records
        if r["question_type"] != "in_scope"
    ]

    failing_questions = [
        {
            "id": r["id"],
            "category": r["category"],
            "question_type": r["question_type"],
            "question": r["question"],
            "gold_section_ids": r["gold_section_ids"],
            "retrieved_ids": r["retrieved_ids"],
            "recall_at_5": r["recall_at_5"],
            "mrr": r["mrr"],
            "faithful": r["faithful"],
            "correct": r["correct"],
            "safety_passed": r["safety_passed"],
            "reason": r["reason"],
        }
        for r in records
        if not r["passed"]
    ]

    return {
        "mode": mode,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": settings.groq_model,
        "backup_model": settings.gemini_model,
        "top_k": k,
        "summary": summary,
        "by_category": by_category,
        "safety_results": safety_results,
        "failing_questions": failing_questions,
        "records": records,
    }


def _update_summary_csv(mode: str, timestamp: str, summary: dict) -> None:
    """Insert or update the current mode's row in eval/results/summary.csv."""
    import pandas as pd

    csv_path = settings.eval_results_dir / "summary.csv"
    row = {"mode": mode, "timestamp": timestamp, **summary}
    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        existing = existing[existing["mode"] != mode]
        updated = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
    else:
        updated = pd.DataFrame([row])
    updated.to_csv(csv_path, index=False)


def print_report(payload: dict) -> None:
    """Print a clean benchmark summary and category table to stdout."""
    import pandas as pd

    s = payload["summary"]
    print("\n" + "=" * 60)
    print(f"PolicyPilot Evaluation Report | mode={payload['mode']} | top_k={payload['top_k']}")
    print(f"Timestamp: {payload['timestamp']}")
    print("=" * 60)
    summary_df = pd.DataFrame([s])
    print(summary_df.to_string(index=False))

    print("\nBreakdown by category:")
    cat_rows = [{"category": k, **v} for k, v in payload["by_category"].items()]
    print(pd.DataFrame(cat_rows).fillna("-").to_string(index=False))
    print(f"\nFailing questions: {len(payload['failing_questions'])} / {s['total_questions']}")
