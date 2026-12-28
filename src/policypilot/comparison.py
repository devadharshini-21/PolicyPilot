"""Honest retrieval comparison, score-scale metadata, and rank-shift explanations."""

from collections.abc import Sequence
import json
from pathlib import Path

from policypilot.config import settings

SCORE_EXPLANATIONS: dict[str, dict[str, str]] = {
    "cosine_similarity": {
        "label": "Cosine Similarity",
        "range": "0.0 to 1.0",
        "meaning": (
            "Normalized dot product between query and section vectors from "
            "BAAI/bge-small-en-v1.5. Measures semantic closeness only."
        ),
    },
    "rrf_rank_fusion": {
        "label": "RRF Rank Score",
        "range": "~0.010 to 0.033 (k=60)",
        "meaning": (
            "Sum of 1/(60 + rank) across dense and BM25 rankings. Depends strictly "
            "on rank positions, not raw similarity magnitude."
        ),
    },
    "cross_encoder_logit": {
        "label": "Cross-Encoder Logit",
        "range": "Unbounded (typically -10 to +10)",
        "meaning": (
            "Joint query-passage relevance logit from ms-marco-MiniLM-L-6-v2. "
            "Higher means stronger token-level match; negative logits can still win top-k."
        ),
    },
}


def explain_rerank_shifts(rerank_sources: Sequence[dict]) -> list[str]:
    """Explain in plain English how the cross-encoder reordered RRF candidates."""
    notes: list[str] = []
    for item in rerank_sources:
        sec_id = item.get("section_id", "?")
        sec_title = item.get("section_title", "")
        rrf_rank = item.get("rrf_rank")
        new_rank = item.get("rerank_rank")
        delta = item.get("rank_delta")
        if rrf_rank is None or new_rank is None or delta is None:
            continue
        if delta > 0:
            notes.append(
                f"Promoted {sec_id} ({sec_title}) from RRF #{rrf_rank} to #{new_rank} "
                f"(+{delta}) due to stronger joint query-passage match (logit={item.get('rerank_score', 0.0):.2f})."
            )
        elif delta < 0:
            notes.append(
                f"Demoted {sec_id} ({sec_title}) from RRF #{rrf_rank} to #{new_rank} "
                f"({delta}) after cross-encoder inspection (logit={item.get('rerank_score', 0.0):.2f})."
            )
        else:
            notes.append(
                f"Kept {sec_id} ({sec_title}) at #{new_rank} "
                f"(logit={item.get('rerank_score', 0.0):.2f})."
            )
    return notes


def compute_dataset_comparison(eval_results_dir: Path | None = None) -> dict:
    """Compute aggregate metrics, gold-hit rates, and win/loss counts from eval/results/."""
    base = eval_results_dir or settings.eval_results_dir
    loaded: dict[str, dict] = {}
    for mode in ("naive", "hybrid", "hybrid_rerank"):
        path = base / f"{mode}.json"
        if path.exists():
            loaded[mode] = json.loads(path.read_text(encoding="utf-8"))

    if not loaded:
        return {"available_modes": [], "aggregates": {}, "pairwise": {}}

    aggregates: dict[str, dict] = {}
    records_by_mode: dict[str, dict[str, dict]] = {}

    for mode, data in loaded.items():
        in_scope = [r for r in data.get("records", []) if r.get("question_type") == "in_scope"]
        records_by_mode[mode] = {r["id"]: r for r in in_scope}
        hit_rate = (
            round(sum(1 for r in in_scope if (r.get("recall_at_5") or 0.0) > 0.0) / len(in_scope), 4)
            if in_scope
            else 0.0
        )
        summary = dict(data.get("summary", {}))
        summary["gold_hit_rate"] = hit_rate
        summary["model"] = data.get("model", "")
        summary["timestamp"] = data.get("timestamp", "")
        aggregates[mode] = summary

    pairwise: dict = {}
    if "naive" in records_by_mode and "hybrid_rerank" in records_by_mode:
        naive_map = records_by_mode["naive"]
        hybrid_map = records_by_mode.get("hybrid", {})
        rerank_map = records_by_mode["hybrid_rerank"]

        improved: list[dict] = []
        regressed: list[dict] = []
        tied_count = 0

        for qid, n_rec in sorted(naive_map.items()):
            hr_rec = rerank_map.get(qid)
            if not hr_rec:
                continue
            h_rec = hybrid_map.get(qid, {})
            n_r = float(n_rec.get("recall_at_5") or 0.0)
            hr_r = float(hr_rec.get("recall_at_5") or 0.0)
            entry = {
                "id": qid,
                "question": n_rec["question"],
                "gold_section_ids": n_rec["gold_section_ids"],
                "naive_recall": n_r,
                "hybrid_recall": float(h_rec.get("recall_at_5") or 0.0) if h_rec else None,
                "hybrid_rerank_recall": hr_r,
                "naive_mrr": float(n_rec.get("mrr") or 0.0),
                "hybrid_rerank_mrr": float(hr_rec.get("mrr") or 0.0),
                "naive_top5": n_rec.get("retrieved_ids", []),
                "hybrid_rerank_top5": hr_rec.get("retrieved_ids", []),
            }
            if hr_r > n_r + 1e-9:
                improved.append(entry)
            elif hr_r + 1e-9 < n_r:
                regressed.append(entry)
            else:
                tied_count += 1

        pairwise = {
            "total_in_scope": len(naive_map),
            "improved_count": len(improved),
            "regressed_count": len(regressed),
            "tied_count": tied_count,
            "improvements": improved,
            "regressions": regressed,
        }

    return {
        "available_modes": list(loaded.keys()),
        "aggregates": aggregates,
        "pairwise": pairwise,
        "score_explanations": SCORE_EXPLANATIONS,
    }
