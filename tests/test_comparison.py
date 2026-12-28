"""Tests for Phase B honest retrieval comparison and rank-shift tracking."""

import pytest

import policypilot.api as api_module
from policypilot.comparison import (
    SCORE_EXPLANATIONS,
    compute_dataset_comparison,
    explain_rerank_shifts,
)
from policypilot.config import settings


def test_shared_compare_retrieval_uses_same_inputs_and_tracks_ranks(monkeypatch) -> None:
    dense_calls: list[tuple[str, int]] = []
    bm25_calls: list[tuple[str, int]] = []

    monkeypatch.setattr(api_module, "embed_query", lambda q: ([0.1] * 384, 5))

    def fake_dense(query: str, top_k: int | None = None, query_vector=None):
        dense_calls.append((query, top_k or 5))
        return (
            [
                {
                    "doc_id": "NS-POL-009",
                    "section_id": "NS-POL-009.1",
                    "title": "Return Shipping",
                    "category": "refunds",
                    "section_title": "Who pays",
                    "text": "Free for DOA.",
                    "score": 0.72,
                    "score_type": "cosine_similarity",
                    "dense_rank": 1,
                },
                {
                    "doc_id": "NS-POL-003",
                    "section_id": "NS-POL-003.2",
                    "title": "Damaged on Arrival",
                    "category": "returns",
                    "section_title": "Reporting deadline",
                    "text": "Report within 48 hours.",
                    "score": 0.68,
                    "score_type": "cosine_similarity",
                    "dense_rank": 2,
                },
            ],
            {"embed_ms": 0, "qdrant_ms": 9},
        )

    def fake_bm25(query: str, top_k: int = 20):
        bm25_calls.append((query, top_k))
        return (
            [
                {
                    "doc_id": "NS-POL-003",
                    "section_id": "NS-POL-003.2",
                    "title": "Damaged on Arrival",
                    "category": "returns",
                    "section_title": "Reporting deadline",
                    "text": "Report within 48 hours.",
                    "score": 4.5,
                    "score_type": "bm25",
                    "bm25_rank": 1,
                },
                {
                    "doc_id": "NS-POL-009",
                    "section_id": "NS-POL-009.1",
                    "title": "Return Shipping",
                    "category": "refunds",
                    "section_title": "Who pays",
                    "text": "Free for DOA.",
                    "score": 3.1,
                    "score_type": "bm25",
                    "bm25_rank": 2,
                },
            ],
            2,
        )

    monkeypatch.setattr(api_module, "search_chunks_timed", fake_dense)
    monkeypatch.setattr(api_module, "search_bm25_timed", fake_bm25)

    class _FakeCrossEncoder:
        def predict(self, pairs):
            # Flip order: promote 009.1? No, score 003.2 higher!
            return [3.2 if "48 hours" in doc else 1.1 for _, doc in pairs]

    monkeypatch.setattr("policypilot.reranker.get_reranker", lambda: _FakeCrossEncoder())

    out = api_module._shared_compare_retrieval("cracked screen", k=2)
    assert len(dense_calls) == 1
    assert len(bm25_calls) == 1
    assert dense_calls[0][1] == settings.rerank_candidates

    naive_sources, naive_timings = out["naive"]
    hybrid_sources, hybrid_timings = out["hybrid"]
    rerank_sources, rerank_timings = out["hybrid_rerank"]

    assert len(naive_sources) == 2
    assert len(hybrid_sources) == 2
    assert len(rerank_sources) == 2
    assert naive_sources[0]["score_type"] == "cosine_similarity"
    assert hybrid_sources[0]["score_type"] == "rrf_rank_fusion"
    assert rerank_sources[0]["score_type"] == "cross_encoder_logit"
    assert rerank_sources[0]["section_id"] == "NS-POL-003.2"
    assert rerank_sources[0]["rank_delta"] == rerank_sources[0]["rrf_rank"] - 1
    assert naive_timings["embed_ms"] == 5
    assert hybrid_timings["bm25_ms"] == 2
    assert "rerank_ms" in rerank_timings


def test_explain_rerank_shifts_and_score_scales() -> None:
    notes = explain_rerank_shifts(
        [
            {
                "section_id": "NS-POL-003.2",
                "section_title": "Reporting deadline",
                "rrf_rank": 4,
                "rerank_rank": 1,
                "rank_delta": 3,
                "rerank_score": 2.45,
            },
            {
                "section_id": "NS-POL-009.1",
                "section_title": "Who pays",
                "rrf_rank": 1,
                "rerank_rank": 2,
                "rank_delta": -1,
                "rerank_score": 1.10,
            },
        ]
    )
    assert "Promoted NS-POL-003.2" in notes[0]
    assert "(+3)" in notes[0]
    assert "Demoted NS-POL-009.1" in notes[1]
    assert set(SCORE_EXPLANATIONS.keys()) == {
        "cosine_similarity",
        "rrf_rank_fusion",
        "cross_encoder_logit",
    }


def test_dataset_comparison_reads_real_results_honestly() -> None:
    comp = compute_dataset_comparison()
    if len(comp["available_modes"]) < 3:
        pytest.skip("Not all 3 eval result files present yet")

    pw = comp["pairwise"]
    assert pw["total_in_scope"] == 58
    assert pw["improved_count"] + pw["regressed_count"] + pw["tied_count"] == 58
    # Verify real regressions like Q001 are shown honestly rather than hidden.
    reg_ids = {r["id"] for r in pw["regressions"]}
    assert "Q001" in reg_ids
    assert comp["aggregates"]["hybrid_rerank"]["gold_hit_rate"] > 0.8
