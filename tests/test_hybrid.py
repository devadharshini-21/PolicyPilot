"""Unit tests for Phase 4 BM25 retrieval and Reciprocal Rank Fusion."""

from policypilot.bm25_retriever import search_bm25, tokenize
from policypilot.hybrid_rag import reciprocal_rank_fusion


def test_tokenize_normalizes_numbers_and_case() -> None:
    tokens = tokenize("Items above INR 30,000 require an unboxing video [NS-POL-003.3].")
    assert "30000" in tokens
    assert "unboxing" in tokens
    assert "ns" in tokens


def test_bm25_retrieves_exact_keyword_sections() -> None:
    hits = search_bm25("unboxing video INR 30,000 damaged laptop", top_k=5)
    hit_ids = [h["section_id"] for h in hits]
    assert "NS-POL-003.3" in hit_ids


def test_reciprocal_rank_fusion_combines_and_deduplicates() -> None:
    dense = [
        {"section_id": "A", "text": "a"},
        {"section_id": "B", "text": "b"},
        {"section_id": "A", "text": "duplicate-should-be-ignored"},
    ]
    bm25 = [
        {"section_id": "B", "text": "b"},
        {"section_id": "C", "text": "c"},
    ]
    fused = reciprocal_rank_fusion([dense, bm25], k=60, top_n=3)

    assert [item["section_id"] for item in fused] == ["B", "A", "C"]
    # B appears at rank 2 in dense and rank 1 in bm25: 1/62 + 1/61
    assert abs(fused[0]["score"] - (1 / 62 + 1 / 61)) < 1e-5
