"""Unit tests for Phase 5 cross-encoder reranking logic."""

from policypilot.reranker import rerank_chunks


def test_rerank_chunks_orders_by_score_and_preserves_metadata() -> None:
    candidates = [
        {"section_id": "NS-POL-001.1", "title": "Overview", "text": "A", "score": 0.03},
        {"section_id": "NS-POL-003.4", "title": "DOA", "text": "B", "score": 0.02},
        {"section_id": "NS-POL-002.1", "title": "Standard", "text": "C", "score": 0.01},
    ]

    def fake_scorer(pairs: list[tuple[str, str]]) -> list[float]:
        assert len(pairs) == 3
        return [0.1, 2.5, -0.4]

    reranked = rerank_chunks("cracked phone remedy", candidates, top_k=2, scorer=fake_scorer)

    assert [c["section_id"] for c in reranked] == ["NS-POL-003.4", "NS-POL-001.1"]
    assert reranked[0]["rerank_score"] == 2.5
    assert reranked[0]["rrf_score"] == 0.02


def test_rerank_chunks_handles_empty_and_zero_top_k() -> None:
    assert rerank_chunks("q", [], top_k=5, scorer=lambda _: []) == []
    assert (
        rerank_chunks(
            "q",
            [{"section_id": "X", "title": "T", "text": "txt"}],
            top_k=0,
            scorer=lambda _: [1.0],
        )
        == []
    )
