"""Phase 4 Hybrid RAG: dense Qdrant search + BM25 fused with plain-Python RRF."""

from collections.abc import Sequence
import time

from policypilot.bm25_retriever import search_bm25_timed
from policypilot.config import settings
from policypilot.llm import generate_answer_with_meta
from policypilot.naive_rag import RAGResponse
from policypilot.prompts import SYSTEM_PROMPT, build_user_prompt
from policypilot.vector_store import search_chunks_timed


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[dict]],
    k: int = 60,
    top_n: int = 5,
) -> list[dict]:
    """Fuse multiple ranked chunk lists using Reciprocal Rank Fusion (1 / (k + rank))."""
    if top_n <= 0:
        return []

    scores: dict[str, float] = {}
    docs_by_id: dict[str, dict] = {}
    dense_ranks: dict[str, int] = {}
    bm25_ranks: dict[str, int] = {}

    for ranked in ranked_lists:
        seen_in_list: set[str] = set()
        for rank, item in enumerate(ranked, start=1):
            section_id = item["section_id"]
            if section_id in seen_in_list:
                continue
            seen_in_list.add(section_id)
            scores[section_id] = scores.get(section_id, 0.0) + 1.0 / (k + rank)
            if item.get("dense_rank") is not None:
                dense_ranks[section_id] = int(item["dense_rank"])
            if item.get("bm25_rank") is not None:
                bm25_ranks[section_id] = int(item["bm25_rank"])
            if section_id not in docs_by_id:
                docs_by_id[section_id] = dict(item)

    ordered_ids = sorted(scores, key=lambda sid: scores[sid], reverse=True)[:top_n]
    fused: list[dict] = []
    for rrf_rank, sid in enumerate(ordered_ids, start=1):
        entry = dict(docs_by_id[sid])
        entry["score"] = round(scores[sid], 6)
        entry["rrf_score"] = entry["score"]
        entry["score_type"] = "rrf_rank_fusion"
        entry["rrf_rank"] = rrf_rank
        if sid in dense_ranks:
            entry["dense_rank"] = dense_ranks[sid]
        if sid in bm25_ranks:
            entry["bm25_rank"] = bm25_ranks[sid]
        fused.append(entry)
    return fused


def hybrid_search_timed(
    query: str,
    top_k: int | None = None,
    candidates: int | None = None,
    dense_hits: list[dict] | None = None,
    bm25_hits: list[dict] | None = None,
    base_timings: dict[str, int] | None = None,
) -> tuple[list[dict], dict[str, int]]:
    """Retrieve dense + BM25 candidates, fuse with RRF, and return stage timings."""
    limit = top_k if top_k is not None else settings.top_k
    cand = candidates if candidates is not None else max(settings.retrieval_candidates, limit)

    timings: dict[str, int] = dict(base_timings or {})
    if dense_hits is None:
        dense_hits, d_timings = search_chunks_timed(query, top_k=cand)
        timings.update(d_timings)
    if bm25_hits is None:
        bm25_hits, bm25_ms = search_bm25_timed(query, top_k=cand)
        timings["bm25_ms"] = bm25_ms

    t_rrf = time.perf_counter()
    fused = reciprocal_rank_fusion([dense_hits, bm25_hits], k=settings.rrf_k, top_n=limit)
    timings["rrf_ms"] = int((time.perf_counter() - t_rrf) * 1000)
    return fused, timings


def hybrid_search(
    query: str,
    top_k: int | None = None,
    candidates: int | None = None,
) -> list[dict]:
    """Retrieve dense + BM25 candidates and fuse them with RRF."""
    fused, _ = hybrid_search_timed(query, top_k=top_k, candidates=candidates)
    return fused


def answer_question(question: str, top_k: int | None = None) -> RAGResponse:
    """Retrieve hybrid RRF policy sections and generate a cited answer."""
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("Question cannot be empty.")

    start = time.perf_counter()
    sources, ret_timings = hybrid_search_timed(cleaned, top_k=top_k)
    user_prompt = build_user_prompt(cleaned, sources)
    t_llm = time.perf_counter()
    answer, provider = generate_answer_with_meta(SYSTEM_PROMPT, user_prompt)
    llm_ms = int((time.perf_counter() - t_llm) * 1000)
    elapsed_ms = int((time.perf_counter() - start) * 1000)

    return RAGResponse(
        question=cleaned,
        answer=answer,
        sources=sources,
        latency_ms=elapsed_ms,
        timings_ms={**ret_timings, "llm_ms": llm_ms, "total_ms": elapsed_ms},
        llm_provider=provider,
    )
