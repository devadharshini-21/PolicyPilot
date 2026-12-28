"""Phase 5 Cross-Encoder Reranker over Hybrid RRF candidates."""

from collections.abc import Callable, Sequence
from functools import lru_cache
import time
from typing import TYPE_CHECKING

from policypilot.config import settings
from policypilot.hybrid_rag import hybrid_search_timed
from policypilot.llm import generate_answer_with_meta
from policypilot.naive_rag import RAGResponse
from policypilot.prompts import SYSTEM_PROMPT, build_user_prompt

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder


@lru_cache(maxsize=1)
def get_reranker() -> "CrossEncoder":
    """Load and cache the MS MARCO MiniLM cross-encoder model."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(settings.reranker_model)


def is_reranker_loaded() -> bool:
    """Return True if the cross-encoder reranker is already loaded in memory."""
    return get_reranker.cache_info().currsize > 0


def rerank_chunks(
    query: str,
    candidates: Sequence[dict],
    top_k: int = 5,
    scorer: Callable[[list[tuple[str, str]]], Sequence[float]] | None = None,
) -> list[dict]:
    """Score (query, document) pairs jointly and return the top-k chunks."""
    if not candidates or top_k <= 0:
        return []

    pairs = [
        (query, f"{item.get('title', '')}\n{item.get('text', '')}".strip())
        for item in candidates
    ]
    predict_fn = scorer or get_reranker().predict
    scores = predict_fn(pairs)

    rescored: list[dict] = []
    for rrf_idx, (item, score) in enumerate(zip(candidates, scores), start=1):
        entry = dict(item)
        if "score" in entry and "rrf_score" not in entry:
            entry["rrf_score"] = entry["score"]
        rrf_rank = int(entry.get("rrf_rank") or rrf_idx)
        entry["rrf_rank"] = rrf_rank
        entry["rerank_score"] = float(score)
        entry["score"] = float(score)
        entry["score_type"] = "cross_encoder_logit"
        rescored.append(entry)

    rescored.sort(key=lambda c: c["rerank_score"], reverse=True)
    top = rescored[:top_k]
    for new_rank, entry in enumerate(top, start=1):
        entry["rerank_rank"] = new_rank
        entry["rank_delta"] = entry["rrf_rank"] - new_rank
    return top


def hybrid_rerank_search_timed(
    query: str,
    top_k: int | None = None,
    precomputed_rrf: list[dict] | None = None,
    base_timings: dict[str, int] | None = None,
) -> tuple[list[dict], dict[str, int]]:
    """Retrieve top-20 hybrid RRF candidates, rerank to top-k, and return stage timings."""
    limit = top_k if top_k is not None else settings.top_k
    cand_limit = max(settings.rerank_candidates, limit)

    if precomputed_rrf is None:
        candidates, timings = hybrid_search_timed(
            query, top_k=cand_limit, candidates=cand_limit
        )
    else:
        candidates = precomputed_rrf
        timings = dict(base_timings or {})

    t_rerank = time.perf_counter()
    reranked = rerank_chunks(query, candidates, top_k=limit)
    timings["rerank_ms"] = int((time.perf_counter() - t_rerank) * 1000)
    return reranked, timings


def hybrid_rerank_search(query: str, top_k: int | None = None) -> list[dict]:
    """Retrieve top-20 hybrid RRF candidates and rerank down to top-k."""
    reranked, _ = hybrid_rerank_search_timed(query, top_k=top_k)
    return reranked


def answer_question(question: str, top_k: int | None = None) -> RAGResponse:
    """Retrieve hybrid+reranked policy sections and generate a cited answer."""
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("Question cannot be empty.")

    start = time.perf_counter()
    sources, ret_timings = hybrid_rerank_search_timed(cleaned, top_k=top_k)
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
