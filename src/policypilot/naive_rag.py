"""Phase 1 Naive RAG pipeline: dense vector search + grounded LLM answer."""

from dataclasses import dataclass, field
import time

from policypilot.llm import generate_answer_with_meta
from policypilot.prompts import SYSTEM_PROMPT, build_user_prompt
from policypilot.vector_store import search_chunks_timed


@dataclass(frozen=True)
class RAGResponse:
    """Structured output returned by the RAG pipeline."""

    question: str
    answer: str
    sources: list[dict]
    latency_ms: int
    timings_ms: dict[str, int] = field(default_factory=dict)
    llm_provider: str = ""


def answer_question(question: str, top_k: int | None = None) -> RAGResponse:
    """Retrieve top-k policy sections and generate a cited answer."""
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("Question cannot be empty.")

    start = time.perf_counter()
    sources, ret_timings = search_chunks_timed(cleaned, top_k=top_k)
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
