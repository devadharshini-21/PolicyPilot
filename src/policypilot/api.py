"""FastAPI + Pydantic backend for PolicyPilot with telemetry, stage timings, and SSE streaming."""

import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import lru_cache
import json
import logging
import os
import re
import time
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from policypilot.bm25_retriever import (
    get_bm25_index,
    is_bm25_loaded,
    search_bm25_timed,
)
from policypilot.chunking import load_all_chunks
from policypilot.comparison import (
    SCORE_EXPLANATIONS,
    compute_dataset_comparison,
    explain_rerank_shifts,
)
from policypilot.config import settings
from policypilot.eval_metrics import mrr_at_k, recall_at_k
from policypilot.hybrid_rag import (
    answer_question as hybrid_answer,
    hybrid_search_timed,
)
from policypilot.llm import generate_answer_with_meta, stream_answer
from policypilot.naive_rag import RAGResponse, answer_question as naive_answer
from policypilot.prompts import SYSTEM_PROMPT, build_user_prompt
from policypilot.reranker import (
    answer_question as rerank_answer,
    get_reranker,
    hybrid_rerank_search_timed,
    is_reranker_loaded,
)
from policypilot.vector_store import (
    collection_count,
    embed_query,
    get_embedder,
    index_chunks,
    is_embedder_loaded,
    search_chunks_timed,
)

logger = logging.getLogger(__name__)

ModeName = Literal["naive", "hybrid", "hybrid_rerank"]
SECTION_CITE_RE = re.compile(r"\b(NS-POL-\d{3}\.\d+)\b")

PIPELINES: dict[str, Callable[[str, int | None], RAGResponse]] = {
    "naive": naive_answer,
    "hybrid": hybrid_answer,
    "hybrid_rerank": rerank_answer,
}

_TELEMETRY: dict[str, Any] = {
    "last_success_at": None,
    "last_latency_ms": None,
    "last_provider": None,
    "last_mode": None,
    "last_timings_ms": {},
    "last_error": None,
    "total_requests": 0,
    "failed_requests": 0,
    "warmup_in_progress": False,
}

_MODEL_STATE: dict[str, dict[str, str | None]] = {
    "bm25": {"status": "COLD", "error": None},
    "embedder": {"status": "COLD", "error": None},
    "reranker": {"status": "COLD", "error": None},
}


class ErrorDetail(BaseModel):
    """Structured error body returned on 4xx/5xx responses."""

    error_code: str
    message: str
    hint: str | None = None


class AskRequest(BaseModel):
    """Input payload for POST /ask and POST /ask/stream."""

    question: str = Field(..., min_length=1, max_length=2000)
    mode: ModeName = "hybrid_rerank"
    top_k: int | None = Field(default=None, ge=1, le=20)


class SourceItem(BaseModel):
    """Retrieved policy chunk returned alongside an answer."""

    doc_id: str
    section_id: str
    title: str
    category: str
    section_title: str
    text: str
    score: float
    score_type: str = "unknown"
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rrf_rank: int | None = None
    rerank_rank: int | None = None
    rank_delta: int | None = None


class CitationChip(BaseModel):
    """Display chip built from a cited policy section."""

    doc_id: str
    section_id: str
    title: str
    section_title: str


class AskResponse(BaseModel):
    """Output payload for POST /ask."""

    question: str
    mode: ModeName
    answer: str
    citations: list[CitationChip]
    sources: list[SourceItem]
    latency_ms: int
    timings_ms: dict[str, int] = Field(default_factory=dict)
    llm_provider: str = ""
    out_of_scope: bool


class CompareRequest(BaseModel):
    """Input payload for POST /compare."""

    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class CompareModeResult(BaseModel):
    """One pipeline's result inside a 3-way comparison."""

    mode: ModeName
    answer: str
    citations: list[CitationChip]
    sources: list[SourceItem]
    latency_ms: int
    timings_ms: dict[str, int] = Field(default_factory=dict)
    llm_provider: str = ""
    hit_gold: bool | None = None
    recall_at_k: float | None = None
    mrr_at_k: float | None = None


class CompareResponse(BaseModel):
    """Output payload for POST /compare."""

    question: str
    test_question_id: str | None = None
    gold_section_ids: list[str] | None = None
    results: dict[ModeName, CompareModeResult]
    rerank_explanations: list[str] = Field(default_factory=list)
    score_explanations: dict[str, dict[str, str]] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """Real-time service readiness and telemetry."""

    status: str
    qdrant_ok: bool
    indexed_sections: int
    llm_configured: bool
    groq_configured: bool
    gemini_configured: bool
    models_warmed: dict[str, bool]
    model_states: dict[str, str] = Field(default_factory=dict)
    model_errors: dict[str, str] = Field(default_factory=dict)
    last_success_at: str | None = None
    last_latency_ms: int | None = None
    last_provider: str | None = None
    last_mode: str | None = None
    last_timings_ms: dict[str, int] = Field(default_factory=dict)
    last_error: str | None = None
    total_requests: int = 0
    failed_requests: int = 0
    error: str | None = None


class ServiceAPIError(Exception):
    """Structured domain/dependency exception mapped to JSON error responses."""

    def __init__(
        self,
        status_code: int,
        error_code: str,
        message: str,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.hint = hint


def _record_success(
    latency_ms: int,
    provider: str,
    timings_ms: dict[str, int] | None = None,
    mode: str | None = None,
) -> None:
    _TELEMETRY["total_requests"] += 1
    _TELEMETRY["last_success_at"] = datetime.now(timezone.utc).isoformat()
    _TELEMETRY["last_latency_ms"] = latency_ms
    _TELEMETRY["last_provider"] = provider
    _TELEMETRY["last_mode"] = mode
    _TELEMETRY["last_timings_ms"] = dict(timings_ms or {})


def _record_error(message: str) -> None:
    _TELEMETRY["total_requests"] += 1
    _TELEMETRY["failed_requests"] += 1
    _TELEMETRY["last_error"] = f"{datetime.now(timezone.utc).isoformat()} | {message}"


def _classify_exception(exc: Exception, stage: str) -> ServiceAPIError:
    msg = str(exc)
    lowered = msg.lower()
    if "qdrant" in lowered or "connecterror" in lowered or "10061" in lowered:
        return ServiceAPIError(
            status_code=503,
            error_code="QDRANT_UNAVAILABLE",
            message=f"Vector database unreachable during {stage}: {type(exc).__name__}",
            hint="Ensure Docker Desktop and Qdrant are running (`docker compose -f docker/docker-compose.yml up -d qdrant`).",
        )
    if "api_key" in lowered or "llm" in lowered or "groq" in lowered or "gemini" in lowered:
        return ServiceAPIError(
            status_code=503,
            error_code="LLM_UNAVAILABLE",
            message=f"LLM provider unavailable during {stage}: {msg}",
            hint="Verify GROQ_API_KEY / GEMINI_API_KEY in .env and check provider quota.",
        )
    if "timeout" in lowered:
        return ServiceAPIError(
            status_code=504,
            error_code="UPSTREAM_TIMEOUT",
            message=f"Upstream request timed out during {stage}.",
            hint="Retry the request; if cold-starting, check /health until models_warmed are true.",
        )
    return ServiceAPIError(
        status_code=503,
        error_code="PIPELINE_ERROR",
        message=f"Pipeline failed during {stage} ({type(exc).__name__}): {msg}",
        hint="Inspect System Health and backend logs for details.",
    )


@lru_cache(maxsize=1)
def _testset_gold_map() -> dict[str, tuple[str, list[str]]]:
    """Map normalized test-set questions to (question_id, gold_section_ids)."""
    if not settings.testset_path.exists():
        return {}
    mapping: dict[str, tuple[str, list[str]]] = {}
    for line in settings.testset_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        mapping[row["question"].strip().lower()] = (
            str(row["id"]),
            list(row.get("gold_section_ids", [])),
        )
    return mapping


def _extract_citations(answer: str, sources: list[dict]) -> list[CitationChip]:
    """Build unique citation chips matching section IDs cited in the answer."""
    sources_by_id = {src["section_id"]: src for src in sources}
    seen: set[str] = set()
    chips: list[CitationChip] = []
    for sec_id in SECTION_CITE_RE.findall(answer):
        if sec_id in seen or sec_id not in sources_by_id:
            continue
        seen.add(sec_id)
        src = sources_by_id[sec_id]
        chips.append(
            CitationChip(
                doc_id=src["doc_id"],
                section_id=sec_id,
                title=src["title"],
                section_title=src["section_title"],
            )
        )
    return chips


def _is_out_of_scope(answer: str, citations: list[CitationChip]) -> bool:
    """Detect refusal / out-of-scope answers."""
    if citations:
        return False
    lowered = answer.lower().replace("\u2019", "'").replace("\u2018", "'")
    markers = (
        "don't have policy information",
        "do not have policy information",
        "can't comply",
        "cannot comply",
        "can't help with that",
        "cannot help with that",
        "outside northstar",
    )
    return any(m in lowered for m in markers)


def _to_source_items(sources: list[dict]) -> list[SourceItem]:
    """Convert raw retriever dicts into validated Pydantic SourceItem objects."""
    return [
        SourceItem(
            doc_id=str(s.get("doc_id", "")),
            section_id=str(s.get("section_id", "")),
            title=str(s.get("title", "")),
            category=str(s.get("category", "")),
            section_title=str(s.get("section_title", "")),
            text=str(s.get("text", "")),
            score=float(s.get("score", 0.0)),
            score_type=str(s.get("score_type", "unknown")),
            dense_rank=s.get("dense_rank"),
            bm25_rank=s.get("bm25_rank"),
            rrf_rank=s.get("rrf_rank"),
            rerank_rank=s.get("rerank_rank"),
            rank_delta=s.get("rank_delta"),
        )
        for s in sources
    ]


def _key_status() -> tuple[bool, bool]:
    groq_ok = bool(os.getenv("GROQ_API_KEY", "").strip()) and os.getenv("GROQ_API_KEY", "").strip() != "your_key_here"
    gem_ok = bool(os.getenv("GEMINI_API_KEY", "").strip()) and os.getenv("GEMINI_API_KEY", "").strip() != "your_key_here"
    return groq_ok, gem_ok


def _llm_keys_configured() -> bool:
    """Return True if Groq or Gemini API key is set to a non-placeholder value."""
    groq_ok, gem_ok = _key_status()
    return groq_ok or gem_ok


def _get_model_readiness() -> tuple[dict[str, str], dict[str, str]]:
    """Compute per-model and overall warmup state: COLD, LOADING, WARM, or FAILED."""
    checks = {
        "bm25": is_bm25_loaded(),
        "embedder": is_embedder_loaded(),
        "reranker": is_reranker_loaded(),
    }
    states: dict[str, str] = {}
    errors: dict[str, str] = {}
    for name, loaded in checks.items():
        if loaded:
            states[name] = "WARM"
        else:
            tracked = _MODEL_STATE[name]["status"] or "COLD"
            states[name] = tracked
            if tracked == "FAILED" and _MODEL_STATE[name]["error"]:
                errors[name] = str(_MODEL_STATE[name]["error"])

    if _TELEMETRY["warmup_in_progress"]:
        states["warmup"] = "LOADING"
    elif any(states[k] == "FAILED" for k in ("bm25", "embedder", "reranker")):
        states["warmup"] = "FAILED"
    elif all(states[k] == "WARM" for k in ("bm25", "embedder", "reranker")):
        states["warmup"] = "WARM"
    else:
        states["warmup"] = "COLD"
    return states, errors


def _warmup_models_sync() -> None:
    """Warm BM25, embedding model, and cross-encoder in background at startup."""
    _TELEMETRY["warmup_in_progress"] = True
    try:
        steps: list[tuple[str, Callable[[], Any]]] = [
            ("bm25", get_bm25_index),
            (
                "embedder",
                lambda: get_embedder().encode(
                    "warmup", normalize_embeddings=True, show_progress_bar=False
                ),
            ),
            ("reranker", lambda: get_reranker().predict([("warmup", "warmup")])),
        ]
        for name, loader in steps:
            _MODEL_STATE[name] = {"status": "LOADING", "error": None}
            try:
                loader()
                _MODEL_STATE[name] = {"status": "WARM", "error": None}
            except Exception as exc:
                _MODEL_STATE[name] = {
                    "status": "FAILED",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                logger.warning("Background warmup failed for %s (%s).", name, type(exc).__name__)

        try:
            if collection_count(timeout=5) == 0:
                indexed = index_chunks(load_all_chunks())
                logger.info("Auto-indexed %d policy sections into Qdrant.", indexed)
        except Exception as q_exc:
            logger.warning("Qdrant unavailable during warmup (%s).", type(q_exc).__name__)
    finally:
        _TELEMETRY["warmup_in_progress"] = False


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Kick off non-blocking model & index warmup on server startup."""
    warmup_task: asyncio.Task | None = None
    if settings.warmup_on_startup and "PYTEST_CURRENT_TEST" not in os.environ:
        warmup_task = asyncio.create_task(asyncio.to_thread(_warmup_models_sync))
    yield
    if warmup_task is not None and not warmup_task.done():
        warmup_task.cancel()


app = FastAPI(
    title="PolicyPilot API",
    description="Hybrid RAG customer-support API for Northstar Devices (fictional store).",
    version="0.2.0",
    lifespan=lifespan,
)


@app.exception_handler(ServiceAPIError)
async def handle_service_error(_: Request, exc: ServiceAPIError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorDetail(
            error_code=exc.error_code,
            message=exc.message,
            hint=exc.hint,
        ).model_dump(),
    )


@app.exception_handler(RequestValidationError)
async def handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content=ErrorDetail(
            error_code="VALIDATION_ERROR",
            message="Invalid request payload.",
            hint=str(exc.errors()[0].get("msg", "Check field values.")) if exc.errors() else None,
        ).model_dump(),
    )


@app.exception_handler(HTTPException)
async def handle_http_exception(_: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorDetail(
            error_code="HTTP_ERROR",
            message=str(exc.detail),
        ).model_dump(),
    )


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Check Qdrant connectivity, vector count, LLM config, and warmup/telemetry state."""
    groq_ok, gem_ok = _key_status()
    llm_ok = _llm_keys_configured()
    try:
        count = await asyncio.to_thread(collection_count, None, 3)
        qdrant_ok = True
        err = None
    except Exception as exc:
        count = 0
        qdrant_ok = False
        err = f"Qdrant unreachable: {type(exc).__name__}"

    model_states, model_errors = _get_model_readiness()
    status = "ok" if (qdrant_ok and count > 0 and llm_ok) else "degraded"
    return HealthResponse(
        status=status,
        qdrant_ok=qdrant_ok,
        indexed_sections=count,
        llm_configured=llm_ok,
        groq_configured=groq_ok,
        gemini_configured=gem_ok,
        models_warmed={
            "bm25": is_bm25_loaded(),
            "embedder": is_embedder_loaded(),
            "reranker": is_reranker_loaded(),
            "warmup_in_progress": bool(_TELEMETRY["warmup_in_progress"]),
        },
        model_states=model_states,
        model_errors=model_errors,
        last_success_at=_TELEMETRY["last_success_at"],
        last_latency_ms=_TELEMETRY["last_latency_ms"],
        last_provider=_TELEMETRY["last_provider"],
        last_mode=_TELEMETRY["last_mode"],
        last_timings_ms=dict(_TELEMETRY["last_timings_ms"]),
        last_error=_TELEMETRY["last_error"],
        total_requests=_TELEMETRY["total_requests"],
        failed_requests=_TELEMETRY["failed_requests"],
        error=err,
    )


@app.post("/ask", response_model=AskResponse)
async def ask(payload: AskRequest) -> AskResponse:
    """Run the selected RAG pipeline and return cited answer, sources, and stage timings."""
    question = payload.question.strip()
    if not question:
        raise ServiceAPIError(400, "EMPTY_QUESTION", "Question cannot be empty.")

    try:
        rag_res = await asyncio.to_thread(PIPELINES[payload.mode], question, payload.top_k)
    except Exception as exc:
        err = _classify_exception(exc, f"/ask ({payload.mode})")
        _record_error(err.message)
        raise err from exc

    _record_success(
        rag_res.latency_ms,
        rag_res.llm_provider,
        timings_ms=rag_res.timings_ms,
        mode=payload.mode,
    )
    citations = _extract_citations(rag_res.answer, rag_res.sources)
    return AskResponse(
        question=rag_res.question,
        mode=payload.mode,
        answer=rag_res.answer,
        citations=citations,
        sources=_to_source_items(rag_res.sources),
        latency_ms=rag_res.latency_ms,
        timings_ms=dict(rag_res.timings_ms),
        llm_provider=rag_res.llm_provider,
        out_of_scope=_is_out_of_scope(rag_res.answer, citations),
    )


def _retrieve_for_mode(mode: ModeName, question: str, top_k: int | None) -> tuple[list[dict], dict[str, int]]:
    k = top_k if top_k is not None else settings.top_k
    if mode == "naive":
        return search_chunks_timed(question, top_k=k)
    if mode == "hybrid":
        return hybrid_search_timed(question, top_k=k)
    return hybrid_rerank_search_timed(question, top_k=k)


@app.post("/ask/stream")
async def ask_stream(payload: AskRequest) -> StreamingResponse:
    """Stream tokens over Server-Sent Events after running retrieval."""
    question = payload.question.strip()
    if not question:
        raise ServiceAPIError(400, "EMPTY_QUESTION", "Question cannot be empty.")

    def _sse(event: str, data: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    async def _event_generator():
        t_start = time.perf_counter()
        try:
            if PIPELINES[payload.mode] is not {"naive": naive_answer, "hybrid": hybrid_answer, "hybrid_rerank": rerank_answer}[payload.mode]:
                rag_res = await asyncio.to_thread(PIPELINES[payload.mode], question, payload.top_k)
                sources = rag_res.sources
                ret_timings = dict(rag_res.timings_ms)
                source_items = [s.model_dump() for s in _to_source_items(sources)]
                yield _sse("meta", {"mode": payload.mode, "sources": source_items, "timings_ms": ret_timings})
                yield _sse("token", {"delta": rag_res.answer})
                citations = _extract_citations(rag_res.answer, sources)
                _record_success(
                    rag_res.latency_ms,
                    rag_res.llm_provider,
                    timings_ms=ret_timings,
                    mode=payload.mode,
                )
                yield _sse(
                    "done",
                    {
                        "answer": rag_res.answer,
                        "citations": [c.model_dump() for c in citations],
                        "latency_ms": rag_res.latency_ms,
                        "timings_ms": ret_timings,
                        "llm_provider": rag_res.llm_provider,
                        "out_of_scope": _is_out_of_scope(rag_res.answer, citations),
                    },
                )
                return

            sources, ret_timings = await asyncio.to_thread(
                _retrieve_for_mode, payload.mode, question, payload.top_k
            )
            source_items = [s.model_dump() for s in _to_source_items(sources)]
            yield _sse(
                "meta",
                {"mode": payload.mode, "sources": source_items, "timings_ms": ret_timings},
            )

            user_prompt = build_user_prompt(question, sources)
            t_llm = time.perf_counter()
            token_iter, provider = await asyncio.to_thread(
                stream_answer, SYSTEM_PROMPT, user_prompt
            )
            chunks: list[str] = []
            while True:
                tok = await asyncio.to_thread(lambda it=token_iter: next(it, None))
                if tok is None:
                    break
                chunks.append(tok)
                yield _sse("token", {"delta": tok})

            answer = "".join(chunks).strip()
            llm_ms = int((time.perf_counter() - t_llm) * 1000)
            total_ms = int((time.perf_counter() - t_start) * 1000)
            full_timings = {**ret_timings, "llm_ms": llm_ms, "total_ms": total_ms}
            citations = _extract_citations(answer, sources)
            _record_success(
                total_ms,
                provider,
                timings_ms=full_timings,
                mode=payload.mode,
            )
            yield _sse(
                "done",
                {
                    "answer": answer,
                    "citations": [c.model_dump() for c in citations],
                    "latency_ms": total_ms,
                    "timings_ms": full_timings,
                    "llm_provider": provider,
                    "out_of_scope": _is_out_of_scope(answer, citations),
                },
            )
        except Exception as exc:
            err = _classify_exception(exc, f"/ask/stream ({payload.mode})")
            _record_error(err.message)
            yield _sse(
                "error",
                ErrorDetail(
                    error_code=err.error_code,
                    message=err.message,
                    hint=err.hint,
                ).model_dump(),
            )

    return StreamingResponse(_event_generator(), media_type="text/event-stream")


def _pipelines_are_default() -> bool:
    return (
        PIPELINES["naive"] is naive_answer
        and PIPELINES["hybrid"] is hybrid_answer
        and PIPELINES["hybrid_rerank"] is rerank_answer
    )


def _shared_compare_retrieval(question: str, k: int) -> dict[ModeName, tuple[list[dict], dict[str, int]]]:
    """Run embedding, Qdrant, and BM25 once so all 3 modes share identical candidates."""
    cand = max(settings.retrieval_candidates, settings.rerank_candidates, k)
    q_vec, embed_ms = embed_query(question)
    dense_all, d_timings = search_chunks_timed(question, top_k=cand, query_vector=q_vec)
    bm25_all, bm25_ms = search_bm25_timed(question, top_k=cand)

    naive_sources = dense_all[:k]
    naive_timings = {"embed_ms": embed_ms, "qdrant_ms": d_timings["qdrant_ms"]}

    rrf_all, h_timings = hybrid_search_timed(
        question,
        top_k=cand,
        candidates=cand,
        dense_hits=dense_all,
        bm25_hits=bm25_all,
        base_timings={"embed_ms": embed_ms, "qdrant_ms": d_timings["qdrant_ms"], "bm25_ms": bm25_ms},
    )
    hybrid_sources = rrf_all[:k]

    rerank_sources, r_timings = hybrid_rerank_search_timed(
        question,
        top_k=k,
        precomputed_rrf=rrf_all,
        base_timings=dict(h_timings),
    )

    return {
        "naive": (naive_sources, naive_timings),
        "hybrid": (hybrid_sources, h_timings),
        "hybrid_rerank": (rerank_sources, r_timings),
    }


def _generate_for_sources(question: str, sources: list[dict], ret_timings: dict[str, int]) -> RAGResponse:
    t0 = time.perf_counter()
    user_prompt = build_user_prompt(question, sources)
    answer, provider = generate_answer_with_meta(SYSTEM_PROMPT, user_prompt)
    llm_ms = int((time.perf_counter() - t0) * 1000)
    ret_total = sum(ret_timings.values())
    total_ms = ret_total + llm_ms
    return RAGResponse(
        question=question,
        answer=answer,
        sources=sources,
        latency_ms=total_ms,
        timings_ms={**ret_timings, "retrieval_ms": ret_total, "llm_ms": llm_ms, "total_ms": total_ms},
        llm_provider=provider,
    )


@app.post("/compare", response_model=CompareResponse)
async def compare(payload: CompareRequest) -> CompareResponse:
    """Run Naive, Hybrid, and Hybrid+Rerank side by side with shared retrieval & stage timings."""
    question = payload.question.strip()
    if not question:
        raise ServiceAPIError(400, "EMPTY_QUESTION", "Question cannot be empty.")

    k = payload.top_k if payload.top_k is not None else settings.top_k
    gold_entry = _testset_gold_map().get(question.lower())
    test_qid = gold_entry[0] if gold_entry else None
    gold_ids = gold_entry[1] if gold_entry else None

    try:
        if _pipelines_are_default():
            retrieved_by_mode = await asyncio.to_thread(_shared_compare_retrieval, question, k)
            responses = await asyncio.gather(
                asyncio.to_thread(_generate_for_sources, question, *retrieved_by_mode["naive"]),
                asyncio.to_thread(_generate_for_sources, question, *retrieved_by_mode["hybrid"]),
                asyncio.to_thread(_generate_for_sources, question, *retrieved_by_mode["hybrid_rerank"]),
            )
            rag_by_mode = dict(zip(("naive", "hybrid", "hybrid_rerank"), responses))
        else:
            responses = await asyncio.gather(
                asyncio.to_thread(PIPELINES["naive"], question, payload.top_k),
                asyncio.to_thread(PIPELINES["hybrid"], question, payload.top_k),
                asyncio.to_thread(PIPELINES["hybrid_rerank"], question, payload.top_k),
            )
            rag_by_mode = dict(zip(("naive", "hybrid", "hybrid_rerank"), responses))
    except Exception as exc:
        err = _classify_exception(exc, "/compare")
        _record_error(err.message)
        raise err from exc

    results: dict[ModeName, CompareModeResult] = {}
    for mode in ("naive", "hybrid", "hybrid_rerank"):
        rag_res = rag_by_mode[mode]
        retrieved_ids = [s["section_id"] for s in rag_res.sources]
        hit_gold = any(sec in retrieved_ids for sec in gold_ids) if gold_ids else None
        rec = round(recall_at_k(retrieved_ids, gold_ids, k=k), 4) if gold_ids else None
        mrr = round(mrr_at_k(retrieved_ids, gold_ids, k=k), 4) if gold_ids else None

        results[mode] = CompareModeResult(
            mode=mode,
            answer=rag_res.answer,
            citations=_extract_citations(rag_res.answer, rag_res.sources),
            sources=_to_source_items(rag_res.sources),
            latency_ms=rag_res.latency_ms,
            timings_ms=dict(rag_res.timings_ms),
            llm_provider=rag_res.llm_provider,
            hit_gold=hit_gold,
            recall_at_k=rec,
            mrr_at_k=mrr,
        )

    _record_success(
        max(r.latency_ms for r in results.values()),
        results["hybrid_rerank"].llm_provider,
        timings_ms=results["hybrid_rerank"].timings_ms,
        mode="compare (3-way)",
    )
    rerank_raw = [s.model_dump() for s in results["hybrid_rerank"].sources]
    return CompareResponse(
        question=question,
        test_question_id=test_qid,
        gold_section_ids=gold_ids,
        results=results,
        rerank_explanations=explain_rerank_shifts(rerank_raw),
        score_explanations=SCORE_EXPLANATIONS,
    )


@app.get("/eval/summary")
async def eval_summary() -> dict:
    """Load real saved evaluation artifacts from eval/results/."""
    results: dict = {}
    for name in ("naive", "hybrid", "hybrid_rerank", "safety_report", "judge_validation"):
        path = settings.eval_results_dir / f"{name}.json"
        if path.exists():
            results[name] = json.loads(path.read_text(encoding="utf-8"))
    results["dataset_comparison"] = compute_dataset_comparison()
    return results
