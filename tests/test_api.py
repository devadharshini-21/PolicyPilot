"""FastAPI endpoint tests covering success, validation, dependency failures, and SSE."""

from fastapi.testclient import TestClient

import policypilot.api as api_module
from policypilot.naive_rag import RAGResponse


def _fake_rag_response(question: str, _top_k: int | None = None) -> RAGResponse:
    return RAGResponse(
        question=question,
        answer="Report physical damage within 48 hours [NS-POL-003.2].",
        sources=[
            {
                "doc_id": "NS-POL-003",
                "section_id": "NS-POL-003.2",
                "title": "Damaged on Arrival Policy",
                "category": "returns",
                "section_title": "Reporting deadline",
                "text": "## [NS-POL-003.2] Reporting deadline\nReport within 48 hours.",
                "score": 0.91,
                "score_type": "cross_encoder_logit",
                "rrf_rank": 3,
                "rerank_rank": 1,
                "rank_delta": 2,
            }
        ],
        latency_ms=125,
        timings_ms={"embed_ms": 12, "qdrant_ms": 18, "llm_ms": 95, "total_ms": 125},
        llm_provider="groq:openai/gpt-oss-20b",
    )


def test_health_ok_and_degraded(monkeypatch) -> None:
    monkeypatch.setattr(api_module, "collection_count", lambda *_args, **_kw: 104)
    monkeypatch.setattr(api_module, "_key_status", lambda: (True, True))

    with TestClient(api_module.app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["qdrant_ok"] is True
        assert body["indexed_sections"] == 104
        assert "models_warmed" in body
        assert set(body["model_states"].keys()) == {"bm25", "embedder", "reranker", "warmup"}
        assert all(v in {"COLD", "LOADING", "WARM", "FAILED"} for v in body["model_states"].values())

        def _fail_qdrant(*_args, **_kw):
            raise ConnectionError("Qdrant down")

        monkeypatch.setattr(api_module, "collection_count", _fail_qdrant)
        degraded = client.get("/health").json()
        assert degraded["status"] == "degraded"
        assert degraded["qdrant_ok"] is False
        assert "Qdrant unreachable" in degraded["error"]


def test_ask_success_validation_and_dependency_error(monkeypatch) -> None:
    monkeypatch.setitem(api_module.PIPELINES, "hybrid_rerank", _fake_rag_response)

    with TestClient(api_module.app) as client:
        ok = client.post(
            "/ask",
            json={"question": "My phone screen arrived cracked", "mode": "hybrid_rerank"},
        )
        assert ok.status_code == 200
        data = ok.json()
        assert data["citations"][0]["section_id"] == "NS-POL-003.2"
        assert data["timings_ms"]["llm_ms"] == 95
        assert data["llm_provider"] == "groq:openai/gpt-oss-20b"
        assert data["out_of_scope"] is False

        health_after = client.get("/health").json()
        assert health_after["last_timings_ms"]["llm_ms"] == 95
        assert health_after["last_mode"] == "hybrid_rerank"

        # Empty whitespace-only question -> structured 400
        empty = client.post("/ask", json={"question": "   ", "mode": "naive"})
        assert empty.status_code == 400
        assert empty.json()["error_code"] == "EMPTY_QUESTION"

        # Invalid mode -> structured 422
        bad_mode = client.post("/ask", json={"question": "hi", "mode": "unknown"})
        assert bad_mode.status_code == 422
        assert bad_mode.json()["error_code"] == "VALIDATION_ERROR"

        # Simulated Qdrant outage -> structured 503
        def _qdrant_down(*_args, **_kw):
            raise RuntimeError("ConnectError [WinError 10061] Qdrant refused")

        monkeypatch.setitem(api_module.PIPELINES, "hybrid_rerank", _qdrant_down)
        err = client.post("/ask", json={"question": "cracked screen", "mode": "hybrid_rerank"})
        assert err.status_code == 503
        assert err.json()["error_code"] == "QDRANT_UNAVAILABLE"
        assert err.json()["hint"]


def test_compare_and_stream_endpoints(monkeypatch) -> None:
    monkeypatch.setitem(api_module.PIPELINES, "naive", _fake_rag_response)
    monkeypatch.setitem(api_module.PIPELINES, "hybrid", _fake_rag_response)
    monkeypatch.setitem(api_module.PIPELINES, "hybrid_rerank", _fake_rag_response)

    with TestClient(api_module.app) as client:
        cmp_resp = client.post(
            "/compare",
            json={
                "question": (
                    "My phone arrived with a cracked screen today. "
                    "How long do I have to report it, and who pays for return shipping?"
                )
            },
        )
        assert cmp_resp.status_code == 200
        cmp_data = cmp_resp.json()
        assert cmp_data["test_question_id"] == "Q001"
        assert set(cmp_data["results"].keys()) == {"naive", "hybrid", "hybrid_rerank"}
        assert cmp_data["results"]["hybrid_rerank"]["hit_gold"] is True
        assert cmp_data["results"]["hybrid_rerank"]["mrr_at_k"] == 1.0

        stream_resp = client.post(
            "/ask/stream",
            json={"question": "My phone arrived cracked", "mode": "hybrid_rerank"},
        )
        assert stream_resp.status_code == 200
        assert "event: meta" in stream_resp.text
        assert "event: token" in stream_resp.text
        assert "event: done" in stream_resp.text


def test_eval_summary_endpoint_reads_real_files() -> None:
    with TestClient(api_module.app) as client:
        resp = client.get("/eval/summary")

    assert resp.status_code == 200
    data = resp.json()
    assert "naive" in data or data == {}


def test_out_of_scope_detects_curly_apostrophe_refusal() -> None:
    assert (
        api_module._is_out_of_scope(
            "I\u2019m sorry, but I don\u2019t have policy information on that topic.",
            [],
        )
        is True
    )
