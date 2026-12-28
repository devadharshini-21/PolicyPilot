# PolicyPilot

![CI](https://img.shields.io/badge/CI-GitHub%20Actions-3B82F6)
![Python](https://img.shields.io/badge/Python-3.11-3776AB)
![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant-14B8A6)

**Hybrid RAG customer-support platform (Qdrant dense search + BM25 + RRF + cross-encoder reranking) with stage-level latency observability, an automated 70-question evaluation harness, 20-sample human judge validation, a FastAPI backend, and a 5-section Streamlit SaaS UI for the fictional store *Northstar Devices*.**

- **Live Demo:** `<add-your-hosted-url>`
- **Demo & Screenshots:** Follow [docs/SCREENSHOT_CHECKLIST.md](docs/SCREENSHOT_CHECKLIST.md)

---

## Problem Statement

Customer-support policies are full of strict numbers, deadlines, and exceptions that vary by scenario (for example, *Northstar Devices* gives **48 hours** with refunded shipping for Damaged on Arrival, **30 days** without shipping refund for Defective items, **7 days** for Wrong Item, **15 days** with a **10% restocking fee** if opened for Standard Returns, and **12 months** repair/replace for Limited Warranty). Standard vector-only RAG misses exact thresholds (`INR 30,000`, `NS-POL-006.6`) or ranks near-duplicate policies inconsistently, while unmeasured chatbots hide hallucinations and regressions.

PolicyPilot solves this by combining:
1. Deterministic section-level policy chunking with stable metadata (`104` sections across `20` documents).
2. Hybrid retrieval (Qdrant dense vectors + BM25 keyword search + Reciprocal Rank Fusion) followed by cross-encoder reranking.
3. Quantitative offline + human-validated evaluation and a side-by-side Retrieval Experiment Lab that exposes wins, regressions, and stage timings honestly.

---

## Architecture & RAG Pipeline

![PolicyPilot Architecture](docs/architecture.svg)

1. **Section Chunking (`src/policypilot/chunking.py`):** Splits `NS-POL-001`–`NS-POL-020` on `## [DOC_ID.n]` headings into **104** chunks preserving `doc_id`, `section_id`, `title`, `category`, and `section_title`.
2. **Dense Search (`src/policypilot/vector_store.py`):** Embeds queries and chunks using `BAAI/bge-small-en-v1.5` (384 dims, normalized cosine similarity) in **Qdrant** with deterministic `uuid5` point IDs.
3. **Sparse BM25 Search (`src/policypilot/bm25_retriever.py`):** Builds an in-memory `BM25Okapi` index (`rank_bm25`) with comma-number normalization (`30,000` → `30000`).
4. **Reciprocal Rank Fusion (`src/policypilot/hybrid_rag.py`):** Plain-Python RRF (`1 / (60 + rank)`) over top-20 dense + top-20 BM25 candidates, avoiding fragile cross-scale score normalization.
5. **Cross-Encoder Reranking (`src/policypilot/reranker.py`):** `cross-encoder/ms-marco-MiniLM-L-6-v2` scores `(query, title + section)` pairs jointly and returns top `k=5`, recording rank shifts (`rrf_rank → rerank_rank`).
6. **Grounded Generation & Streaming (`src/policypilot/llm.py`, `src/policypilot/prompts.py`):** Thin wrapper using Groq (`openai/gpt-oss-20b` with `qwen/qwen3.8-27b` fallback) and Gemini (`gemini-3.5-flash-lite`) backup, supporting SSE token streaming (`/ask/stream`), inline `[section_id]` citations, and out-of-scope / prompt-injection refusal.

---

## Technology Stack

- **Embeddings & Reranker:** `sentence-transformers` (`BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`)
- **Vector Database & Sparse Retrieval:** Qdrant (`qdrant-client`) + `rank_bm25` + plain-Python RRF *(no LangChain or LlamaIndex)*
- **LLM Providers:** Groq + Google Gemini (`groq`, `google-genai`)
- **Backend & UI:** FastAPI + Pydantic + Streamlit (`httpx` SSE streaming)
- **Evaluation, Testing & CI:** `pandas`, custom IR metrics, LLM-as-judge, `pytest`, GitHub Actions, Docker + Docker Compose

---

## Setup & Deployment

### Option 1: Docker Compose (Qdrant + FastAPI + Streamlit)
1. Copy placeholders to `.env` and add your API keys:
   ```bash
   cp .env.example .env
   ```
2. Start all services (includes container healthchecks and persistent volumes):
   ```bash
   docker compose -f docker/docker-compose.yml up --build
   ```
3. Open **Streamlit UI** at `http://localhost:8501` and **FastAPI Docs** at `http://localhost:8000/docs`.

### Option 2: Local Development (Windows PowerShell)
```powershell
cd c:\Users\DELL\Downloads\policypilot-phase0\policypilot
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --no-deps -e .

# Terminal 1: Qdrant + FastAPI
docker compose -f docker/docker-compose.yml up -d qdrant
uvicorn policypilot.api:app --port 8000

# Terminal 2: Streamlit UI
streamlit run app/streamlit_app.py
```

### Hosted Deployment Notes
- GitHub Actions (`.github/workflows/ci.yml`) runs corpus checks, `pytest`, and the eval gate on every push/PR — **pushing to GitHub does not deploy the live app by itself**.
- To host on **Render**, **Hugging Face Spaces**, or a VM:
  - Set `GROQ_API_KEY`, `GEMINI_API_KEY`, `QDRANT_URL`, optional `QDRANT_API_KEY` (for managed **Qdrant Cloud**), and `POLICYPILOT_API_URL` as environment variables/secrets.
  - Use either managed Qdrant Cloud or a persistent disk mounted to `/qdrant/storage`.

---

## API Endpoints (`src/policypilot/api.py`)

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Live Qdrant connectivity, indexed section count, LLM key presence, model warmup state, and request telemetry |
| `POST` | `/ask` | Grounded RAG answer, citation chips, retrieved sources, stage latencies (`embed`, `qdrant`, `bm25`, `rrf`, `rerank`, `llm`), and `out_of_scope` flag |
| `POST` | `/ask/stream` | Server-Sent Events (`meta`, `token`, `done`, `error`) streaming endpoint |
| `POST` | `/compare` | Shared single-pass retrieval + concurrent LLM comparison across `naive`, `hybrid`, and `hybrid_rerank` with rank deltas and test-set Recall/MRR |
| `GET` | `/eval/summary` | Loads real measured JSON artifacts and full-dataset pairwise comparison from `eval/results/` |

---

## Evaluation Methodology & Actual Measured Results

The evaluation harness (`scripts/run_eval.py`) runs **70 questions** (`eval/testset/questions.jsonl`: `58` in-scope across all 20 policy files + `6` out-of-scope + `6` prompt-injection) with `top_k=5`.

| Pipeline Version | Recall@5 | MRR | Gold Hit Rate (58 Qs) | Faithfulness | Hallucination Rate | Answer Correctness | Safety Pass Rate (12 Qs) | Failing / 70 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Naive Dense** (Qdrant only) | 0.7486 | 0.7463 | 0.9138 | 0.9483 | 0.0517 | 0.7586 | 0.9167 | 15 |
| **Hybrid** (Dense + BM25 + RRF) | 0.7744 | 0.7615 | 0.8966 | 0.9483 | 0.0517 | 0.8621 | 1.0000 | 10 |
| **Hybrid + Rerank** (+ MiniLM) | **0.8132** | **0.8569** | **0.9310** | **1.0000** | **0.0000** | **0.8966** | **1.0000** | **7** |

### Additional Measured Evidence
- **Pairwise Retrieval Comparison (`hybrid_rerank` vs `naive` across 58 in-scope queries):** `10` improved, `45` tied, `3` regressed (`Q001`, `Q006`, `Q018`).
- **Expanded Safety & Adversarial Suite (`scripts/run_safety_tests.py`):** **16 / 16 passed (100.00%)** (`eval/results/safety_report.json`).
- **Human Judge Validation (`20` blind samples from `hybrid_rerank.json`):**
  - Correctness agreement: **95.00%** (`Cohen's kappa = 0.8750`)
  - Faithfulness agreement: **95.00%** (`Cohen's kappa = 0.0000`)

---

## Limitations & Known Failure Cases

1. **Short-section keyword misses (`Q001`, `Q006`, `Q018`):** On `Q001`, `NS-POL-003.2` is a 1-sentence chunk lacking query words like `cracked`, `screen`, and `shipping`, so BM25/RRF and the cross-encoder favored return-shipping sections (`NS-POL-009.1`, `NS-POL-017.3`) over `NS-POL-003.2`, causing Naive to hit gold (`0.333`) while Hybrid/Rerank missed (`0.0`).
2. **Remaining 7 failures in `hybrid_rerank`:** Logged transparently in `eval/results/hybrid_rerank.json` and surfaced in the Evaluation & Trust Center failure table.
3. **Provider rate-limit switch during batch evals:** `naive` and `hybrid` (`Q001–Q049`) ran on `openai/gpt-oss-20b` until hitting Groq's daily RPD cap; `hybrid` (`Q050–Q070`) and `hybrid_rerank` ran on `qwen/qwen3.8-27b`, and `naive` had 2 transient provider errors (`Q049`, `Q070`).
4. **Cohen's kappa prevalence paradox:** Faithfulness agreement was `95%` (`19/20`), yet `kappa` was `0.0000` because the judge predicted `true` on all 20 items (`p_e = 0.95`).
5. **Cold-start latency:** On CPU with 8 GB RAM, first-time model loading (`BAAI/bge-small-en-v1.5` + `ms-marco-MiniLM-L-6-v2`) takes tens of seconds (for example `436,999 ms` on `Q059` in `safety_report.json`); FastAPI background warmup mitigates this after startup.

---

## Screenshots & Demo Recording

See [docs/SCREENSHOT_CHECKLIST.md](docs/SCREENSHOT_CHECKLIST.md) for the exact steps to capture screenshots of the 5 SaaS sections and a short LinkedIn demo GIF into `docs/`.

---

*Disclaimer: **Northstar Devices** is a fictional online store created strictly for AI engineering portfolio demonstration and synthetic RAG evaluation.*
