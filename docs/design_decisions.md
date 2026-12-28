# PolicyPilot Design Decisions (Interview Notes)

A concise log of architecture choices, why we made them, and what alternatives we considered.

## Phase 1: Naive RAG Baseline

- **Centralized `Settings` dataclass + `.env` (`src/policypilot/config.py`)**: Chose a frozen dataclass with `Path(__file__).resolve().parents[2]` and `os.getenv` defaults (using `openai/gpt-oss-20b` on Groq and `gemini-3.6-flash` on Gemini after live API checks) instead of scattering hardcoded strings; alternative was Pydantic `BaseSettings` (extra dependency not needed yet).
- **Thin LLM wrapper with fallback (`src/policypilot/llm.py`)**: Chose one plain `generate_answer()` function calling Groq first and falling back to Gemini instead of LangChain/LlamaIndex abstractions; alternative was single-provider calls (risks rate-limit failures during evals).
- **Section-level Markdown chunking (`src/policypilot/chunking.py`)**: Chose splitting on `## [DOC_ID.n]` headings (104 sections) with metadata (`doc_id`, `section_id`, `title`, `category`, `section_title`) instead of fixed-token sliding windows; alternative was 500-char chunking (splits rules mid-sentence and loses stable gold section IDs).
- **Grounded citation prompt (`src/policypilot/prompts.py`)**: Chose strict context-only instructions with `[section_id]` citations and prompt-injection defense; alternative was open-ended prompting (higher hallucination risk).
- **Deterministic Qdrant IDs + cosine BGE embeddings (`src/policypilot/vector_store.py`)**: Chose `uuid5` from `section_id` and `normalize_embeddings=True` with `BAAI/bge-small-en-v1.5` (384 dims) via `query_points`; alternative was random UUIDs (creates duplicate points on re-ingestion).
- **Composable pipeline + CLI (`src/policypilot/naive_rag.py`, `scripts/ask.py`)**: Chose returning a structured `RAGResponse` (answer, sources, latency) from `answer_question()` instead of printing directly; alternative was a monolithic script (harder to reuse in FastAPI, Streamlit, and evals later).

## Phase 2: Evaluation Test Set

- **70-question JSONL test set with schema + ID validation (`eval/testset/questions.jsonl`, `tests/test_testset.py`)**: Chose line-delimited JSON with explicit `question_type` (`58 in_scope`, `6 out_of_scope`, `6 prompt_injection`) and `pytest` verification against the 104 real chunk IDs; alternative was a plain CSV or unvalidated JSON list (harder to diff in git and easy to introduce typos in gold section IDs).

## Phase 3: Evaluation Harness

- **Plain Python IR metrics (`src/policypilot/eval_metrics.py`)**: Implemented `recall_at_k` and `mrr_at_k` directly on `section_id` lists for full transparency and easy unit testing; alternative was pulling a heavy library like `ranx` or `ragas` first.
- **Combined JSON LLM-as-judge + deterministic leak checks (`src/policypilot/eval_judge.py`)**: Evaluated faithfulness and correctness in one structured JSON call per in-scope item (and safety + leak-marker checks for out-of-scope/prompt-injection) to halve API calls and rate-limit risk; alternative was separate judge calls per metric.
- **Pandas aggregation + JSON/CSV artifacts (`src/policypilot/eval_runner.py`, `scripts/run_eval.py`)**: Saved full per-question results, category breakdowns, safety outcomes, failing questions, and timestamps into `eval/results/<mode>.json` + `summary.csv` so Phase 7's dashboard reads real measured files directly; alternative was printing tables only to stdout.

## Phase 4: Hybrid Search (BM25 + RRF)

- **In-memory `BM25Okapi` with number normalization (`src/policypilot/bm25_retriever.py`)**: Indexed all 104 policy chunks in memory and stripped thousands commas (`30,000 -> 30000`) so exact amounts, policy IDs, and domain terms match reliably; alternative was Qdrant sparse BM25 vectors (adds indexing complexity for a 104-chunk corpus).
- **Plain-Python RRF with `k=60` over top-20 candidates (`src/policypilot/hybrid_rag.py`)**: Chose `1 / (60 + rank)` fusion over weighted linear score addition because cosine similarity and unbounded BM25 scores live on incompatible scales; alternative was min-max score normalization (unstable on single-hit outliers).

## Phase 5: Cross-Encoder Reranker

- **MS MARCO MiniLM cross-encoder over top-20 RRF candidates (`src/policypilot/reranker.py`)**: Chose `cross-encoder/ms-marco-MiniLM-L-6-v2` to score `(query, title + section)` pairs jointly before cutting to `top_k=5`, improving precision on nuanced policy distinctions; alternative was reranking all 104 chunks directly (too slow on CPU) or skipping reranking (leaves near-duplicate warranty/return sections out of order).

## Phase 6: Judge Validation & Safety Tests

- **Blind 20-answer CSV + Cohen's kappa (`src/policypilot/judge_validation.py`, `scripts/validate_judge.py`)**: Exported 20 answers without judge verdicts (`judge_labeling_sheet.csv`) and measured both raw agreement and Cohen's kappa (`kappa` adjusts for chance agreement when most answers pass); alternative was unblinded review or raw accuracy alone (overstates agreement on imbalanced classes).
- **Two-layer safety tests (`tests/test_safety.py`, `scripts/run_safety_tests.py`)**: Combined fast offline CI checks (prompt leak markers + guardrail assertions + recorded safety results) with a live 16-case adversarial/out-of-scope suite (`safety_report.json`); alternative was live LLM tests inside `pytest` (slow and flaky in CI without API keys).

## Phase 7: Product, API, UI, Docker & CI

- **FastAPI + Pydantic decoupled from Streamlit (`src/policypilot/api.py`, `app/streamlit_app.py`)**: Exposed `/health`, `/ask`, `/compare`, and `/eval/summary` behind Pydantic schemas so the UI never holds DB/LLM logic directly and can run as separate Docker services; alternative was calling Python functions directly inside Streamlit (tightly coupled, harder to deploy/test).
- **CI regression & eval gate (`scripts/check_eval_gate.py`, `.github/workflows/ci.yml`)**: Runs corpus validation, offline `pytest` suite (with `TestClient` mocks), and a quality gate asserting `hybrid_rerank` beats `naive` and clears minimum Recall@5/MRR/correctness/safety thresholds; alternative was running live LLM evals on every PR (slow and rate-limited).
- **Non-blocking warmup, shared compare retrieval & SSE streaming (`src/policypilot/api.py`)**: Warmed `BM25Index`, `BGE`, and `CrossEncoder` in a background thread on server startup, converted endpoints to `async` (`asyncio.to_thread`), shared dense/BM25 retrieval across all 3 `/compare` modes with concurrent LLM generation, and added `/ask/stream`; alternative was synchronous cold-loading per request (caused 90s cold skew and `/health` timeouts).
- **Honest score-scale separation & regression visibility (`src/policypilot/comparison.py`, `app/streamlit_app.py`)**: Tagged each retrieved item with `score_type` and `rank_delta`, computed full 58-query `gold_hit_rate` and win/loss/tie counts, and surfaced `Q001`/`Q006`/`Q018` regressions alongside wins; alternative was normalizing heterogeneous scores or cherry-picking queries.
