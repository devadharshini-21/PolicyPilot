"""Central configuration for PolicyPilot.

Loads environment variables from `.env` and exposes project paths,
Qdrant connection settings, embedding configuration, and verified LLM models.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import load_dotenv

# Resolve `policypilot/` regardless of the working directory used to run scripts.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for PolicyPilot."""

    project_root: Path = PROJECT_ROOT
    policy_dir: Path = PROJECT_ROOT / "data" / "policies"
    testset_path: Path = PROJECT_ROOT / "eval" / "testset" / "questions.jsonl"
    eval_results_dir: Path = PROJECT_ROOT / "eval" / "results"

    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_api_key: str | None = field(
        default_factory=lambda: os.getenv("QDRANT_API_KEY") or None,
        repr=False,
    )
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "policypilot_policies")
    qdrant_timeout_s: int = int(os.getenv("QDRANT_TIMEOUT_S", "60"))
    api_url: str = os.getenv("POLICYPILOT_API_URL", "http://localhost:8000")
    api_request_timeout_s: float = float(os.getenv("API_REQUEST_TIMEOUT_S", "120"))
    warmup_on_startup: bool = os.getenv("WARMUP_ON_STARTUP", "true").lower() in {
        "1",
        "true",
        "yes",
    }

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k: int = 5
    retrieval_candidates: int = 20
    rerank_candidates: int = 20
    rrf_k: int = 60

    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    groq_fallback_model: str = os.getenv("GROQ_FALLBACK_MODEL", "qwen/qwen3.8-27b")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1024
    llm_timeout_s: float = float(os.getenv("LLM_TIMEOUT_S", "30"))


settings = Settings()
