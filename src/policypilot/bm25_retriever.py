"""In-memory BM25 keyword retriever over Northstar Devices policy sections."""

from collections.abc import Sequence
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
import re
import time

from rank_bm25 import BM25Okapi

from policypilot.chunking import PolicyChunk, load_all_chunks

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Normalize comma-formatted numbers (e.g. 30,000 -> 30000) and tokenize."""
    normalized = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    return TOKEN_RE.findall(normalized)


class BM25Index:
    """BM25Okapi keyword search index built from policy chunks."""

    def __init__(self, chunks: Sequence[PolicyChunk]) -> None:
        self.chunks = list(chunks)
        corpus_tokens = [
            tokenize(f"{c.doc_id} {c.title} {c.section_title} {c.text}")
            for c in self.chunks
        ]
        self._bm25 = BM25Okapi(corpus_tokens) if corpus_tokens else None

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        """Return top-k chunks matching query tokens with positive BM25 scores."""
        if not self.chunks or top_k <= 0 or self._bm25 is None:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(
            ((idx, float(score)) for idx, score in enumerate(scores) if score > 0.0),
            key=lambda pair: pair[1],
            reverse=True,
        )[:top_k]

        return [
            {
                **asdict(self.chunks[idx]),
                "score": score,
                "score_type": "bm25",
                "bm25_rank": rank,
            }
            for rank, (idx, score) in enumerate(ranked, start=1)
        ]


@lru_cache(maxsize=1)
def get_bm25_index(policy_dir: Path | None = None) -> BM25Index:
    """Build and cache the BM25 index across all policy chunks."""
    return BM25Index(load_all_chunks(policy_dir))


def is_bm25_loaded() -> bool:
    """Return True if the BM25 index is cached in memory."""
    return get_bm25_index.cache_info().currsize > 0


def search_bm25_timed(query: str, top_k: int = 20) -> tuple[list[dict], int]:
    """Search policy sections with BM25 and return (hits, bm25_ms)."""
    t0 = time.perf_counter()
    hits = get_bm25_index().search(query, top_k=top_k)
    return hits, int((time.perf_counter() - t0) * 1000)


def search_bm25(query: str, top_k: int = 20) -> list[dict]:
    """Search policy sections with BM25 keyword matching."""
    return get_bm25_index().search(query, top_k=top_k)
