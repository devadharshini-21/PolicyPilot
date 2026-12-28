"""Qdrant vector store and BGE embedding helpers for PolicyPilot."""

from collections.abc import Sequence
from dataclasses import asdict
from functools import lru_cache
import time
from typing import TYPE_CHECKING
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from policypilot.chunking import PolicyChunk
from policypilot.config import settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=1)
def get_embedder() -> "SentenceTransformer":
    """Load and cache the sentence-transformer embedding model."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.embedding_model)


def is_embedder_loaded() -> bool:
    """Return True if the embedding model is already loaded in memory."""
    return get_embedder.cache_info().currsize > 0


@lru_cache(maxsize=4)
def _cached_qdrant_client(url: str, api_key: str | None, timeout: int) -> QdrantClient:
    return QdrantClient(url=url, api_key=api_key, timeout=timeout)


def get_qdrant_client(timeout: int | None = None) -> QdrantClient:
    """Return a cached Qdrant client for the configured URL and optional API key."""
    eff_timeout = timeout if timeout is not None else settings.qdrant_timeout_s
    return _cached_qdrant_client(settings.qdrant_url, settings.qdrant_api_key, eff_timeout)


def section_to_uuid(section_id: str) -> str:
    """Map a stable section_id (e.g. NS-POL-003.4) to a deterministic UUID."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, section_id))


def ensure_collection(client: QdrantClient, recreate: bool = False) -> None:
    """Ensure the Qdrant collection exists with cosine distance and 384 dims."""
    exists = client.collection_exists(settings.qdrant_collection)
    if recreate and exists:
        client.delete_collection(settings.qdrant_collection)
        exists = False

    if not exists:
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(
                size=settings.embedding_dim,
                distance=Distance.COSINE,
            ),
        )


def collection_count(client: QdrantClient | None = None, timeout: int | None = None) -> int:
    """Return the number of indexed points in the collection (0 if missing)."""
    qdrant = client or get_qdrant_client(timeout=timeout)
    if not qdrant.collection_exists(settings.qdrant_collection):
        return 0
    return qdrant.count(collection_name=settings.qdrant_collection).count


def index_chunks(chunks: Sequence[PolicyChunk], recreate: bool = False) -> int:
    """Embed policy chunks and upsert them into Qdrant."""
    if not chunks:
        return 0

    client = get_qdrant_client()
    ensure_collection(client, recreate=recreate)

    embedder = get_embedder()
    vectors = embedder.encode(
        [chunk.text for chunk in chunks],
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    points = [
        PointStruct(
            id=section_to_uuid(chunk.section_id),
            vector=vector.tolist(),
            payload=asdict(chunk),
        )
        for chunk, vector in zip(chunks, vectors)
    ]
    client.upsert(collection_name=settings.qdrant_collection, points=points)
    return len(points)


def embed_query(query: str) -> tuple[list[float], int]:
    """Encode a query string and return (vector_list, embed_ms)."""
    t0 = time.perf_counter()
    embedder = get_embedder()
    vector = embedder.encode(
        query,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    embed_ms = int((time.perf_counter() - t0) * 1000)
    return vector.tolist(), embed_ms


def search_chunks_timed(
    query: str,
    top_k: int | None = None,
    query_vector: list[float] | None = None,
) -> tuple[list[dict], dict[str, int]]:
    """Run dense vector search and return (results, {'embed_ms', 'qdrant_ms'})."""
    limit = top_k if top_k is not None else settings.top_k
    client = get_qdrant_client()

    if query_vector is None:
        query_vector, embed_ms = embed_query(query)
    else:
        embed_ms = 0

    t_q = time.perf_counter()
    try:
        response = client.query_points(
            collection_name=settings.qdrant_collection,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )
    except Exception as exc:
        if "not found" in str(exc).lower() or not client.collection_exists(settings.qdrant_collection):
            raise RuntimeError(
                f"Qdrant collection '{settings.qdrant_collection}' does not exist. "
                "Run ingestion first (python scripts/ask.py --ingest)."
            ) from exc
        raise
    qdrant_ms = int((time.perf_counter() - t_q) * 1000)

    results = []
    for rank, point in enumerate(response.points, start=1):
        results.append(
            {
                **(point.payload or {}),
                "score": float(point.score),
                "score_type": "cosine_similarity",
                "dense_rank": rank,
            }
        )
    return results, {"embed_ms": embed_ms, "qdrant_ms": qdrant_ms}


def search_chunks(query: str, top_k: int | None = None) -> list[dict]:
    """Run dense vector search against Qdrant and return scored chunk dicts."""
    results, _ = search_chunks_timed(query, top_k=top_k)
    return results
