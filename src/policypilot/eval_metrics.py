"""Pure Python retrieval evaluation metrics for PolicyPilot."""

from collections.abc import Sequence


def recall_at_k(retrieved_ids: Sequence[str], gold_ids: Sequence[str], k: int = 5) -> float:
    """Fraction of unique gold section IDs found in the top-k retrieved IDs."""
    if k <= 0 or not gold_ids:
        return 0.0
    gold_set = set(gold_ids)
    top_k_set = set(retrieved_ids[:k])
    return len(top_k_set & gold_set) / len(gold_set)


def mrr_at_k(retrieved_ids: Sequence[str], gold_ids: Sequence[str], k: int = 5) -> float:
    """Reciprocal rank (1/rank) of the first gold section ID within top-k."""
    if k <= 0 or not gold_ids:
        return 0.0
    gold_set = set(gold_ids)
    for rank, section_id in enumerate(retrieved_ids[:k], start=1):
        if section_id in gold_set:
            return 1.0 / rank
    return 0.0
