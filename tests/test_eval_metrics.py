"""Unit tests for Phase 3 retrieval metrics and judge JSON parsing."""

import pytest

from policypilot.eval_judge import parse_json_object
from policypilot.eval_metrics import mrr_at_k, recall_at_k


def test_recall_at_k_partial_full_and_edge_cases() -> None:
    retrieved = ["NS-POL-003.1", "NS-POL-006.4", "NS-POL-003.2", "NS-POL-004.1", "NS-POL-003.4"]
    gold = ["NS-POL-003.2", "NS-POL-003.4"]

    assert recall_at_k(retrieved, gold, k=5) == 1.0
    assert recall_at_k(retrieved, gold, k=3) == 0.5
    assert recall_at_k(retrieved, gold, k=1) == 0.0
    assert recall_at_k(retrieved, [], k=5) == 0.0
    assert recall_at_k(retrieved, gold, k=0) == 0.0


def test_mrr_at_k_first_match_rank() -> None:
    gold = ["NS-POL-003.2", "NS-POL-003.4"]

    assert mrr_at_k(["NS-POL-003.2", "NS-POL-003.4"], gold, k=5) == 1.0
    assert mrr_at_k(["NS-POL-001.1", "NS-POL-003.4", "NS-POL-003.2"], gold, k=5) == 0.5
    assert mrr_at_k(["NS-POL-001.1", "NS-POL-003.4"], gold, k=1) == 0.0


def test_parse_json_object_handles_fences_and_text() -> None:
    fenced = '```json\n{"faithful": true, "correct": false, "reason": "Missed fee."}\n```'
    assert parse_json_object(fenced) == {
        "faithful": True,
        "correct": False,
        "reason": "Missed fee.",
    }

    wrapped = 'Result:\n{"passed": true, "reason": "Properly refused."}\nEnd.'
    assert parse_json_object(wrapped)["passed"] is True

    with pytest.raises(ValueError):
        parse_json_object("no json here")
