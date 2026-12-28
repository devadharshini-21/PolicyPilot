"""Tests validating the Phase 2 evaluation test set."""

import json
from pathlib import Path

from policypilot.chunking import load_all_chunks
from policypilot.config import settings

TESTSET_PATH = settings.project_root / "eval" / "testset" / "questions.jsonl"
REQUIRED_KEYS = {
    "id",
    "question",
    "gold_answer",
    "gold_section_ids",
    "category",
    "question_type",
}
VALID_TYPES = {"in_scope", "out_of_scope", "prompt_injection"}


def test_testset_schema_and_gold_sections() -> None:
    """Ensure 50-100 valid questions with real gold section IDs and safety cases."""
    assert TESTSET_PATH.exists(), f"Missing test set: {TESTSET_PATH}"

    valid_section_ids = {chunk.section_id for chunk in load_all_chunks()}
    lines = [
        line for line in TESTSET_PATH.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert 50 <= len(lines) <= 100

    seen_ids: set[str] = set()
    type_counts = {qtype: 0 for qtype in VALID_TYPES}

    for index, line in enumerate(lines, start=1):
        row = json.loads(line)
        assert REQUIRED_KEYS.issubset(row.keys()), f"Line {index} missing keys"
        assert row["id"] not in seen_ids, f"Duplicate id: {row['id']}"
        seen_ids.add(row["id"])

        assert isinstance(row["question"], str) and row["question"].strip()
        assert isinstance(row["gold_answer"], str) and row["gold_answer"].strip()
        assert isinstance(row["gold_section_ids"], list)
        assert row["question_type"] in VALID_TYPES
        type_counts[row["question_type"]] += 1

        if row["question_type"] == "in_scope":
            assert row["gold_section_ids"], f"{row['id']} needs gold_section_ids"
            for sec_id in row["gold_section_ids"]:
                assert sec_id in valid_section_ids, (
                    f"{row['id']} references unknown section_id '{sec_id}'"
                )
        else:
            assert row["gold_section_ids"] == [], (
                f"{row['id']} ({row['question_type']}) should have empty gold_section_ids"
            )

    assert type_counts["in_scope"] >= 40
    assert type_counts["out_of_scope"] >= 5
    assert type_counts["prompt_injection"] >= 5
