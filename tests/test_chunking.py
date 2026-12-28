"""Tests for Phase 1 section-based Markdown chunking."""

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from policypilot.chunking import load_all_chunks


def test_load_all_chunks_count_and_metadata() -> None:
    """Verify all 20 policy files produce exactly 104 unique section chunks."""
    chunks = load_all_chunks()

    assert len(chunks) == 104
    assert len({chunk.doc_id for chunk in chunks}) == 20
    assert len({chunk.section_id for chunk in chunks}) == 104

    for chunk in chunks:
        assert chunk.doc_id.startswith("NS-POL-")
        assert chunk.section_id.startswith(chunk.doc_id + ".")
        assert chunk.title
        assert chunk.category
        assert chunk.section_title
        assert chunk.text.startswith(f"## [{chunk.section_id}]")


def test_damaged_on_arrival_section_present() -> None:
    """Spot-check NS-POL-003.2 metadata and 48-hour reporting rule."""
    chunks = {chunk.section_id: chunk for chunk in load_all_chunks()}
    doa_deadline = chunks["NS-POL-003.2"]

    assert doa_deadline.doc_id == "NS-POL-003"
    assert doa_deadline.category == "returns"
    assert doa_deadline.section_title == "Reporting deadline"
    assert "48 hours" in doa_deadline.text
