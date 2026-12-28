"""Section-based Markdown chunker for Northstar Devices policy documents."""

from dataclasses import dataclass
from pathlib import Path
import re

from policypilot.config import settings

SECTION_HEADING_RE = re.compile(r"^## \[(NS-POL-\d{3}\.\d+)\] (.+)$")
REQUIRED_FIELDS = ("doc_id", "title", "category")


@dataclass(frozen=True)
class PolicyChunk:
    """One policy section together with its document metadata."""

    doc_id: str
    section_id: str
    title: str
    category: str
    section_title: str
    text: str


def parse_front_matter(raw_text: str) -> tuple[dict[str, str], str]:
    """Extract YAML-style front matter and return (metadata, body)."""
    parts = raw_text.split("---")
    if len(parts) < 3 or parts[0].strip():
        raise ValueError("Missing or malformed front matter block.")

    meta: dict[str, str] = {}
    for line in parts[1].strip().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip().strip('"')

    body = "---".join(parts[2:])
    return meta, body


def parse_policy_file(path: Path) -> list[PolicyChunk]:
    """Split a single Markdown policy file into one PolicyChunk per section."""
    raw_text = path.read_text(encoding="utf-8")
    meta, body = parse_front_matter(raw_text)

    missing = [field for field in REQUIRED_FIELDS if not meta.get(field)]
    if missing:
        raise ValueError(f"{path.name}: missing required front matter fields: {missing}")

    chunks: list[PolicyChunk] = []
    current_id: str | None = None
    current_title: str | None = None
    buffer: list[str] = []

    def flush_section() -> None:
        if current_id is None or current_title is None:
            return
        section_text = "\n".join(buffer).strip()
        if not section_text:
            return
        chunks.append(
            PolicyChunk(
                doc_id=meta["doc_id"],
                section_id=current_id,
                title=meta["title"],
                category=meta["category"],
                section_title=current_title,
                text=section_text,
            )
        )

    for line in body.splitlines():
        match = SECTION_HEADING_RE.match(line)
        if match:
            flush_section()
            current_id = match.group(1)
            current_title = match.group(2).strip()
            buffer = [line]
        elif current_id is not None:
            buffer.append(line)

    flush_section()
    return chunks


def load_all_chunks(policy_dir: Path | None = None) -> list[PolicyChunk]:
    """Load and chunk every policy Markdown file in sorted order."""
    directory = policy_dir or settings.policy_dir
    if not directory.exists():
        raise FileNotFoundError(f"Policy directory not found: {directory}")

    all_chunks: list[PolicyChunk] = []
    for path in sorted(directory.glob("*.md")):
        all_chunks.extend(parse_policy_file(path))
    return all_chunks
