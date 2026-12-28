"""Phase 0 exit check: validates the policy corpus.

Run from the project root:  python scripts/validate_corpus.py

Checks:
  - at least 15 documents
  - front matter has the required fields
  - doc_id matches the filename prefix and is unique
  - every section heading looks like  ## [DOC_ID.n] Title  with n = 1, 2, 3 ...
  - every NS-POL-xxx reference points to a document that exists
  - manifest.csv matches the files on disk
"""
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POLICY_DIR = ROOT / "data" / "policies"
MANIFEST = ROOT / "data" / "manifest.csv"
REQUIRED = ["doc_id", "title", "category", "version", "effective_date"]
SECTION_RE = re.compile(r"^## \[(NS-POL-\d{3})\.(\d+)\] .+$")
REF_RE = re.compile(r"NS-POL-\d{3}(?!\.\d)")


def parse_front_matter(text):
    parts = text.split("---")
    if len(parts) < 3 or parts[0].strip():
        return None, text
    meta = {}
    for line in parts[1].strip().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip().strip('"')
    return meta, "---".join(parts[2:])


def main():
    errors = []
    files = sorted(POLICY_DIR.glob("*.md"))
    docs = {}

    if len(files) < 15:
        errors.append(f"Only {len(files)} documents found; need at least 15.")

    for path in files:
        meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
        if meta is None:
            errors.append(f"{path.name}: missing front matter")
            continue
        for field in REQUIRED:
            if not meta.get(field):
                errors.append(f"{path.name}: missing front matter field '{field}'")
        doc_id = meta.get("doc_id", "")
        if not path.name.startswith(doc_id + "_"):
            errors.append(f"{path.name}: filename does not start with doc_id '{doc_id}'")
        if doc_id in docs:
            errors.append(f"{path.name}: duplicate doc_id '{doc_id}'")
        docs[doc_id] = (path, body)

        expected = 1
        for line in body.splitlines():
            if line.startswith("## "):
                m = SECTION_RE.match(line)
                if not m:
                    errors.append(f"{path.name}: bad section heading: {line}")
                    continue
                if m.group(1) != doc_id:
                    errors.append(f"{path.name}: section {m.group(1)} does not belong to {doc_id}")
                if int(m.group(2)) != expected:
                    errors.append(f"{path.name}: expected section number {expected}, got {m.group(2)}")
                expected += 1
        if expected == 1:
            errors.append(f"{path.name}: no sections found")

    for doc_id, (path, body) in docs.items():
        for ref in set(REF_RE.findall(body)):
            if ref not in docs:
                errors.append(f"{path.name}: references unknown document {ref}")

    if MANIFEST.exists():
        with open(MANIFEST, newline="", encoding="utf-8") as f:
            listed = {row["filename"] for row in csv.DictReader(f)}
        on_disk = {p.name for p in files}
        for name in sorted(listed - on_disk):
            errors.append(f"manifest lists missing file {name}")
        for name in sorted(on_disk - listed):
            errors.append(f"file {name} is not in the manifest")
    else:
        errors.append("data/manifest.csv not found")

    total_sections = sum(
        1 for _, (_, body) in docs.items() for line in body.splitlines() if line.startswith("## ")
    )
    print(f"Documents: {len(files)} | Sections: {total_sections}")
    if errors:
        print(f"\n{len(errors)} problem(s) found:")
        for e in errors:
            print(" -", e)
        sys.exit(1)
    print("Corpus OK: all checks passed.")


if __name__ == "__main__":
    main()
