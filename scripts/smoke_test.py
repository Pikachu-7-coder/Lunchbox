"""Stdlib-only smoke test of the full pipeline (no pytest/API key required).

Run: python scripts/smoke_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline.config import Settings  # noqa: E402
from pipeline.models import Element  # noqa: E402
from pipeline.pipeline import ask, ingest, search  # noqa: E402
from pipeline.schemas import validate_record  # noqa: E402
from pipeline.stages import chunk, clean, embed, normalize, parse  # noqa: E402

TMP = Path(__file__).resolve().parent / "_smoke_work"


def main() -> int:
    settings = Settings(
        project_root=TMP,
        raw_dir=TMP / "raw",
        processed_dir=TMP / "processed",
        db_dir=TMP / "db",
        sqlite_path=TMP / "db" / "smoke.sqlite3",
        parse_backend="builtin",
        embedding_backend="hash",
        chunk_size=200,
        chunk_overlap=20,
    )
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    source = settings.raw_dir / "smoke.md"
    source.write_text(
        "# Smoke Invoice\n\nInvoice Number: S-1\nTotal: 42.00 USD\nEmail: a@example.com\n",
        encoding="utf-8",
    )

    elements, backend = parse.parse_path(source, settings)
    assert backend == "builtin" and elements, "parse failed"
    cleaned, report = clean.clean_elements(elements, settings)
    assert cleaned and report["output"] == len(cleaned), "clean failed"

    records = normalize.normalize(cleaned, settings, "doc-1", str(source))
    assert records, "normalize failed"
    valid, errors = validate_record(records[0].data)
    assert valid, f"validation failed: {errors}"

    chunks = chunk.chunk_elements(cleaned, settings, "doc-1")
    assert chunks, "chunk failed"

    vectors, embed_backend = embed.embed_texts([c.text for c in chunks], settings)
    assert embed_backend == "hash" and len(vectors[0]) == settings.embedding_dim
    assert vectors == embed.embed_texts([c.text for c in chunks], settings)[0], "unstable embeddings"

    result = ingest([source], settings, progress=None)
    assert not result.errors and result.record_count and result.chunk_count, result.errors
    hits = search("smoke invoice", settings)["results"]
    assert hits, "search returned nothing"
    answer = ask("What is the invoice total?", settings)
    assert answer["answer"] and answer["sources"], "ask returned nothing"

    print("PASS: parse -> clean -> normalize -> validate -> chunk -> embed -> store -> search -> ask")
    print(f"  backend={embed_backend}, records={result.record_count}, chunks={result.chunk_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
