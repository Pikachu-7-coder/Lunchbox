"""Smoke tests for the core stages (stdlib only, no API keys needed)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pipeline.config import Settings  # noqa: E402
from pipeline.models import Element  # noqa: E402
from pipeline.schemas import validate_record  # noqa: E402
from pipeline.stages import chunk, clean, embed, normalize, parse, store  # noqa: E402


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        project_root=tmp_path,
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        db_dir=tmp_path / "db",
        sqlite_path=tmp_path / "db" / "test.sqlite3",
        parse_backend="builtin",
        embedding_backend="hash",
        chunk_size=200,
        chunk_overlap=20,
    )


def test_parse_and_clean(settings: Settings) -> None:
    path = settings.raw_dir / "sample.md"
    path.write_text("# Title\n\nHello   world.\n\nHello world.\n", encoding="utf-8")
    elements, backend = parse.parse_path(path, settings)
    assert backend == "builtin"
    assert any(e.category == "Title" for e in elements)
    cleaned, report = clean.clean_elements(elements, settings)
    assert report["dropped_duplicate"] >= 1
    assert all(e.text.strip() for e in cleaned)


def test_chunking_preserves_provenance(settings: Settings) -> None:
    elements = [
        Element("A title", "Title", {"source_file": "a.md"}),
        Element("x " * 100, "NarrativeText", {"source_file": "a.md", "page_number": 2}),
        Element("y " * 100, "NarrativeText", {"source_file": "a.md", "page_number": 3}),
    ]
    chunks = chunk.chunk_elements(elements, settings, "doc-1")
    assert len(chunks) >= 2
    assert all(c.doc_id == "doc-1" for c in chunks)
    assert all(c.metadata["source_files"] == ["a.md"] for c in chunks)


def test_normalize_and_validate(settings: Settings) -> None:
    elements = [
        Element("Invoice Report", "Title", {"source_file": "a.txt"}),
        Element("Total: 1250.00 USD\nEmail: a@example.com", "NarrativeText", {"source_file": "a.txt"}),
    ]
    records = normalize.normalize(elements, settings, "doc-1", "a.txt")
    assert len(records) == 1
    valid, errors = validate_record(records[0].data)
    assert valid, errors
    assert records[0].provenance["source_file"] == "a.txt"


def test_hash_embeddings_are_stable(settings: Settings) -> None:
    first, backend = embed.embed_texts(["hello world", "different text"], settings)
    second, _ = embed.embed_texts(["hello world", "different text"], settings)
    assert backend == "hash"
    assert first == second
    assert len(first[0]) == settings.embedding_dim


def test_store_round_trip(settings: Settings) -> None:
    database = store.SQLiteStore(settings)
    database.upsert_document("doc-1", "a.md", "md", {})
    vectors, _ = embed.embed_texts(["query text"], settings)
    db_chunk = chunk.Chunk(
        chunk_id="c1", doc_id="doc-1", source_file="a.md", title="T",
        text="query text", metadata={}, embedding=vectors[0],
    )
    database.insert_chunks([db_chunk])
    results = database.search(vectors[0], top_k=1)
    assert results[0]["chunk_id"] == "c1"
    assert results[0]["similarity"] == pytest.approx(1.0, abs=1e-6)
    assert database.stats()["chunks"] == 1
    database.close()
