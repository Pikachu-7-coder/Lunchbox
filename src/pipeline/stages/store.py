"""Stage 5 / Phase 4-5 — Persist records + vectors and retrieve by meaning.

Two interchangeable backends:
* SQLite (default, zero setup): vectors stored as JSON, cosine computed in Python.
* PostgreSQL + pgvector: vectors stored in a ``vector`` column, cosine server-side.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import Settings
from ..models import Chunk, NormalizedRecord
from ..utils import cosine_similarity, now_iso


def get_store(settings: Settings) -> "BaseStore":
    if settings.database_backend == "postgres":
        return PgVectorStore(settings)
    return SQLiteStore(settings)


class BaseStore:
    def init(self) -> None:
        raise NotImplementedError

    def upsert_document(self, doc_id: str, source_file: str, source_type: str = "",
                        metadata: dict[str, Any] | None = None) -> None:
        raise NotImplementedError

    def insert_records(self, records: list[NormalizedRecord]) -> int:
        raise NotImplementedError

    def insert_chunks(self, chunks: list[Chunk]) -> int:
        raise NotImplementedError

    def search(self, query_vector: list[float], top_k: int = 4,
               source_file: str | None = None) -> list[dict[str, Any]]:
        raise NotImplementedError

    def stats(self) -> dict[str, Any]:
        raise NotImplementedError

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# SQLite backend
# ---------------------------------------------------------------------------
class SQLiteStore(BaseStore):
    def __init__(self, settings: Settings) -> None:
        self.path: Path = settings.sqlite_path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        import sqlite3

        self.connection = sqlite3.connect(str(self.path))
        self.connection.row_factory = sqlite3.Row
        self.init()

    def init(self) -> None:
        with self.connection:
            self.connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    source_file TEXT NOT NULL,
                    source_type TEXT,
                    metadata TEXT,
                    created_at TEXT
                );
                CREATE TABLE IF NOT EXISTS records (
                    record_id TEXT PRIMARY KEY,
                    doc_id TEXT,
                    source_file TEXT,
                    data TEXT,
                    provenance TEXT,
                    confidence REAL,
                    created_at TEXT
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT,
                    source_file TEXT,
                    title TEXT,
                    text TEXT,
                    metadata TEXT,
                    embedding TEXT,
                    created_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_records_doc ON records(doc_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_file);
                """
            )

    def upsert_document(self, doc_id: str, source_file: str, source_type: str = "",
                        metadata: dict[str, Any] | None = None) -> None:
        with self.connection:
            self.connection.execute(
                """INSERT INTO documents (doc_id, source_file, source_type, metadata, created_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(doc_id) DO UPDATE SET
                       source_file=excluded.source_file,
                       source_type=excluded.source_type,
                       metadata=excluded.metadata""",
                (doc_id, source_file, source_type, json.dumps(metadata or {}), now_iso()),
            )

    def insert_records(self, records: list[NormalizedRecord]) -> int:
        with self.connection:
            for record in records:
                self.connection.execute(
                    """INSERT INTO records
                       (record_id, doc_id, source_file, data, provenance, confidence, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(record_id) DO UPDATE SET
                           data=excluded.data, provenance=excluded.provenance,
                           confidence=excluded.confidence""",
                    (
                        record.record_id, record.doc_id, record.source_file,
                        json.dumps(record.data, default=str),
                        json.dumps(record.provenance, default=str),
                        record.confidence, now_iso(),
                    ),
                )
        return len(records)

    def insert_chunks(self, chunks: list[Chunk]) -> int:
        with self.connection:
            for chunk in chunks:
                self.connection.execute(
                    """INSERT INTO chunks
                       (chunk_id, doc_id, source_file, title, text, metadata, embedding, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(chunk_id) DO UPDATE SET
                           text=excluded.text, metadata=excluded.metadata,
                           embedding=excluded.embedding""",
                    (
                        chunk.chunk_id, chunk.doc_id, chunk.source_file, chunk.title,
                        chunk.text, json.dumps(chunk.metadata, default=str),
                        json.dumps(chunk.embedding or [], default=str), now_iso(),
                    ),
                )
        return len(chunks)

    def search(self, query_vector: list[float], top_k: int = 4,
               source_file: str | None = None) -> list[dict[str, Any]]:
        if source_file:
            rows = self.connection.execute(
                "SELECT * FROM chunks WHERE source_file = ?", (source_file,)
            ).fetchall()
        else:
            rows = self.connection.execute("SELECT * FROM chunks").fetchall()

        scored = []
        for row in rows:
            try:
                vector = json.loads(row["embedding"] or "[]")
            except (json.JSONDecodeError, TypeError):
                vector = []
            scored.append({
                "chunk_id": row["chunk_id"],
                "doc_id": row["doc_id"],
                "source_file": row["source_file"],
                "title": row["title"],
                "text": row["text"],
                "metadata": json.loads(row["metadata"] or "{}"),
                "similarity": cosine_similarity(query_vector, vector),
            })
        scored.sort(key=lambda item: item["similarity"], reverse=True)
        return scored[:top_k]

    def stats(self) -> dict[str, Any]:
        counts = {}
        for table in ("documents", "records", "chunks"):
            counts[table] = self.connection.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]
        counts["database"] = str(self.path)
        counts["backend"] = "sqlite"
        return counts

    def close(self) -> None:
        self.connection.close()


# ---------------------------------------------------------------------------
# PostgreSQL + pgvector backend
# ---------------------------------------------------------------------------
class PgVectorStore(BaseStore):
    def __init__(self, settings: Settings) -> None:
        if not settings.postgres_dsn:
            raise ValueError("PIPELINE_POSTGRES_DSN is required for the postgres backend")
        try:
            import psycopg  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install pgvector backend: pip install 'psycopg[binary]'") from exc
        self.connection = psycopg.connect(settings.postgres_dsn)
        self.init()

    def init(self) -> None:
        with self.connection, self.connection.cursor() as cursor:
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    source_file TEXT NOT NULL,
                    source_type TEXT,
                    metadata JSONB,
                    created_at TIMESTAMPTZ
                );
                CREATE TABLE IF NOT EXISTS records (
                    record_id TEXT PRIMARY KEY,
                    doc_id TEXT,
                    source_file TEXT,
                    data JSONB,
                    provenance JSONB,
                    confidence REAL,
                    created_at TIMESTAMPTZ
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT,
                    source_file TEXT,
                    title TEXT,
                    text TEXT,
                    metadata JSONB,
                    embedding vector,
                    created_at TIMESTAMPTZ
                );
                CREATE INDEX IF NOT EXISTS idx_records_doc ON records(doc_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_file);
                """
            )

    @staticmethod
    def _vector_literal(vector: list[float]) -> str:
        return "[" + ",".join(f"{float(value):.8g}" for value in vector) + "]"

    def upsert_document(self, doc_id: str, source_file: str, source_type: str = "",
                        metadata: dict[str, Any] | None = None) -> None:
        with self.connection, self.connection.cursor() as cursor:
            cursor.execute(
                """INSERT INTO documents (doc_id, source_file, source_type, metadata, created_at)
                   VALUES (%s, %s, %s, %s, NOW())
                   ON CONFLICT(doc_id) DO UPDATE SET
                       source_file=EXCLUDED.source_file, source_type=EXCLUDED.source_type,
                       metadata=EXCLUDED.metadata""",
                (doc_id, source_file, source_type, json.dumps(metadata or {})),
            )

    def insert_records(self, records: list[NormalizedRecord]) -> int:
        with self.connection, self.connection.cursor() as cursor:
            for record in records:
                cursor.execute(
                    """INSERT INTO records
                       (record_id, doc_id, source_file, data, provenance, confidence, created_at)
                       VALUES (%s, %s, %s, %s, %s, %s, NOW())
                       ON CONFLICT(record_id) DO UPDATE SET
                           data=EXCLUDED.data, provenance=EXCLUDED.provenance,
                           confidence=EXCLUDED.confidence""",
                    (
                        record.record_id, record.doc_id, record.source_file,
                        json.dumps(record.data, default=str),
                        json.dumps(record.provenance, default=str),
                        record.confidence,
                    ),
                )
        return len(records)

    def insert_chunks(self, chunks: list[Chunk]) -> int:
        with self.connection, self.connection.cursor() as cursor:
            for chunk in chunks:
                cursor.execute(
                    """INSERT INTO chunks
                       (chunk_id, doc_id, source_file, title, text, metadata, embedding, created_at)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, NOW())
                       ON CONFLICT(chunk_id) DO UPDATE SET
                           text=EXCLUDED.text, metadata=EXCLUDED.metadata,
                           embedding=EXCLUDED.embedding""",
                    (
                        chunk.chunk_id, chunk.doc_id, chunk.source_file, chunk.title,
                        chunk.text, json.dumps(chunk.metadata, default=str),
                        self._vector_literal(chunk.embedding or []),
                    ),
                )
        return len(chunks)

    def search(self, query_vector: list[float], top_k: int = 4,
               source_file: str | None = None) -> list[dict[str, Any]]:
        vector = self._vector_literal(query_vector)
        sql = (
            "SELECT chunk_id, doc_id, source_file, title, text, metadata, "
            "1 - (embedding <=> %s::vector) AS similarity FROM chunks"
        )
        params: list[Any] = [vector]
        if source_file:
            sql += " WHERE source_file = %s"
            params.append(source_file)
        sql += " ORDER BY embedding <=> %s::vector LIMIT %s"
        params.extend([vector, top_k])

        with self.connection.cursor() as cursor:
            cursor.execute(sql, params)
            rows = cursor.fetchall()
        results = []
        for row in rows:
            chunk_id, doc_id, source, title, text, metadata, similarity = row
            results.append({
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "source_file": source,
                "title": title,
                "text": text,
                "metadata": metadata if isinstance(metadata, dict) else json.loads(metadata or "{}"),
                "similarity": float(similarity),
            })
        return results

    def stats(self) -> dict[str, Any]:
        with self.connection.cursor() as cursor:
            counts = {}
            for table in ("documents", "records", "chunks"):
                cursor.execute(f"SELECT COUNT(*) FROM {table}")
                counts[table] = cursor.fetchone()[0]
        counts["backend"] = "postgres+pgvector"
        return counts

    def close(self) -> None:
        self.connection.close()
