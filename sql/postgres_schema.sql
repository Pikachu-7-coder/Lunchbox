-- PostgreSQL + pgvector schema (equivalent to the tables created by the app).
-- Run once:  psql "$PIPELINE_POSTGRES_DSN" -f sql/postgres_schema.sql
CREATE EXTENSION IF NOT EXISTS vector;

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
    embedding vector,          -- unconstrained so hash/local/API dims all work
    created_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_records_doc ON records(doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_file);

-- Example similarity query:
-- SELECT title, source_file, 1 - (embedding <=> '[0.1,0.2,...]'::vector) AS similarity
-- FROM chunks ORDER BY embedding <=> '[0.1,0.2,...]'::vector LIMIT 5;
