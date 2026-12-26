"""Pipeline orchestrator tying all stages together."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .ai.llm import answer_question
from .ai.rerank import rerank
from .config import Settings, get_settings
from .models import PipelineResult
from .stages import chunk, clean, embed, normalize, parse, store
from .utils import stable_id, write_json

ProgressCallback = Callable[[str], None]


def _say(callback: ProgressCallback | None, message: str) -> None:
    if callback:
        callback(message)


def ingest(
    paths: list[Path | str],
    settings: Settings | None = None,
    progress: ProgressCallback | None = None,
) -> PipelineResult:
    """Parse -> clean -> normalize -> chunk -> embed -> store for each input path."""
    settings = settings or get_settings()
    database = store.get_store(settings)
    result = PipelineResult()

    files: list[Path] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_dir():
            files.extend(
                sorted(
                    p for p in path.iterdir()
                    if p.is_file()
                    and not p.name.startswith(".")
                    and p.suffix.lower() in parse.SUPPORTED_SUFFIXES
                )
            )
        elif path.exists():
            files.append(path)
        else:
            result.errors.append(f"Path not found: {path}")

    for path in files:
        _say(progress, f"[parse] {path.name}")
        try:
            elements, backend = parse.parse_path(path, settings)
        except Exception as exc:
            result.errors.append(f"parse {path.name}: {exc}")
            continue

        if not elements:
            result.errors.append(f"parse {path.name}: no elements extracted")
            continue

        result.source_files.append(str(path))
        result.parse_backends[str(path)] = backend
        result.element_count += len(elements)

        cleaned_elements, report = clean.clean_elements(elements, settings)
        result.clean_report = {key: result.clean_report.get(key, 0) + value
                               if isinstance(value, int) else value
                               for key, value in report.items()}

        doc_id = stable_id(str(path))
        _say(progress, f"[normalize] {len(cleaned_elements)} elements")
        records = normalize.normalize(cleaned_elements, settings, doc_id, str(path))
        chunks = chunk.chunk_elements(cleaned_elements, settings, doc_id)

        _say(progress, f"[embed] {len(chunks)} chunks")
        vectors, embed_backend = embed.embed_texts([c.text for c in chunks], settings)
        for piece, vector in zip(chunks, vectors):
            piece.embedding = vector
        result.embedding_backend = embed_backend

        database.upsert_document(
            doc_id, str(path), path.suffix.lower().lstrip("."),
            {"parse_backend": backend, "element_count": len(cleaned_elements)},
        )
        result.record_count += database.insert_records(records)
        result.chunk_count += database.insert_chunks(chunks)

        write_json(
            settings.processed_dir / f"{doc_id}.json",
            {
                "source_file": str(path),
                "parse_backend": backend,
                "clean_report": report,
                "elements": [e.to_dict() for e in cleaned_elements],
                "records": [r.to_dict() for r in records],
                "chunks": [c.to_dict() for c in chunks],
            },
        )
        _say(progress, f"[done] {path.name}: {len(records)} records, {len(chunks)} chunks")

    _say(progress, f"[stored] {result.record_count} records, {result.chunk_count} chunks total")
    return result


def search(
    query: str,
    settings: Settings | None = None,
    top_k: int | None = None,
    source_file: str | None = None,
) -> dict[str, Any]:
    """Vector search followed by Nemotron reranking of the candidate chunks."""
    settings = settings or get_settings()
    database = store.get_store(settings)
    final_k = top_k or settings.retrieval_top_k
    candidate_k = max(final_k, settings.rerank_candidates)
    query_vector, backend = embed.embed_texts([query], settings)
    hits = database.search(query_vector[0], candidate_k, source_file)

    rerank_model = ""
    if settings.has_llm_key and hits:
        try:
            scores = dict(rerank(query, [str(hit.get("text", "")) for hit in hits], settings))
            for index, hit in enumerate(hits):
                hit["rerank_score"] = scores.get(index, 0.0)
            hits.sort(key=lambda hit: hit.get("rerank_score", 0.0), reverse=True)
            rerank_model = settings.rerank_model
        except Exception as exc:
            for hit in hits:
                hit["rerank_score"] = 0.0
            rerank_model = f"unavailable: {exc}"

    return {
        "query": query,
        "embedding_backend": backend,
        "embedding_model": settings.embeddings_model if backend == "api" else backend,
        "rerank_model": rerank_model,
        "results": hits[:final_k],
    }


def ask(
    question: str,
    settings: Settings | None = None,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Retrieval + Q&A. Works extractively until an API key is added."""
    settings = settings or get_settings()
    hits = search(question, settings, top_k)["results"]
    return answer_question(question, hits, settings)
