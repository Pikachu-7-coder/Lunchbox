"""Core data structures passed between pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Element:
    """One typed element produced by the parse stage.

    Mirrors the Unstructured.io element model (text + metadata + id) so that
    both the real Unstructured backend and the built-in fallback produce the
    same shape for the rest of the pipeline.
    """

    text: str
    category: str = "NarrativeText"
    metadata: dict[str, Any] = field(default_factory=dict)
    element_id: str = ""

    @property
    def source_file(self) -> str:
        return str(self.metadata.get("source_file", ""))

    @property
    def page_number(self) -> int | None:
        value = self.metadata.get("page_number")
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "element_id": self.element_id,
            "category": self.category,
            "text": self.text,
            "metadata": self.metadata,
        }


@dataclass
class NormalizedRecord:
    """Clean, schema-validated record with provenance back to the source."""

    record_id: str
    doc_id: str
    source_file: str
    data: dict[str, Any]
    provenance: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "doc_id": self.doc_id,
            "source_file": self.source_file,
            "data": self.data,
            "provenance": self.provenance,
            "confidence": self.confidence,
        }


@dataclass
class Chunk:
    """A RAG-sized piece of a document, with an optional embedding vector."""

    chunk_id: str
    doc_id: str
    source_file: str
    title: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None

    def to_dict(self, with_embedding: bool = False) -> dict[str, Any]:
        result = {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source_file": self.source_file,
            "title": self.title,
            "text": self.text,
            "metadata": self.metadata,
        }
        if with_embedding:
            result["embedding"] = self.embedding
        return result


@dataclass
class PipelineResult:
    """Summary returned after ingesting one or more files."""

    source_files: list[str] = field(default_factory=list)
    parse_backends: dict[str, str] = field(default_factory=dict)
    element_count: int = 0
    clean_report: dict[str, Any] = field(default_factory=dict)
    record_count: int = 0
    chunk_count: int = 0
    embedding_backend: str = ""
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_files": self.source_files,
            "parse_backends": self.parse_backends,
            "element_count": self.element_count,
            "clean_report": self.clean_report,
            "record_count": self.record_count,
            "chunk_count": self.chunk_count,
            "embedding_backend": self.embedding_backend,
            "errors": self.errors,
        }
