"""Stage 4a / Phase 4 — Split clean elements into RAG-sized chunks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import Settings
from ..models import Chunk, Element
from ..utils import stable_id


def chunk_elements(
    elements: list[Element], settings: Settings, doc_id: str
) -> list[Chunk]:
    """Group elements under their title, then pack into chunks of ~chunk_size chars."""
    if not elements:
        return []

    chunks: list[Chunk] = []
    for title, group in _group_by_title(elements):
        buffer: list[Element] = []
        length = 0
        for element in group:
            text_len = len(element.text) + 1
            if buffer and length + text_len > settings.chunk_size:
                chunks.append(_make_chunk(title, buffer, doc_id))
                buffer, length = _overlap(buffer, settings.chunk_overlap)
            buffer.append(element)
            length += text_len
        if buffer:
            chunks.append(_make_chunk(title, buffer, doc_id))
    return chunks


def _group_by_title(elements: list[Element]) -> list[tuple[str, list[Element]]]:
    groups: list[tuple[str, list[Element]]] = []
    current_title = "Document"
    current: list[Element] = []
    for element in elements:
        if element.category == "Title" and current:
            groups.append((current_title, current))
            current = []
            current_title = element.text[:180]
            continue
        if element.category == "Title":
            current_title = element.text[:180]
            continue
        current.append(element)
    if current:
        groups.append((current_title, current))
    return groups


def _overlap(buffer: list[Element], overlap_chars: int) -> tuple[list[Element], int]:
    if overlap_chars <= 0 or not buffer:
        return [], 0
    kept: list[Element] = []
    length = 0
    for element in reversed(buffer):
        if length + len(element.text) > overlap_chars:
            break
        kept.insert(0, element)
        length += len(element.text) + 1
    return kept, length


def _make_chunk(title: str, elements: list[Element], doc_id: str) -> Chunk:
    text = "\n\n".join(e.text for e in elements).strip()
    metadata: dict[str, Any] = {
        "element_ids": [e.element_id for e in elements],
        "categories": sorted({e.category for e in elements}),
        "page_numbers": sorted({e.page_number for e in elements if e.page_number is not None}),
        "source_files": sorted({e.source_file for e in elements if e.source_file}),
        "char_count": len(text),
    }
    for key in ("row", "text_as_html"):
        values = [e.metadata.get(key) for e in elements if e.metadata.get(key) is not None]
        if values:
            metadata[key] = values[:50]
    return Chunk(
        chunk_id=stable_id(doc_id, title, text),
        doc_id=doc_id,
        source_file=elements[0].source_file,
        title=title,
        text=text,
        metadata=metadata,
    )
