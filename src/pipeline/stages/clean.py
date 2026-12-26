"""Stage 2 / Phase 2 — Clean and filter parsed elements."""

from __future__ import annotations

import re
from typing import Any

from ..config import Settings
from ..models import Element
from ..utils import compact_whitespace, text_hash


def clean_elements(elements: list[Element], settings: Settings) -> tuple[list[Element], dict[str, Any]]:
    """Return ``(cleaned_elements, report)``.

    Steps: drop boilerplate categories, clean whitespace, remove duplicates,
    drop very short elements. Provenance metadata is always preserved.
    """
    report: dict[str, Any] = {
        "input": len(elements),
        "dropped_category": 0,
        "dropped_short": 0,
        "dropped_duplicate": 0,
        "dropped_empty": 0,
    }

    cleaning_fn = _unstructured_cleaner()
    seen: set[str] = set()
    cleaned: list[Element] = []

    for element in elements:
        if element.category in settings.drop_categories:
            report["dropped_category"] += 1
            continue

        text = _clean_text(element.text, cleaning_fn)
        if not text:
            report["dropped_empty"] += 1
            continue
        if len(text) < settings.min_element_chars:
            report["dropped_short"] += 1
            continue

        fingerprint = text_hash(text)
        if fingerprint in seen:
            report["dropped_duplicate"] += 1
            continue
        seen.add(fingerprint)

        metadata = dict(element.metadata)
        if "text_as_html" in metadata:
            metadata["text_as_html"] = re.sub(r"\s+", " ", str(metadata["text_as_html"])).strip()
        cleaned.append(Element(text=text, category=element.category, metadata=metadata,
                               element_id=element.element_id))

    report["output"] = len(cleaned)
    report["removed_total"] = report["input"] - report["output"]
    return cleaned, report


def _unstructured_cleaner():
    """Use Unstructured's cleaner when available, else a regex equivalent."""
    try:
        from unstructured.cleaners.core import clean_extra_whitespace
        return clean_extra_whitespace
    except ImportError:
        return None


def _clean_text(text: str, cleaning_fn) -> str:
    """Normalize whitespace but keep line structure for key/value extraction."""
    text = text.replace("\u00a0", " ").replace("\ufeff", "")
    text = re.sub(r"[ \t]+", " ", text)
    lines = [line.strip() for line in text.splitlines()]
    if cleaning_fn is not None:
        cleaned = []
        for line in lines:
            try:
                cleaned.append(compact_whitespace(str(cleaning_fn(line))))
            except Exception:
                cleaned.append(line)
        lines = cleaned
    return "\n".join(line for line in lines if line)


def before_after(elements: list[Element], cleaned: list[Element], limit: int = 10) -> dict[str, Any]:
    """Small before/after comparison for the Phase 2 deliverable."""
    return {
        "before": [e.text[:200] for e in elements[:limit]],
        "after": [e.text[:200] for e in cleaned[:limit]],
    }
