"""Stage 3 / Phase 3 — Normalize elements into a consistent, validated schema."""

from __future__ import annotations

import re
from typing import Any

from ..ai.llm import map_to_schema
from ..config import Settings
from ..models import Element, NormalizedRecord
from ..schemas import validate_record
from ..utils import compact_whitespace, stable_id, truncate

KEY_VALUE_RE = re.compile(r"^\s*([A-Za-z][\w ./\-]{0,40})\s*[:=]\s*(.+?)\s*$")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
URL_RE = re.compile(r"https?://[^\s<>\"']+")
DATE_RE = re.compile(
    r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
    r"[A-Z][a-z]{2,8}\s+\d{1,2},?\s+\d{4})\b"
)
AMOUNT_RE = re.compile(r"(?:[$€£¥]\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s?(?:USD|EUR|GBP|INR|JPY)\b)")
NUMBER_UNIT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(kg|kilograms?|g|grams?|cm|centimeters?|mm|m|meters?|in(?:ch(?:es)?)?|\"|lb|pounds?|km|mi)\b", re.I)

UNIT_MAP = {
    "kilogram": "kg", "kilograms": "kg", "kg": "kg",
    "gram": "g", "grams": "g", "g": "g",
    "centimeter": "cm", "centimeters": "cm", "cm": "cm",
    "millimeter": "mm", "mm": "mm",
    "meter": "m", "meters": "m", "m": "m",
    "inch": "in", "inches": "in", "in": "in", '"': "in",
    "pound": "lb", "pounds": "lb", "lb": "lb",
    "kilometer": "km", "km": "km", "mile": "mi", "mi": "mi",
}


def normalize(
    elements: list[Element], settings: Settings, doc_id: str, source_file: str = ""
) -> list[NormalizedRecord]:
    """Turn cleaned elements into validated ``NormalizedRecord`` objects.

    Tabular inputs (CSV/JSONL rows) become one record per row; everything else
    becomes one aggregated document record. Provenance is always attached.
    """
    if not elements:
        return []

    title = _document_title(elements, source_file)
    base_provenance = {
        "source_file": source_file or elements[0].source_file,
        "element_ids": [e.element_id for e in elements[:50]],
        "page_numbers": sorted({e.page_number for e in elements if e.page_number is not None}),
        "categories": sorted({e.category for e in elements}),
    }

    row_elements = [e for e in elements if e.metadata.get("row_data") is not None]
    if row_elements:
        records = [
            _record_from_row(element, title, doc_id, settings, base_provenance)
            for element in row_elements
        ]
    else:
        records = [_record_from_document(elements, title, doc_id, settings, base_provenance)]

    valid_records: list[NormalizedRecord] = []
    for record in records:
        if settings.normalize_with_llm and settings.has_llm_key:
            mapped = map_to_schema(record.data.get("summary", "") + " " + str(record.data.get("fields", "")), settings)
            if mapped:
                record.data = _merge_mapped(record.data, mapped)
                record.confidence = 0.85
                record.provenance["normalizer"] = "rules+llm"
                record.provenance["normalize_model"] = mapped.pop(
                    "_model_used", settings.normalize_model
                )
            else:
                record.provenance["normalizer"] = "rules (llm failed)"
        else:
            record.provenance["normalizer"] = "rules"

        is_valid, errors = validate_record(record.data)
        if not is_valid:
            record.provenance["validation_errors"] = errors
            # Keep the record but make its shape valid for downstream storage.
            record.data = _repair(record.data)
        valid_records.append(record)
    return valid_records


# ---------------------------------------------------------------------------
# Record builders
# ---------------------------------------------------------------------------
def _record_from_row(
    element: Element, title: str, doc_id: str, settings: Settings, provenance: dict[str, Any]
) -> NormalizedRecord:
    raw = element.metadata.get("row_data") or {}
    fields = {str(k).strip(): _coerce(str(v).strip()) for k, v in raw.items() if str(v).strip()}
    all_text = element.text
    record_provenance = dict(provenance)
    record_provenance.update({"row": element.metadata.get("row"), "element_ids": [element.element_id]})
    data = {
        "title": f"{title} — row {element.metadata.get('row', '?')}",
        "record_type": "table_row",
        "summary": truncate(all_text, 300),
        "fields": fields,
        "entities": _entities(all_text),
        "source": {"file": element.source_file, "page": element.page_number, "schema": settings.schema_name},
    }
    return NormalizedRecord(
        record_id=stable_id(doc_id, "row", element.metadata.get("row"), all_text),
        doc_id=doc_id,
        source_file=element.source_file,
        data=data,
        provenance=record_provenance,
        confidence=0.95,
    )


def _record_from_document(
    elements: list[Element], title: str, doc_id: str, settings: Settings, provenance: dict[str, Any]
) -> NormalizedRecord:
    all_text = "\n".join(e.text for e in elements)
    fields: dict[str, Any] = {}
    for element in elements:
        for line in element.text.splitlines():
            match = KEY_VALUE_RE.match(line.strip())
            if match:
                key, value = match.groups()
                fields[compact_whitespace(key).lower()] = _coerce(compact_whitespace(value))

    narrative = [e.text for e in elements if e.category in {"NarrativeText", "ListItem", "Table"}]
    summary = truncate(" ".join(narrative[:8]), 600)
    if not fields:
        fields = {
            "element_count": len(elements),
            "text_length": len(all_text),
            "categories": sorted({e.category for e in elements}),
        }

    data = {
        "title": title,
        "record_type": _record_type(elements),
        "summary": summary,
        "fields": fields,
        "entities": _entities(all_text),
        "source": {
            "file": provenance["source_file"],
            "pages": provenance["page_numbers"],
            "schema": settings.schema_name,
        },
    }
    source_file = provenance["source_file"]
    return NormalizedRecord(
        record_id=stable_id(doc_id, "document", title),
        doc_id=doc_id,
        source_file=str(source_file),
        data=data,
        provenance=provenance,
        confidence=0.9,
    )


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------
def _document_title(elements: list[Element], source_file: str) -> str:
    synthetic_prefixes = ("Document:", "Table:", "JSON:", "JSONL:", "HTML:", "PDF:", "DOCX:")
    for element in elements:
        if (
            element.category == "Title"
            and len(element.text) > 3
            and not element.text.startswith(synthetic_prefixes)
        ):
            return truncate(element.text, 180)
    name = source_file.rsplit("\\", 1)[-1].rsplit("/", 1)[-1]
    return name or "Untitled document"


def _record_type(elements: list[Element]) -> str:
    categories = {e.category for e in elements}
    if "Table" in categories:
        return "document"
    if {"Email", "Message"}.intersection(categories) or any(
        e.metadata.get("sent_from") for e in elements
    ):
        return "message"
    return "document"


def _entities(text: str) -> dict[str, list[str]]:
    return {
        "emails": sorted(set(EMAIL_RE.findall(text))),
        "urls": sorted(set(URL_RE.findall(text))),
        "dates": sorted(set(DATE_RE.findall(text))),
        "amounts": sorted(set(m.group(0) if hasattr(m, "group") else str(m) for m in AMOUNT_RE.findall(text))),
    }


def _coerce(value: str) -> Any:
    value = value.strip()
    if value.lower() in {"true", "yes"}:
        return True
    if value.lower() in {"false", "no"}:
        return False
    if value.lower() in {"null", "none", "n/a", "na", "-"}:
        return None
    if re.fullmatch(r"-?\d+", value):
        return int(value)
    if re.fullmatch(r"-?\d+\.\d+", value):
        return float(value)
    match = NUMBER_UNIT_RE.fullmatch(value)
    if match:
        number, unit = match.groups()
        number_value = float(number) if "." in number else int(number)
        return {"value": number_value, "unit": UNIT_MAP.get(unit.lower(), unit.lower())}
    return value


def _merge_mapped(original: dict[str, Any], mapped: dict[str, Any]) -> dict[str, Any]:
    """Merge model output only where it matches the target schema types."""
    merged = dict(original)
    title = mapped.get("title")
    if isinstance(title, str) and title.strip():
        merged["title"] = title.strip()[:180]

    allowed_types = {"document", "table_row", "message", "record"}
    if mapped.get("record_type") in allowed_types:
        merged["record_type"] = mapped["record_type"]

    summary = mapped.get("summary")
    if isinstance(summary, str) and summary.strip():
        merged["summary"] = summary.strip()

    fields = mapped.get("fields")
    if isinstance(fields, dict) and fields:
        merged["fields"] = {**merged.get("fields", {}), **fields}

    entities = mapped.get("entities")
    if isinstance(entities, dict):
        clean_entities = {}
        for key in ("emails", "urls", "dates", "amounts"):
            values = entities.get(key)
            if isinstance(values, list):
                clean_entities[key] = [str(value) for value in values if value is not None]
        if clean_entities:
            existing = merged.get("entities", {})
            merged["entities"] = {
                **existing,
                **{k: v for k, v in clean_entities.items() if v},
            }

    source = mapped.get("source")
    if isinstance(source, dict) and source:
        merged["source"] = {**merged.get("source", {}), **source}
    return merged


def _repair(data: dict[str, Any]) -> dict[str, Any]:
    repaired = dict(data)
    repaired.setdefault("title", "Untitled")
    repaired.setdefault("record_type", "document")
    if repaired.get("record_type") not in {"document", "table_row", "message", "record"}:
        repaired["record_type"] = "document"
    for key in ("title", "summary"):
        if not isinstance(repaired.get(key), str):
            repaired[key] = str(repaired.get(key, ""))
    for key in ("fields", "entities", "source"):
        if not isinstance(repaired.get(key), dict):
            repaired[key] = {}
    return repaired
