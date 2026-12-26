"""Dependency-free normalization and embeddings for offline Lunchbox runs.

These replace the remote text model + embedding endpoint when the local
SmolVLM provider is selected, so the whole Lunchbox flow works with no API
key, no Ollama server and minimal CPU/RAM usage.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Iterable

DEFAULT_KEYS = [
    "title",
    "category",
    "date",
    "entities",
    "key_metrics",
    "action_items",
    "summary",
]


def _clean_lines(text: str) -> list[str]:
    return [line.strip() for line in text.replace("\r", "\n").split("\n") if line.strip()]


def _category_of(text: str, filename: str) -> str:
    haystack = f"{filename} {text}".lower()
    rules = [
        ("Invoice", ("invoice", "gstin", "tax invoice", "bill to", "total amount")),
        ("Receipt", ("receipt", "paid", "payment", "transaction id")),
        ("Report", ("report", "revenue", "quarterly", "growth", "metrics")),
        ("Resume", ("resume", "curriculum vitae", "experience", "skills")),
        ("Handbook", ("handbook", "policy", "guidelines", "employee")),
    ]
    for label, needles in rules:
        if any(word in haystack for word in needles):
            return label
    return "Document"


def _find_date(text: str) -> str:
    match = re.search(
        r"\b(20\d{2}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]20\d{2})\b", text
    )
    if not match:
        return ""
    value = match.group(0).replace("/", "-")
    parts = value.split("-")
    if len(parts) == 3:
        y, m, d = parts
        if len(y) == 4:
            return f"{y}-{int(m):02d}-{int(d):02d}"
        return f"{d}-{int(m):02d}-{y}"
    return value


def _entities(text: str) -> list[str]:
    found: list[str] = []
    patterns = [
        r"[\w.+-]+@[\w-]+\.[\w.-]+",
        r"https?://[^\s]+",
        r"\b(?:\+?\d[\d -]{7,}\d)\b",
    ]
    for pattern in patterns:
        for match in re.findall(pattern, text):
            value = match.strip()
            if value not in found:
                found.append(value)
    return found[:20]


def _metrics(text: str) -> dict[str, str | float]:
    metrics: dict[str, str | float] = {}
    pattern = re.compile(
        r"^\s*([A-Za-z][A-Za-z /&()\-]{1,35}?)\s*[:\-]\s*"
        r"([+-]?\d[\d,]*(?:\.\d+)?\s*(?:%|percent|usd|million|billion|kg|km|rs\.?)?)\s*$",
        re.IGNORECASE,
    )
    for line in _clean_lines(text):
        match = pattern.match(line)
        if not match:
            continue
        label = re.sub(r"\s+", " ", match.group(1)).strip().title()
        raw = match.group(2).strip()
        number = re.search(r"[+-]?\d[\d,]*(?:\.\d+)?", raw)
        if number and re.fullmatch(
            r"[+-]?\d[\d,]*(?:\.\d+)?", raw
        ):
            value: str | float = float(number.group(0).replace(",", ""))
        else:
            value = raw
        metrics[label] = value
        if len(metrics) >= 12:
            break
    return metrics


def local_normalize(
    text: str,
    filename: str = "document",
    instruction: str = "",
    schema_keys: Iterable[str] | str | None = None,
) -> dict:
    """Turn raw text (e.g. SmolVLM OCR output) into a normalized record."""
    lines = _clean_lines(text)
    stripped = text.strip()
    parsed_json = None
    if stripped.startswith(("{", "[")):
        try:
            import json

            parsed_json = json.loads(stripped)
        except (ValueError, TypeError):
            pass

    if isinstance(parsed_json, dict):
        title = str(
            parsed_json.get("project")
            or parsed_json.get("title")
            or parsed_json.get("name")
            or parsed_json.get("invoice_number")
            or _stem(filename)
        )[:120]
    elif lines:
        title = lines[0][:120]
    else:
        title = _stem(filename)
    summary = " ".join(lines)[:300] if lines else ""
    result: dict = {
        "title": title,
        "category": _category_of(text, filename),
        "date": _find_date(text),
        "entities": _entities(text),
        "key_metrics": _metrics(text),
        "action_items": [
            line.lstrip("-*• ").strip()
            for line in lines
            if re.match(r"^\s*(?:[-*•]\s+|todo\s*:|action\s*:)", line, re.I)
        ][:10],
        "summary": summary,
        "source_file": filename,
        "engine": "smolvlm-local-rules",
    }
    if instruction:
        result["extraction_hint"] = instruction[:200]

    if schema_keys is not None:
        if isinstance(schema_keys, str):
            keys = [key.strip() for key in schema_keys.split(",") if key.strip()]
        else:
            keys = [str(key).strip() for key in schema_keys if str(key).strip()]
        ordered = {key: result.get(key, "" if key not in result else result[key]) for key in keys}
        for key, value in result.items():
            if key not in ordered:
                ordered[key] = value
        return ordered
    return result


def _stem(filename: str) -> str:
    """Small helper avoiding a pathlib import in the hot path."""
    base = filename.replace("\\", "/").rsplit("/", 1)[-1]
    return base.rsplit(".", 1)[0] if "." in base else base


def hash_embed(text: str, dim: int = 256) -> list[float]:
    """Stable, dependency-free embedding (hashed bag of words)."""
    vector = [0.0] * dim
    tokens = re.findall(r"[\w]+", text.lower())
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "big") % dim
        vector[index] += 1.0 if digest[4] & 1 else -1.0
    norm = math.sqrt(sum(value * value for value in vector))
    if norm:
        vector = [value / norm for value in vector]
    return vector


__all__ = ["local_normalize", "hash_embed", "DEFAULT_KEYS"]
