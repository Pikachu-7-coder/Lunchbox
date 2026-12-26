"""Target normalization schema and validation helpers."""

from __future__ import annotations

from typing import Any

TARGET_SCHEMA: dict[str, Any] = {
    "name": "generic_document",
    "version": "0.1.0",
    "type": "object",
    "required": ["title", "record_type", "fields"],
    "properties": {
        "title": {"type": "string"},
        "record_type": {"type": "string", "enum": ["document", "table_row", "message", "record"]},
        "summary": {"type": "string"},
        "fields": {"type": "object"},
        "entities": {
            "type": "object",
            "properties": {
                "emails": {"type": "array", "items": {"type": "string"}},
                "urls": {"type": "array", "items": {"type": "string"}},
                "dates": {"type": "array", "items": {"type": "string"}},
                "amounts": {"type": "array", "items": {"type": "string"}},
            },
        },
        "source": {"type": "object"},
    },
}


def validate_record(data: dict[str, Any], schema: dict[str, Any] | None = None) -> tuple[bool, list[str]]:
    """Validate a normalized record with jsonschema when available.

    Falls back to a small built-in validator covering the fields we emit, so
    validation never blocks the pipeline due to a missing dependency.
    """
    schema = schema or TARGET_SCHEMA
    try:
        import jsonschema  # type: ignore

        validator = jsonschema.Draft7Validator(schema)
        errors = sorted(validator.iter_errors(data), key=lambda error: list(error.path))
        return (not errors, [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errors])
    except ImportError:
        return _validate_builtin(data, schema)


def _validate_builtin(data: dict[str, Any], schema: dict[str, Any]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    for key in schema.get("required", []):
        if key not in data:
            errors.append(f"{key}: required field missing")

    for key, rule in schema.get("properties", {}).items():
        if key not in data:
            continue
        expected = rule.get("type")
        value = data[key]
        if expected == "string" and not isinstance(value, str):
            errors.append(f"{key}: expected string, got {type(value).__name__}")
        elif expected == "object" and not isinstance(value, dict):
            errors.append(f"{key}: expected object, got {type(value).__name__}")
        elif expected == "array" and not isinstance(value, list):
            errors.append(f"{key}: expected array, got {type(value).__name__}")
        choices = rule.get("enum")
        if choices and value not in choices:
            errors.append(f"{key}: expected one of {choices}, got {value!r}")
    return (not errors, errors)
