"""Minimal JSON HTTP client using only the standard library."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any


def post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout: int = 60,
    retries: int = 3,
) -> dict[str, Any]:
    """POST JSON with retry/backoff for 429 and transient 5xx responses."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read().decode("utf-8", errors="replace")
            result = json.loads(raw)
            if not isinstance(result, dict):
                raise ValueError("API returned a non-object JSON response")
            return result
        except urllib.error.HTTPError as exc:
            retryable = exc.code == 429 or 500 <= exc.code < 600
            if not retryable or attempt == retries:
                raise
            try:
                delay = float(exc.headers.get("Retry-After", 2 ** (attempt + 1)))
            except (TypeError, ValueError):
                delay = float(2 ** (attempt + 1))
            time.sleep(min(delay, 30))
    raise RuntimeError("Unreachable")


def describe_http_error(exc: Exception) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
        except Exception:
            detail = ""
        return f"HTTP {exc.code}: {detail or exc.reason}"
    return str(exc)
