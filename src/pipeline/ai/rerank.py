"""Rerank retrieved chunks with Nemotron Rerank (OpenRouter `/rerank`)."""

from __future__ import annotations

from typing import Any

from ..config import Settings
from .http import post_json


def rerank(query: str, documents: list[str], settings: Settings) -> list[tuple[int, float]]:
    """Return ``(index, relevance_score)`` pairs ordered by the rerank model."""
    if not settings.has_llm_key or not documents:
        raise RuntimeError("Rerank requires an API key and documents")

    base_url = settings.llm_base_url.rstrip("/")
    payload = {
        "model": settings.rerank_model,
        "query": query,
        "documents": documents,
    }
    response = post_json(
        f"{base_url}/rerank",
        payload,
        headers={"Authorization": f"Bearer {settings.llm_api_key}"},
        timeout=settings.request_timeout,
        retries=0,
    )
    results: list[dict[str, Any]] = response.get("results", [])
    pairs = [
        (int(item["index"]), float(item["relevance_score"]))
        for item in results
        if "index" in item and "relevance_score" in item
    ]
    return sorted(pairs, key=lambda pair: pair[1], reverse=True)
