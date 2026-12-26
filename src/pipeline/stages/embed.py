"""Stage 4b / Phase 5 — Convert chunks into meaning vectors.

Backends, in order of preference for ``auto``:
1. ``local`` — sentence-transformers (free, runs on CPU, needs install)
2. ``api`` — any OpenAI-compatible embeddings endpoint (Qwen/OpenRouter)
3. ``hash`` — deterministic feature hashing (zero dependencies, demo fallback)

The backend actually used is returned so every record stays transparent.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Any, Sequence

from ..config import Settings
from ..utils import normalize_vector, tokenize
from ..ai.http import describe_http_error, post_json


def resolve_backend(settings: Settings) -> str:
    requested = settings.embedding_backend
    if requested != "auto":
        return requested
    try:
        import sentence_transformers  # noqa: F401

        return "local"
    except ImportError:
        return "api" if settings.has_llm_key else "hash"


@lru_cache(maxsize=4)
def _local_model(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def embed_texts(texts: Sequence[str], settings: Settings) -> tuple[list[list[float]], str]:
    """Return ``(vectors, backend_name)`` for the given texts."""
    if not texts:
        return [], resolve_backend(settings)

    requested = resolve_backend(settings)
    if requested == "local":
        try:
            model = _local_model(settings.embedding_model)
            encoded = model.encode(
                list(texts), normalize_embeddings=True, show_progress_bar=False
            )
            return [list(map(float, vector)) for vector in encoded], "local"
        except Exception:
            requested = "api" if settings.has_llm_key else "hash"

    if requested == "api" and settings.has_llm_key:
        try:
            vectors = _api_embeddings(list(texts), settings)
            return vectors, "api"
        except Exception as exc:
            detail = describe_http_error(exc).splitlines()[0][:160]
            print(f"[embed] API embeddings unavailable ({detail}); using hash fallback.")

    return [_hash_embedding(str(text), settings.embedding_dim) for text in texts], "hash"


def _api_embeddings(texts: list[str], settings: Settings) -> list[list[float]]:
    base_url = settings.embeddings_base_url.rstrip("/")
    response = post_json(
        f"{base_url}/embeddings",
        {"model": settings.embeddings_model, "input": texts},
        headers={"Authorization": f"Bearer {settings.llm_api_key}"},
        timeout=settings.request_timeout,
        retries=0,
    )
    data = response.get("data")
    if not isinstance(data, list):
        raise ValueError("Embeddings response missing 'data'")
    ordered = sorted(data, key=lambda item: item.get("index", 0))
    return [[float(value) for value in item["embedding"]] for item in ordered]


def _hash_embedding(text: str, dim: int) -> list[float]:
    """Signed feature hashing with token, bigram and character-trigram features."""
    dim = max(8, dim)
    vector = [0.0] * dim
    tokens = tokenize(text)
    features: list[str] = list(tokens)
    features.extend(f"{a}_{b}" for a, b in zip(tokens, tokens[1:]))
    compact = "".join(tokens)
    features.extend(compact[i : i + 3] for i in range(max(0, len(compact) - 2)))

    for feature in features:
        digest = hashlib.sha1(feature.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[index] += sign
    return normalize_vector(vector)


def backend_info(settings: Settings) -> dict[str, Any]:
    backend = resolve_backend(settings)
    return {
        "selected": backend,
        "local_model": settings.embedding_model,
        "api_model": settings.embeddings_model,
        "dim": settings.embedding_dim,
        "has_api_key": settings.has_llm_key,
    }
