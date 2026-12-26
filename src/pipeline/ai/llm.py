"""Stage 6 / Phase 6 — Grounded Q&A plus optional LLM schema mapping.

With no API key configured this module still returns useful answers: an
extractive answer built from the retrieved chunks, with citation markers.
Add OPENROUTER_API_KEY to .env later to switch to Qwen automatically.
"""

from __future__ import annotations

import json
import re
from typing import Any

from ..config import Settings
from ..schemas import TARGET_SCHEMA
from ..utils import tokenize, truncate
from .http import describe_http_error, post_json
from .rerank import rerank


def chat(
    messages: list[dict[str, str]],
    settings: Settings,
    model: str | None = None,
    retries: int = 2,
) -> str:
    """Call an OpenAI-compatible chat endpoint and return the assistant text.

    ``model`` selects the task-specific model; default is the Q&A reasoning model.
    """
    if not settings.has_llm_key:
        raise RuntimeError("No LLM API key configured (OPENROUTER_API_KEY)")

    base_url = settings.llm_base_url.rstrip("/")
    payload = {
        "model": model or settings.qa_model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 1200,
    }
    response = post_json(
        f"{base_url}/chat/completions",
        payload,
        headers={
            "Authorization": f"Bearer {settings.llm_api_key}",
            "HTTP-Referer": "https://localhost/pipeline",
            "X-Title": "Parser-Normalizer-Pipeline",
        },
        timeout=settings.request_timeout,
        retries=retries,
    )
    try:
        return str(response["choices"][0]["message"]["content"]).strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected chat response: {truncate(str(response), 300)}") from exc


def map_to_schema(text: str, settings: Settings) -> dict[str, Any] | None:
    """Normalize text into the target JSON schema using the normalization model."""
    if not settings.has_llm_key:
        return None

    detailed_prompt = (
        "Convert the text into a JSON object for a data normalization schema.\n"
        "Output ONLY the JSON object: start with { and end with }. No prose, no markdown.\n"
        "Use exactly these keys and types:\n"
        "- title: string\n"
        "- record_type: one of [\"document\", \"table_row\", \"message\", \"record\"]\n"
        "- summary: string\n"
        "- fields: object mapping field names to values\n"
        "- entities: object with keys emails, urls, dates, amounts (each an array of strings)\n"
        "- source: object\n"
        "Use null for unknown values. Do not invent facts.\n\n"
        "TEXT:\n" + truncate(text, 6000)
    )
    simple_prompt = (
        "Return only a JSON object with keys title, record_type, summary, fields, "
        "entities, source. record_type must be one of document/table_row/message/record. "
        "entities is an object with array fields emails, urls, dates, amounts. "
        "Start with { and end with }. Text: " + truncate(text, 6000)
    )

    # Prefer the configured normalization model; fall back to the other
    # configured models when a free endpoint is throttled or unavailable.
    models = dict.fromkeys(
        [settings.normalize_model, settings.qa_model, settings.vision_model]
    )
    for model in models:
        for prompt in (detailed_prompt, simple_prompt):
            try:
                answer = chat(
                    [
                        {"role": "system", "content": "You output only valid JSON, never prose."},
                        {"role": "user", "content": prompt},
                    ],
                    settings,
                    model=model,
                    retries=0,
                )
                payload = _extract_json_object(answer)
                payload["_model_used"] = model
                return payload
            except Exception:
                continue
    return None


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse the first JSON object in a reply, ignoring fences/trailing prose."""
    cleaned = _strip_code_fence(text)
    start = cleaned.find("{")
    if start == -1:
        raise ValueError("No JSON object in response")
    payload, _ = json.JSONDecoder().raw_decode(cleaned[start:])
    if not isinstance(payload, dict):
        raise ValueError("Response was not a JSON object")
    return payload


def answer_question(
    question: str, contexts: list[dict[str, Any]], settings: Settings
) -> dict[str, Any]:
    """Return ``{answer, mode, sources, error?}`` for a question over retrieved chunks."""
    if (
        settings.has_llm_key
        and contexts
        and not any("rerank_score" in item for item in contexts)
    ):
        # Nemotron Rerank reorders the vector-search candidates by true relevance.
        try:
            scores = dict(
                rerank(question, [str(item.get("text", "")) for item in contexts], settings)
            )
            contexts = [
                dict(item, rerank_score=scores.get(index, 0.0))
                for index, item in enumerate(contexts)
            ]
            contexts.sort(key=lambda item: item.get("rerank_score", 0.0), reverse=True)
        except Exception:
            contexts = [dict(item, rerank_score=0.0) for item in contexts]

    sources = [
        {
            "index": index,
            "chunk_id": item.get("chunk_id", ""),
            "source_file": item.get("source_file", ""),
            "title": item.get("title", ""),
            "similarity": round(float(item.get("similarity", 0.0)), 4),
            "rerank_score": round(float(item.get("rerank_score", 0.0)), 4),
            "excerpt": truncate(item.get("text", ""), 240),
        }
        for index, item in enumerate(contexts, start=1)
    ]

    if settings.has_llm_key and contexts:
        context_block = "\n\n".join(
            f"[{index}] Source: {item.get('source_file', '')} | Title: {item.get('title', '')}\n"
            f"{truncate(str(item.get('text', '')), 2500)}"
            for index, item in enumerate(contexts, start=1)
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a careful reasoning assistant. Solve the task step by step "
                    "internally, then give one concise final answer strictly from the "
                    "numbered sources provided. Cite every claim with [n] matching the "
                    "source number. If the sources do not contain the answer, say "
                    "\"I don't know based on the provided documents.\""
                ),
            },
            {
                "role": "user",
                "content": f"Sources:\n{context_block}\n\nQuestion: {question}",
            },
        ]
        try:
            return {
                "answer": chat(messages, settings),
                "mode": f"llm:{settings.qa_model}",
                "sources": sources,
            }
        except Exception as exc:
            error = describe_http_error(exc)
            return {
                "answer": _extractive_answer(question, contexts) + f"\n\n[LLM unavailable: {error}]",
                "mode": "extractive-fallback",
                "sources": sources,
                "error": error,
            }

    answer = _extractive_answer(question, contexts)
    if not settings.has_llm_key:
        answer += "\n\n[Add OPENROUTER_API_KEY to .env to enable Qwen answers with reasoning.]"
    return {"answer": answer, "mode": "extractive-fallback", "sources": sources}


def _extractive_answer(question: str, contexts: list[dict[str, Any]]) -> str:
    """Score sentences in retrieved chunks against the question tokens."""
    query_tokens = set(tokenize(question))
    if not contexts:
        return "No documents found. Ingest files first with `pipeline ingest <path>`."

    candidates: list[tuple[float, int, str]] = []
    for index, item in enumerate(contexts, start=1):
        text = str(item.get("text", ""))
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
            sentence = sentence.strip()
            if len(sentence) < 20:
                continue
            tokens = set(tokenize(sentence))
            if not tokens:
                continue
            overlap = len(query_tokens & tokens) / len(query_tokens | tokens)
            score = overlap + float(item.get("similarity", 0.0)) * 0.25
            candidates.append((score, index, sentence))

    if not candidates:
        return "\n".join(
            f"[{i}] {truncate(item.get('text', ''), 300)}"
            for i, item in enumerate(contexts, start=1)
        )

    candidates.sort(key=lambda row: (-row[0], row[1]))
    grouped: dict[int, list[str]] = {}
    order: list[int] = []
    for _, index, sentence in candidates[:6]:
        if index not in grouped:
            grouped[index] = []
            order.append(index)
        grouped[index].append(truncate(sentence, 400))
    return "\n".join(
        f"[{index}] " + " ".join(grouped[index]) for index in order
    )


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()
