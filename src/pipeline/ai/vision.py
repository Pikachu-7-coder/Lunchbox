"""Vision extraction for images using Qwen-VL via OpenRouter.

The image is sent as a base64 data URL in an OpenAI-compatible chat request.
Falls back to embedded metadata / OCR text when no key or model is available.
"""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path

from ..config import Settings
from .http import post_json

DEFAULT_PROMPT = (
    "Transcribe every piece of visible text in this image exactly (OCR), "
    "then briefly describe what the image shows. Return plain text only."
)


def encode_image(path: Path | str) -> str:
    path = Path(path)
    mime_type = mimetypes.guess_type(str(path))[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def describe_image(
    path: Path | str,
    settings: Settings,
    prompt: str = DEFAULT_PROMPT,
) -> str:
    """Return OCR + description text produced by the configured vision model."""
    if not settings.has_llm_key:
        raise RuntimeError("No API key configured; vision extraction unavailable")

    base_url = settings.llm_base_url.rstrip("/")
    payload = {
        "model": settings.vision_model,
        "messages": [
            {
                "role": "system",
                "content": "You are an accurate OCR and image-understanding assistant.",
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": encode_image(path)}},
                ],
            },
        ],
        "max_tokens": int(settings.vision_max_tokens),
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
    )
    try:
        return str(response["choices"][0]["message"]["content"]).strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected vision response: {str(response)[:300]}") from exc
