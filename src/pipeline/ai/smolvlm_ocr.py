"""Low-load, offline OCR with a local SmolVLM model.

Designed for a 8-core laptop with limited free RAM:

* the model is loaded once (call ``get_engine()``) and reused for every image;
* CPU threads are capped (``SMOLVLM_THREADS``, default 4) so the laptop stays responsive;
* images are downscaled to ``SMOLVLM_MAX_SIDE`` (default 1024 px) before inference;
* attention uses SDPA and generation runs under ``torch.inference_mode()``;
* ``SMOLVLM_QUANTIZE=int8`` optionally quantizes Linear layers for ~2-3x less RAM;
* no network calls after the model has been downloaded/cached.

All heavy imports (torch / transformers) are lazy, so importing this module is cheap.
"""

from __future__ import annotations

import base64
import binascii
import os
import re
import time
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "HuggingFaceTB/SmolVLM-500M-Instruct"
DEFAULT_PROMPT = (
    "OCR task: transcribe every piece of visible text in this image exactly as written. "
    "Preserve the original line breaks and reading order. "
    "Output plain text only - no explanations, no markdown, no HTML, no JSON, no quotes."
)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


class SmolVLMEngine:
    """Singleton-style OCR engine. Create once with ``get_engine()``."""

    def __init__(
        self,
        model_id: str | None = None,
        quantize: str | None = None,
        threads: int | None = None,
        max_side: int | None = None,
        min_side: int | None = None,
        max_new_tokens: int | None = None,
        prompt: str | None = None,
    ) -> None:
        self.model_id = model_id or os.getenv("SMOLVLM_MODEL", DEFAULT_MODEL)
        self.quantize = (quantize if quantize is not None else os.getenv("SMOLVLM_QUANTIZE", "none")).lower()
        self.threads = threads if threads is not None else _env_int("SMOLVLM_THREADS", 4)
        self.max_side = max_side if max_side is not None else _env_int("SMOLVLM_MAX_SIDE", 2200)
        self.min_side = min_side if min_side is not None else _env_int("SMOLVLM_MIN_SIDE", 1800)
        self.max_new_tokens = (
            max_new_tokens if max_new_tokens is not None else _env_int("SMOLVLM_MAX_NEW_TOKENS", 512)
        )
        self.prompt = prompt or os.getenv("SMOLVLM_PROMPT", DEFAULT_PROMPT)

        self._torch: Any = None
        self._processor: Any = None
        self._model: Any = None
        self._quantized = False
        self._load_seconds = 0.0
        self._last_seconds = 0.0
        self._error: str | None = None

    # ------------------------------------------------------------------ load
    def _ensure(self) -> None:
        if self._model is not None:
            return
        started = time.perf_counter()
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:  # pragma: no cover - environment guard
            self._error = str(exc)
            raise RuntimeError(
                "SmolVLM needs torch + transformers in the Lunchbox Python. "
                "Use run_lunchbox_smolvlm.bat (dedicated venv)."
            ) from exc

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        self._torch = torch
        torch.set_num_threads(max(1, self.threads))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass  # can only be set once per process

        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            torch_dtype=torch.float32,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        )
        self._model.eval()

        if self.quantize in {"int8", "qint8", "dynamic"}:
            try:
                from torch.ao.quantization import quantize_dynamic

                self._model = quantize_dynamic(
                    self._model, {torch.nn.Linear}, dtype=torch.qint8
                )
                self._quantized = True
            except Exception as exc:  # keep fp32 if quantization is unsupported
                self._error = f"int8 quantization unavailable, using fp32: {exc}"

        self._load_seconds = time.perf_counter() - started

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _decode(data_url_or_b64: str) -> bytes:
        raw = data_url_or_b64.strip()
        if raw.startswith("data:"):
            raw = raw.split(",", 1)[1]
        # tolerate whitespace/newlines commonly found in base64 payloads
        raw = re.sub(r"\s+", "", raw)
        return base64.b64decode(raw, validate=False)

    def _prepare(self, image: Any) -> Any:
        from PIL import Image  # local import; PIL is a Lunchbox dependency

        if image.mode not in ("RGB", "L"):
            image = image.convert("RGB")
        width, height = image.size
        longest = max(width, height)
        # Small text (e.g. 11px scan) is unreadable to a 256M VLM; enlarging
        # it measurably improves transcription. Larger pictures are capped so
        # RAM/CPU use stays bounded.
        if longest < self.min_side:
            scale = self.min_side / longest
            image = image.resize(
                (max(1, round(width * scale)), max(1, round(height * scale))),
                Image.Resampling.LANCZOS,
            )
        elif longest > self.max_side:
            scale = self.max_side / longest
            image = image.resize(
                (max(1, round(width * scale)), max(1, round(height * scale))),
                Image.Resampling.LANCZOS,
            )
        if image.mode != "RGB":
            image = image.convert("RGB")
        return image

    @staticmethod
    def _clean(text: str) -> str:
        text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        text = re.sub(r"^```(?:text|plaintext)?\s*|\s*```$", "", text, flags=re.I).strip()
        # Some small VLMs wrap perfect transcriptions in HTML despite the
        # prompt; unwrap it so Lunchbox stores plain text, not markup.
        if re.match(r"\s*<\s*(?:html|body)\b", text, flags=re.I):
            import html as html_module

            text = re.sub(r"<[^>]+>", "\n", text)
            text = html_module.unescape(text)
            text = re.sub(r"[ \t]+\n", "\n", text)
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text

    # ------------------------------------------------------------------- OCR
    def ocr_image(self, image: Any) -> str:
        """OCR a PIL image and return the plain-text transcription."""
        self._ensure()
        assert self._torch is not None and self._processor is not None and self._model is not None
        torch = self._torch

        image = self._prepare(image)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.prompt},
                ],
            }
        ]
        inputs = self._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = {key: value.to("cpu") if hasattr(value, "to") else value for key, value in inputs.items()}

        started = time.perf_counter()
        with torch.inference_mode():
            generated = self._model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
                use_cache=True,
            )
        self._last_seconds = time.perf_counter() - started

        prompt_len = inputs["input_ids"].shape[-1]
        text = self._processor.batch_decode(
            generated[:, prompt_len:], skip_special_tokens=True
        )[0]
        return self._clean(text)

    def ocr_bytes(self, image_bytes: bytes) -> str:
        from PIL import Image

        with Image.open(__import__("io").BytesIO(image_bytes)) as image:
            image.load()
            return self.ocr_image(image)

    def ocr_data_url(self, data_url: str) -> str:
        """OCR a ``data:image/...;base64,...`` URL (the format Lunchbox produces)."""
        return self.ocr_bytes(self._decode(data_url))

    def ocr_path(self, path: str | Path) -> str:
        return self.ocr_bytes(Path(path).read_bytes())

    def stats(self) -> dict[str, Any]:
        return {
            "model": self.model_id,
            "quantized": self._quantized,
            "precision": "int8" if self._quantized else "fp32",
            "threads": self.threads,
            "max_side": self.max_side,
            "min_side": self.min_side,
            "max_new_tokens": self.max_new_tokens,
            "loaded": self._model is not None,
            "load_seconds": round(self._load_seconds, 2),
            "last_inference_seconds": round(self._last_seconds, 2),
            "note": self._error,
        }


_engine: SmolVLMEngine | None = None


def get_engine(**kwargs: Any) -> SmolVLMEngine:
    """Return the process-wide engine (created on first call)."""
    global _engine
    if _engine is None:
        _engine = SmolVLMEngine(**kwargs)
    return _engine


def reset_engine() -> None:
    """Drop the cached engine (useful in tests or after changing settings)."""
    global _engine
    _engine = None


__all__ = ["SmolVLMEngine", "get_engine", "reset_engine", "DEFAULT_MODEL", "DEFAULT_PROMPT"]
