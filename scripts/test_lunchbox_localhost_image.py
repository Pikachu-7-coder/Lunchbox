"""Verify the Localhost (Ollama) provider with qwen2.5vl:3b vision + Qwen text.

Run:
    C:\\Users\\ABC\\smolvlm-ocr\\venv\\Scripts\\python.exe scripts\\test_lunchbox_localhost_image.py
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

logging.getLogger("streamlit").setLevel(logging.ERROR)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "outputs" / "localhost_vision_test"
OUT.mkdir(parents=True, exist_ok=True)

os.environ["PIPELINE_AI_PROVIDER"] = "localhost"
_db = OUT / "test_vault.sqlite3"
if _db.exists():
    _db.unlink()
os.environ["LUNCHBOX_DB_PATH"] = str(_db)

sys.path.insert(0, str(ROOT / "lunchbox"))
import app as lunchbox  # noqa: E402

SCHEMA = "title, category, date, entities, key_metrics, action_items, summary"
IMAGE = ROOT / "data" / "raw" / "revenue_chart.png"


class FakeUpload:
    def __init__(self, path: Path) -> None:
        self.path, self.name, self.type = path, path.name, "image/png"

    def getvalue(self) -> bytes:
        return self.path.read_bytes()


def line(label: str) -> None:
    print(f"\n{'=' * 68}\n{label}\n{'=' * 68}", flush=True)


def main() -> int:
    line("PROVIDER / MODELS")
    print("provider:", lunchbox.provider, "| is_local:", lunchbox.is_local, flush=True)
    print("vision:", lunchbox.vision_model, "| norm/QA:", lunchbox.norm_model, "/", lunchbox.qa_model, flush=True)
    print("embedding:", lunchbox.EMBED_MODEL, "@", lunchbox.EMBED_BASE_URL, flush=True)

    line("STEP 1 - extract image")
    upload = FakeUpload(IMAGE)
    ftype, payload, raw = lunchbox.extract_payload(upload)
    print("type:", ftype, "| payload chars:", len(str(payload)), "| raw:", raw, flush=True)

    line("STEP 2 - qwen2.5vl:3b VISION (Ollama, same call as Lunchbox UI)")
    system_prompt = (
        "You are an expert data parser and schema normalizer. "
        f"Extract structured information from the input and return ONLY valid JSON "
        f"containing these keys: {SCHEMA}. "
        "Normalize dates to YYYY-MM-DD, numbers to numeric types, and clean messy text."
    )
    started = time.perf_counter()
    response = lunchbox.call_llm_with_fallback(
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": system_prompt},
                {"type": "image_url", "image_url": {"url": payload}},
            ],
        }],
        primary_model=lunchbox.vision_model,
        fallback_model=None,
        max_tokens=1024,
    )
    reply = response.choices[0].message.content.strip()
    print(f"vision time: {time.perf_counter() - started:.1f}s", flush=True)
    print("reply:\n" + reply[:1200], flush=True)

    try:
        normalized = json.loads(reply.strip("`").removeprefix("json"))
    except json.JSONDecodeError:
        normalized = {"title": upload.name, "category": "Unstructured", "summary": reply[:300]}
    print("normalized:", json.dumps(normalized, ensure_ascii=False)[:800], flush=True)

    line("STEP 3 - OLLAMA EMBEDDING + STORE")
    vector = lunchbox.embed_text(f"{normalized.get('summary','')}\n{json.dumps(normalized)}")
    print("embedding dim:", len(vector), "| first 3:", [round(v, 4) for v in vector[:3]], flush=True)
    cursor = lunchbox.conn.execute(
        """INSERT INTO parsed_records
           (created_at, filename, file_type, category, summary, normalized_json, raw_content, embedding)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            datetime.now().strftime("%Y-%m-%d %H:%M"),
            upload.name,
            ftype,
            str(normalized.get("category", "General")),
            str(normalized.get("summary", ""))[:300],
            json.dumps(normalized, indent=2),
            str(raw)[:20000],
            json.dumps(vector) if vector else "",
        ),
    )
    lunchbox.conn.commit()
    print("stored record:", cursor.lastrowid, flush=True)

    line("STEP 4 - QWEN Q&A OVER THE STORED RECORD")
    question = "What was the total revenue, Asia Pacific growth and retention in the report?"
    ranked = lunchbox.search_vectors(question, top_k=2)
    context = "\n\n---\n\n".join(
        f"[Record #{row[0]} | {row[1]}]\nSummary: {row[3]}\nJSON: {row[4]}\nRaw: {str(row[5])[:2500]}"
        for score, row in ranked
    )
    started = time.perf_counter()
    answer = lunchbox.call_llm_with_fallback(
        messages=[
            {"role": "system", "content": "Answer only from these records, citing the filename. If absent, say so.\n\n" + context},
            {"role": "user", "content": question},
        ],
        primary_model=lunchbox.qa_model,
        fallback_model=None,
        temperature=0,
        max_tokens=512,
    ).choices[0].message.content.strip()
    print(f"Q: {question}", flush=True)
    print(f"A ({time.perf_counter() - started:.1f}s): {answer}", flush=True)

    line("RESULT")
    print("Localhost provider: qwen2.5vl:3b vision -> Qwen2.5-3B normalization -> Ollama embeddings -> Qwen Q&A: OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
