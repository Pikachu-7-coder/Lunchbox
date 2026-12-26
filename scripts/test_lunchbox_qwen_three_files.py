"""Three-file Lunchbox test: PDF, JSON and text, normalized + Q&A by local Qwen.

Runs through the app's own functions (extract_payload, normalize_with_qwen,
embed_text, search_vectors, call_llm_with_fallback). Uses an isolated vault.

Run:
    C:\\Users\\ABC\\smolvlm-ocr\\venv\\Scripts\\python.exe scripts\\test_lunchbox_qwen_three_files.py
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
OUT = ROOT / "data" / "outputs" / "qwen_three_files"
OUT.mkdir(parents=True, exist_ok=True)

os.environ["PIPELINE_AI_PROVIDER"] = "smolvlm"  # OCR local + text via Qwen/Ollama
_db = OUT / "test_vault.sqlite3"
if _db.exists():
    _db.unlink()
os.environ["LUNCHBOX_DB_PATH"] = str(_db)
os.environ.setdefault("HF_HOME", "D:\\hf_cache")

sys.path.insert(0, str(ROOT / "lunchbox"))
import app as lunchbox  # noqa: E402

SCHEMA = "title, category, date, entities, key_metrics, action_items, summary"


class FakeUpload:
    def __init__(self, path: Path, mime: str) -> None:
        self.path, self.name, self.type = path, path.name, mime

    def getvalue(self) -> bytes:
        return self.path.read_bytes()


TARGETS = [
    ("PDF", ROOT / "data" / "raw" / "acknowledgement.pdf", "application/pdf"),
    ("JSON", ROOT / "data" / "raw" / "project.json", "application/json"),
    ("TEXT", ROOT / "data" / "raw" / "sample.md", "text/plain"),
]

QUESTIONS = [
    ("PDF", "What amount was paid and what was the payment date in the acknowledgement slip?"),
    ("JSON", "What is the project budget, deadline and owner for Project Apollo?"),
    ("TEXT", "What is the invoice number, total amount and customer in the sample invoice?"),
]


def line(label: str) -> None:
    print(f"\n{'=' * 68}\n{label}\n{'=' * 68}", flush=True)


def ask(question: str) -> str:
    ranked = lunchbox.search_vectors(question, top_k=3)
    context = "\n\n---\n\n".join(
        f"[Record #{row[0]} | {row[1]} | {row[2]}]\n"
        f"Summary: {row[3]}\nNormalized JSON: {row[4]}\nRaw: {str(row[5])[:2500]}"
        for score, row in ranked
    )
    response = lunchbox.call_llm_with_fallback(
        messages=[
            {
                "role": "system",
                "content": (
                    "You are Lunchbox AI. Answer only from the DATABASE RECORDS below. "
                    "Cite the filename. If a fact is absent, say so.\n\n"
                    f"DATABASE RECORDS:\n{context}"
                ),
            },
            {"role": "user", "content": question},
        ],
        primary_model=lunchbox.qa_model,
        fallback_model=None,
        temperature=0,
        max_tokens=512,
    )
    return response.choices[0].message.content.strip()


def main() -> int:
    line("PROVIDER / MODELS")
    print("provider:", lunchbox.provider, "| is_smolvlm:", lunchbox.is_smolvlm, flush=True)
    print("normalizer:", lunchbox.norm_model, "| Q&A:", lunchbox.qa_model, flush=True)
    print("embedding:", lunchbox.EMBED_MODEL, "(hash vectors in this mode)", flush=True)

    results = []
    for label, path, mime in TARGETS:
        line(f"TEST {label} - NORMALIZE: {path.name}")
        upload = FakeUpload(path, mime)
        ftype, payload, raw = lunchbox.extract_payload(upload)
        print(f"extract -> {ftype}, {len(str(payload))} chars", flush=True)

        started = time.perf_counter()
        normalized = lunchbox.normalize_with_qwen(payload, upload.name, "", SCHEMA)
        elapsed = time.perf_counter() - started
        print(f"Qwen normalization: {elapsed:.1f}s", flush=True)
        print(json.dumps(normalized, indent=2, ensure_ascii=False)[:1200], flush=True)

        vector = lunchbox.embed_text(f"{normalized.get('summary','')}\n{json.dumps(normalized)}")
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
        print(f"stored: record #{cursor.lastrowid}, embedding dim={len(vector)}", flush=True)
        results.append((label, upload.name, ftype, normalized))

    line("Q&A TESTS OVER THE STORED RECORDS (Qwen2.5-3B-Instruct)")
    qa_results = []
    for label, question in QUESTIONS:
        started = time.perf_counter()
        answer = ask(question)
        elapsed = time.perf_counter() - started
        print(f"\n[{label}] Q: {question}", flush=True)
        print(f"[{label}] A ({elapsed:.1f}s): {answer}", flush=True)
        qa_results.append((label, answer))

    line("SUMMARY")
    print("records stored:", len(results), "| Q&A answered:", len(qa_results), flush=True)
    print("vault:", _db, flush=True)
    print("normalizer:", lunchbox.norm_model, "| Q&A:", lunchbox.qa_model, flush=True)
    return 0 if len(results) == 3 and len(qa_results) == 3 else 1


if __name__ == "__main__":
    raise SystemExit(main())
