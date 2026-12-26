"""Run three Lunchbox tests through the app's own functions: PDF, JSON, text.

Uses the configured provider (localhost by default) and the app's SQLite vault.
Run: python scripts/test_lunchbox_three_files.py
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

logging.getLogger("streamlit").setLevel(logging.ERROR)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lunchbox"))

import app as lunchbox  # noqa: E402


class FakeUpload:
    """Minimal file-like object matching Streamlit's UploadedFile API."""

    def __init__(self, path: Path, mime: str) -> None:
        self.path = path
        self.name = path.name
        self.type = mime

    def getvalue(self) -> bytes:
        return self.path.read_bytes()


TARGETS = [
    ("1. PDF", ROOT / "data" / "raw" / "acknowledgement.pdf", "application/pdf"),
    ("2. JSON", ROOT / "data" / "raw" / "project.json", "application/json"),
    ("3. TEXT", ROOT / "data" / "raw" / "sample.md", "text/plain"),
]


def main() -> int:
    print(f"Provider: {'Localhost (Ollama)' if lunchbox.is_local else 'OpenRouter'}")
    print(f"Text model: {lunchbox.norm_model} | Vision model: {lunchbox.vision_model}\n")

    for label, path, mime in TARGETS:
        upload = FakeUpload(path, mime)
        print(f"=== TEST {label}: {path.name} ===")
        file_type, payload, raw_text = lunchbox.extract_payload(upload)
        print(f"extracted type: {file_type} | chars: {len(str(payload))}")

        system_prompt = (
            "You are an expert data parser and schema normalizer. "
            "Extract structured information from the input and return ONLY valid JSON "
            "containing these keys: title, category, date, entities, key_metrics, "
            "action_items, summary. Normalize dates to YYYY-MM-DD, numbers to numeric "
            "types, and clean messy text."
        )
        try:
            response = lunchbox.call_llm_with_fallback(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": str(payload)[:28000]},
                ],
                primary_model=lunchbox.norm_model,
            )
            reply = response.choices[0].message.content.strip()
            if reply.startswith("```"):
                reply = reply.strip("`").removeprefix("json").strip()
            try:
                normalized = json.loads(reply)
            except json.JSONDecodeError:
                normalized = {
                    "title": upload.name,
                    "category": "Unstructured",
                    "summary": reply[:300],
                    "raw_output": reply,
                }
        except Exception as exc:
            print("LLM FAILED:", lunchbox.friendly_api_error(exc))
            normalized = {"title": upload.name, "category": "Error", "summary": str(exc)[:200]}

        vector = lunchbox.embed_text(
            f"{normalized.get('summary', '')}\n{json.dumps(normalized, ensure_ascii=False)}"
        )
        lunchbox.conn.execute(
            """INSERT INTO parsed_records
               (created_at, filename, file_type, category, summary, normalized_json, raw_content, embedding)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                datetime.now().strftime("%Y-%m-%d %H:%M"),
                upload.name,
                file_type,
                str(normalized.get("category", "General")),
                str(normalized.get("summary", "Parsed document")),
                json.dumps(normalized, indent=2),
                raw_text,
                json.dumps(vector) if vector else "",
            ),
        )
        lunchbox.conn.commit()

        print("normalized:", json.dumps(normalized, ensure_ascii=True)[:700])
        print("stored in vault: yes\n")

    records = lunchbox.fetch_all_records()
    print(f"Vault now has {len(records)} records.")
    print(records[["id", "filename", "file_type", "category"]].head(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
