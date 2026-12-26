"""Step-by-step demonstration of SmolVLM OCR inside Lunchbox.

Run:
    C:\\Users\\ABC\\smolvlm-ocr\\venv\\Scripts\\python.exe scripts\\demo_smolvlm_lunchbox.py

Uses an isolated demo vault under data/outputs/smolvlm_demo.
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
OUT = ROOT / "data" / "outputs" / "smolvlm_demo"
OUT.mkdir(parents=True, exist_ok=True)

os.environ["PIPELINE_AI_PROVIDER"] = "smolvlm"
_demo_db = OUT / "demo_vault.sqlite3"
if _demo_db.exists():
    _demo_db.unlink()
os.environ["LUNCHBOX_DB_PATH"] = str(_demo_db)
os.environ.setdefault("HF_HOME", "D:\\hf_cache")

sys.path.insert(0, str(ROOT / "lunchbox"))
import app as lunchbox  # noqa: E402

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

SCHEMA = "title, category, date, entities, key_metrics, action_items, summary"


class FakeUpload:
    def __init__(self, path: Path, mime: str) -> None:
        self.path, self.name, self.type = path, path.name, mime

    def getvalue(self) -> bytes:
        return self.path.read_bytes()


def line(label: str) -> None:
    print(f"\n{'=' * 66}\n{label}\n{'=' * 66}", flush=True)


def main() -> int:
    line("STEP 0 - PROVIDER + ENGINE")
    print("provider selected:", lunchbox.provider, "| is_smolvlm:", lunchbox.is_smolvlm, flush=True)
    engine = lunchbox.get_smolvlm()
    print("engine:", json.dumps(engine.stats()), flush=True)

    lines = [
        "INVOICE 2026-07-15",
        "Vendor: Acme Supplies Ltd",
        "Total amount: 1250.00 USD",
        "GSTIN: 27AAPFU0939F1ZV",
        "Contact: billing@acme.example",
    ]
    font = ImageFont.load_default(size=28)
    image = Image.new("RGB", (900, 80 + 58 * len(lines)), "white")
    draw = ImageDraw.Draw(image)
    for index, text in enumerate(lines):
        draw.text((24, 28 + index * 58), text, fill="black", font=font)
    image_path = OUT / "demo_report.png"
    image.save(image_path)
    print("created demo image:", image_path, flush=True)

    line("STEP 1 - LUNCHBOX EXTRACTS THE IMAGE (extract_payload)")
    upload = FakeUpload(image_path, "image/png")
    ftype, payload, raw_text = lunchbox.extract_payload(upload)
    print("file_type:", ftype, "| payload chars:", len(str(payload)), "| raw_text:", raw_text, flush=True)

    line("STEP 2 - LOCAL SmolVLM OCR (no network / no API key)")
    started = time.perf_counter()
    ocr_text = engine.ocr_data_url(payload)
    print(f"time: {time.perf_counter() - started:.1f}s", flush=True)
    print("OCR TEXT:\n" + ocr_text, flush=True)

    line("STEP 3 - LOCAL NORMALIZATION (rule-based, no LLM)")
    normalized = lunchbox.local_normalize(ocr_text, upload.name, "", SCHEMA)
    print(json.dumps(normalized, indent=2, ensure_ascii=False), flush=True)

    line("STEP 4 - LOCAL HASH EMBEDDING (no Ollama)")
    vector = lunchbox.embed_text(json.dumps(normalized))
    print("dimension:", len(vector), "| first 4 values:", [round(v, 4) for v in vector[:4]], flush=True)

    line("STEP 5 - STORE IN LUNCHBOX VAULT")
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
            ocr_text,
            json.dumps(vector),
        ),
    )
    lunchbox.conn.commit()
    print("inserted record id:", cursor.lastrowid, "| vault:", _demo_db, flush=True)

    line("STEP 6 - VECTOR SEARCH OVER THE STORED OCR RECORD")
    hits = lunchbox.search_vectors("invoice acme total amount", top_k=1)
    if not hits:
        print("no hits", flush=True)
        return 1
    score, row = hits[0]
    # fetch_vector_records() returns plain tuples: id, filename, category,
    # summary, normalized_json, raw_content, embedding.
    print("score:", round(float(score), 4), flush=True)
    print("matched file:", row[1], flush=True)
    print("stored summary:", row[3], flush=True)

    line("RESULT")
    print("SmolVLM OCR -> local normalization -> local embedding -> SQLite vault -> vector search: OK", flush=True)
    print("Open the app: http://localhost:8501 (choose 'SmolVLM (local, offline)')", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
