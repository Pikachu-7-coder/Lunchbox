"""End-to-end Lunchbox test with the local SmolVLM OCR provider.

Runs the app's own extract/embed/store path with no API key and no Ollama:

    python scripts\test_lunchbox_smolvlm.py

Uses a separate test vault under data/outputs/smolvlm_test so the real
lunchbox_vault.db is not touched. Prints measured OCR accuracy, timing and RAM.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

logging.getLogger("streamlit").setLevel(logging.ERROR)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "outputs" / "smolvlm_test"
OUT.mkdir(parents=True, exist_ok=True)

# Force the offline provider + isolated vault BEFORE importing the app.
os.environ["PIPELINE_AI_PROVIDER"] = "smolvlm"
_test_db = OUT / "test_vault.sqlite3"
if _test_db.exists():
    _test_db.unlink()  # fresh vault for a clean, repeatable test
os.environ["LUNCHBOX_DB_PATH"] = str(_test_db)
os.environ.setdefault("HF_HOME", "D:\\hf_cache")
os.environ.setdefault("SMOLVLM_MODEL", "HuggingFaceTB/SmolVLM-500M-Instruct")
os.environ.setdefault("SMOLVLM_THREADS", "4")
os.environ.setdefault("SMOLVLM_MIN_SIDE", "1800")
os.environ.setdefault("SMOLVLM_MAX_SIDE", "2200")
os.environ.setdefault("SMOLVLM_QUANTIZE", "none")

sys.path.insert(0, str(ROOT / "lunchbox"))
import app as lunchbox  # noqa: E402

from PIL import Image, ImageDraw, ImageFont  # noqa: E402
import pymupdf  # noqa: E402

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

SCHEMA = "title, category, date, entities, key_metrics, action_items, summary"


class FakeUpload:
    """Minimal stand-in for Streamlit's UploadedFile."""

    def __init__(self, path: Path, mime: str) -> None:
        self.path = path
        self.name = path.name
        self.type = mime

    def getvalue(self) -> bytes:
        return self.path.read_bytes()


def make_image(path: Path, lines: list[str]) -> None:
    """Create clean, large-text OCR fixture so accuracy is measurable."""
    font = ImageFont.load_default(size=28)
    image = Image.new("RGB", (900, 80 + 58 * len(lines)), "white")
    draw = ImageDraw.Draw(image)
    for index, line in enumerate(lines):
        draw.text((24, 28 + index * 58), line, fill="black", font=font)
    image.save(path)


def make_scanned_pdf(path: Path, image_path: Path) -> None:
    """Create a PDF containing only an image (no selectable text)."""
    doc = pymupdf.open()
    page = doc.new_page(width=680, height=420)
    page.insert_image(page.rect, filename=str(image_path))
    doc.save(path)
    doc.close()


def word_recall(expected: list[str], actual: str) -> float:
    tokens = lambda text: re.findall(r"[a-z0-9]+", text.lower())
    expected_tokens = tokens(" ".join(expected))
    actual_tokens = tokens(actual)
    if not expected_tokens:
        return 0.0
    matched = sum((Counter(expected_tokens) & Counter(actual_tokens)).values())
    return matched / len(expected_tokens)


def ocr_case(engine, label: str, path: Path, mime: str, expected: list[str], results: list[dict]) -> str:
    print(f"\n=== {label}: {path.name} ===")
    upload = FakeUpload(path, mime)
    ftype, payload, raw_text = lunchbox.extract_payload(upload)
    print(f"extract_payload -> type={ftype}, payload_chars={len(str(payload))}")

    started = time.perf_counter()
    ocr_text = engine.ocr_data_url(payload)
    elapsed = time.perf_counter() - started
    accuracy = word_recall(expected, ocr_text)

    print(f"OCR time: {elapsed:.2f}s | word recall: {accuracy * 100:.1f}%")
    print("OCR text:\n" + ocr_text)

    normalized = lunchbox.local_normalize(ocr_text, path.name, "", SCHEMA)
    vector = lunchbox.embed_text(json.dumps(normalized))
    lunchbox.conn.execute(
        """INSERT INTO parsed_records
           (created_at, filename, file_type, category, summary, normalized_json, raw_content, embedding)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            datetime.now().strftime("%Y-%m-%d %H:%M"),
            path.name,
            ftype,
            str(normalized.get("category", "General")),
            str(normalized.get("summary", ""))[:300],
            json.dumps(normalized, indent=2),
            ocr_text,  # real OCR text instead of the old "[Image Input]" placeholder
            json.dumps(vector) if vector else "",
        ),
    )
    lunchbox.conn.commit()

    print(f"normalized: {json.dumps(normalized, ensure_ascii=True)[:400]}")
    print(f"stored in vault: yes | embedding dim: {len(vector)}")
    results.append(
        {
            "case": label,
            "file": path.name,
            "type": ftype,
            "seconds": round(elapsed, 2),
            "word_recall_percent": round(accuracy * 100, 1),
            "ocr_text": ocr_text,
            "normalized": normalized,
            "embedding_dim": len(vector),
        }
    )
    return ocr_text


def main() -> int:
    print("Provider selected in app:", "SmolVLM" if lunchbox.is_smolvlm else lunchbox.provider)
    if not lunchbox.is_smolvlm:
        print("ERROR: SmolVLM provider was not selected.")
        return 1

    invoice_lines = [
        "INVOICE 2026-07-15",
        "Vendor: Acme Supplies Ltd",
        "Total amount: 1250.00 USD",
        "GSTIN: 27AAPFU0939F1ZV",
        "Contact: billing@acme.example",
    ]
    invoice_png = OUT / "invoice_test.png"
    scanned_pdf = OUT / "scanned_invoice.pdf"
    make_image(invoice_png, invoice_lines)
    make_scanned_pdf(scanned_pdf, invoice_png)

    sample_png = ROOT / "data" / "raw" / "revenue_chart.png"
    sample_lines = [
        "QUARTERLY REVENUE REPORT 2026",
        "Revenue: 2.4 million USD",
        "Asia Pacific growth: 18 percent",
        "Top product: Cloud Storage",
        "Retention: 94 percent",
    ]

    results: list[dict] = []
    process = psutil.Process(os.getpid()) if psutil else None
    ram_start = process.memory_info().rss / 1e6 if process else 0.0

    engine = lunchbox.get_engine()
    print("Engine settings:", json.dumps(engine.stats()))

    ocr_case(engine, "Clean image", invoice_png, "image/png", invoice_lines, results)
    ocr_case(engine, "Scanned PDF", scanned_pdf, "application/pdf", invoice_lines, results)
    if sample_png.exists():
        ocr_case(engine, "Project sample", sample_png, "image/png", sample_lines, results)

    # Non-image files still work offline through the same local normalizer.
    for label, path, mime in [
        ("JSON", ROOT / "data" / "raw" / "project.json", "application/json"),
        ("TEXT", ROOT / "data" / "raw" / "sample.md", "text/plain"),
    ]:
        if not path.exists():
            continue
        print(f"\n=== {label}: {path.name} ===")
        ftype, payload, _ = lunchbox.extract_payload(FakeUpload(path, mime))
        normalized = lunchbox.local_normalize(str(payload)[:28000], path.name, "", SCHEMA)
        print(f"type={ftype} | title={normalized.get('title')} | category={normalized.get('category')}")
        print(f"stored in vault: skipped (no OCR needed)")
        results.append(
            {"case": label, "file": path.name, "type": ftype, "normalized": normalized}
        )

    stats = engine.stats()
    ram_end = process.memory_info().rss / 1e6 if process else 0.0
    ocr_results = [item for item in results if "word_recall_percent" in item]
    avg_accuracy = (
        sum(item["word_recall_percent"] for item in ocr_results) / len(ocr_results)
        if ocr_results
        else 0.0
    )

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "provider": "SmolVLM (local, offline)",
        "engine": stats,
        "average_word_recall_percent": round(avg_accuracy, 1),
        "process_rss_mb_before_load": round(ram_start, 1),
        "process_rss_mb_after": round(ram_end, 1),
        "vault": os.environ["LUNCHBOX_DB_PATH"],
        "cases": results,
    }
    report_path = OUT / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 62)
    print("TEST SUMMARY")
    print("=" * 62)
    print(f"Provider              : {report['provider']}")
    print(f"Model                 : {stats['model']} ({stats['precision']})")
    print(f"CPU threads           : {stats['threads']}")
    print(f"Model load time       : {stats['load_seconds']}s")
    print(f"OCR cases             : {len(ocr_results)}")
    print(f"Average word recall   : {avg_accuracy:.1f}%")
    print(f"Process RAM after     : {ram_end:.0f} MB")
    print(f"Report written to     : {report_path}")
    print("=" * 62)
    return 0 if ocr_results else 1


if __name__ == "__main__":
    raise SystemExit(main())
