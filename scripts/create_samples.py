"""Create sample PDF / DOCX / JSON / image files in data/raw for testing.

Run: python scripts/create_samples.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

# 1. PDF — copy a real text PDF from Downloads
downloads = Path.home() / "Downloads"
pdf_source = next(
    (p for p in downloads.glob("*.pdf") if "Acknowledgement" in p.name),
    None,
)
if pdf_source:
    shutil.copy2(pdf_source, RAW / "acknowledgement.pdf")
    print(f"PDF: {pdf_source.name} -> acknowledgement.pdf")
else:
    print("PDF: no source PDF found in Downloads (skipped)")

# 2. JSON
(RAW / "project.json").write_text(
    json.dumps(
        {
            "project": "Project Apollo",
            "domain": "warehouse automation",
            "budget": {"amount": 125000, "currency": "USD", "quarter": "Q3 2026"},
            "deadline": "2026-09-30",
            "owner": "apsara@example.com",
            "milestones": ["requirements", "pilot rollout", "full deployment"],
            "notes": "Pilot deployment in the Singapore warehouse cut picking errors by 22 percent.",
        },
        indent=2,
    ),
    encoding="utf-8",
)
print("JSON: project.json")

# 3. DOCX
from docx import Document  # noqa: E402

document = Document()
document.add_heading("Employee Remote Work Handbook", 0)
document.add_paragraph("Employees may work remotely up to three days per week after 90 days.")
document.add_paragraph("A home office equipment stipend of 500 USD is available to all staff.")
document.add_paragraph("Core collaboration hours are 10:00 to 16:00 local time.")
document.add_paragraph("Manager approval is required for travel and conference attendance.")
document.save(RAW / "remote_work_handbook.docx")
print("DOCX: remote_work_handbook.docx")

# 4. Image (PNG with embedded description text so it is searchable without OCR)
from PIL import Image, ImageDraw, PngImagePlugin  # noqa: E402

description = (
    "Quarterly Revenue Report 2026. Total revenue 2.4 million USD. "
    "Asia Pacific region grew 18 percent. Top product is Cloud Storage. "
    "Customer retention reached 94 percent."
)
image = Image.new("RGB", (900, 260), "white")
draw = ImageDraw.Draw(image)
draw.rectangle([0, 0, 900, 50], fill=(30, 60, 120))
draw.text((20, 18), "QUARTERLY REVENUE REPORT 2026", fill="white")
draw.text((20, 90), "Revenue: 2.4 million USD", fill="black")
draw.text((20, 130), "Asia Pacific growth: 18 percent", fill="black")
draw.text((20, 170), "Top product: Cloud Storage", fill="black")
draw.text((20, 210), "Retention: 94 percent", fill="black")
metadata = PngImagePlugin.PngInfo()
metadata.add_text("Description", description)
image.save(RAW / "revenue_chart.png", pnginfo=metadata)
print("IMAGE: revenue_chart.png")
