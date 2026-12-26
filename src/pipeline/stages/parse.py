"""Stage 1 / Phase 1 — Parse any input into typed elements.

Primary backend: Unstructured.io ``partition()``.
Built-in fallback: stdlib readers for CSV/JSON/text/HTML/email, with optional
pypdf / python-docx for PDF and DOCX. Both backends return ``Element`` objects,
so every later stage is backend-agnostic.
"""

from __future__ import annotations

import csv
import html
import json
import re
from email import policy
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable

from ..config import Settings
from ..models import Element
from ..utils import compact_whitespace, stable_id

MAX_TABLE_ROWS = 500
SUPPORTED_SUFFIXES = {
    ".csv", ".tsv", ".json", ".jsonl", ".ndjson", ".txt", ".md",
    ".markdown", ".html", ".htm", ".eml", ".pdf", ".docx",
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp",
}


def parse_path(path: Path | str, settings: Settings) -> tuple[list[Element], str]:
    """Parse one file. Returns ``(elements, backend_name)``."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")

    if settings.parse_backend in {"auto", "unstructured"}:
        elements = _parse_with_unstructured(file_path, settings)
        if elements:
            return elements, "unstructured"

    return _parse_builtin(file_path, settings), "builtin"


def parse_folder(folder: Path | str, settings: Settings) -> dict[str, tuple[list[Element], str]]:
    """Parse every supported file in a folder (non-recursive)."""
    folder = Path(folder)
    result: dict[str, tuple[list[Element], str]] = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            try:
                result[str(path)] = parse_path(path, settings)
            except Exception as exc:  # keep going, report later
                result[str(path)] = ([], f"error: {exc}")
    return result


# ---------------------------------------------------------------------------
# Primary backend: Unstructured.io
# ---------------------------------------------------------------------------
def _parse_with_unstructured(path: Path, settings: Settings) -> list[Element]:
    try:
        from unstructured.partition.auto import partition
    except ImportError:
        return []

    kwargs: dict[str, Any] = {"strategy": settings.parse_strategy}
    if settings.parse_strategy == "hi_res":
        kwargs["ocr_languages"] = settings.ocr_languages.split(",")

    try:
        raw_elements = partition(filename=str(path), **kwargs)
    except Exception:
        # hi_res needs layout/OCR models that may not be installed.
        if settings.parse_strategy == "hi_res":
            try:
                raw_elements = partition(filename=str(path), strategy="fast")
            except Exception:
                return []
        else:
            return []

    elements: list[Element] = []
    for item in raw_elements:
        text = (getattr(item, "text", "") or "").strip()
        if not text:
            continue
        metadata = _metadata_to_dict(item)
        metadata.setdefault("source_file", str(path))
        category = type(item).__name__
        elements.append(
            Element(
                text=text,
                category=category,
                metadata=metadata,
                element_id=str(getattr(item, "id", "") or stable_id(path, category, text)),
            )
        )
    return elements


def _metadata_to_dict(item: Any) -> dict[str, Any]:
    metadata = getattr(item, "metadata", None)
    if metadata is None:
        return {}
    if isinstance(metadata, dict):
        return dict(metadata)
    to_dict = getattr(metadata, "to_dict", None)
    if callable(to_dict):
        try:
            return dict(to_dict())
        except Exception:
            pass
    result: dict[str, Any] = {}
    for key in (
        "page_number", "filename", "filetype", "language", "coordinates",
        "text_as_html", "date", "sent_from", "sent_to", "subject",
    ):
        value = getattr(metadata, key, None)
        if value is not None:
            result[key] = value
    return result


# ---------------------------------------------------------------------------
# Built-in backend
# ---------------------------------------------------------------------------
def _base_metadata(path: Path) -> dict[str, Any]:
    return {
        "source_file": str(path),
        "filename": path.name,
        "filetype": path.suffix.lower().lstrip("."),
    }


def _make_element(
    text: str, path: Path, category: str, **extra: Any
) -> Element:
    text = compact_whitespace(text)
    metadata = _base_metadata(path)
    metadata.update(extra)
    return Element(
        text=text,
        category=category,
        metadata=metadata,
        element_id=stable_id(path, category, text, len(metadata)),
    )


def _parse_builtin(path: Path, settings: Settings) -> list[Element]:
    suffix = path.suffix.lower()
    try:
        if suffix in {".csv", ".tsv"}:
            return _parse_csv(path, delimiter="\t" if suffix == ".tsv" else ",")
        if suffix == ".json":
            return _parse_json(path)
        if suffix in {".jsonl", ".ndjson"}:
            return _parse_jsonl(path)
        if suffix in {".txt", ".md", ".markdown"}:
            return _parse_text(path)
        if suffix in {".html", ".htm"}:
            return _parse_html(path)
        if suffix == ".eml":
            return _parse_email(path)
        if suffix == ".pdf":
            return _parse_pdf(path)
        if suffix == ".docx":
            return _parse_docx(path)
        if suffix in {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"}:
            return _parse_image(path, settings)
        return _parse_text(path)
    except Exception as exc:
        return [
            _make_element(
                f"Failed to parse {path.name}: {exc}",
                path,
                "Error",
                error=str(exc),
            )
        ]


def _parse_csv(path: Path, delimiter: str = ",") -> list[Element]:
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        rows = list(csv.reader(handle, delimiter=delimiter))
    if not rows:
        return []
    header, data_rows = rows[0], rows[1:]
    elements = [_make_element(f"Table: {path.stem}", path, "Title")]

    if data_rows:
        shown = data_rows[:MAX_TABLE_ROWS]
        html_rows = ["<table>", "<tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in header) + "</tr>"]
        for row in shown:
            html_rows.append(
                "<tr>" + "".join(
                    f"<td>{html.escape(value)}</td>"
                    for value in row + [""] * (len(header) - len(row))
                ) + "</tr>"
            )
        html_rows.append("</table>")
        elements.append(
            _make_element(
                " ".join(header), path, "Table",
                text_as_html="\n".join(html_rows),
                row_count=len(data_rows),
            )
        )
        for index, row in enumerate(shown):
            pairs = [f"{key}: {value}" for key, value in zip(header, row) if value.strip()]
            row_dict = {key.strip(): value.strip() for key, value in zip(header, row)}
            elements.append(
                _make_element(
                    " | ".join(pairs), path, "ListItem",
                    row=index + 1, row_data=row_dict,
                )
            )
        if len(data_rows) > MAX_TABLE_ROWS:
            elements.append(
                _make_element(
                    f"Truncated to {MAX_TABLE_ROWS} of {len(data_rows)} rows.",
                    path, "FigureCaption",
                )
            )
    return elements


def _flatten_json(value: Any, prefix: str = "") -> Iterable[tuple[str, str]]:
    if isinstance(value, dict):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            yield from _flatten_json(item, path)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            path = f"{prefix}[{index}]"
            yield from _flatten_json(item, path)
    else:
        yield prefix, str(value)


def _parse_json(path: Path) -> list[Element]:
    payload = json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))
    elements = [_make_element(f"JSON: {path.stem}", path, "Title")]
    for key, value in _flatten_json(payload):
        elements.append(_make_element(f"{key}: {value}", path, "ListItem", json_path=key))
    return elements


def _parse_jsonl(path: Path) -> list[Element]:
    elements = [_make_element(f"JSONL: {path.stem}", path, "Title")]
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for index, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                payload = {"raw": line}
            text = (
                " | ".join(f"{k}: {v}" for k, v in payload.items())
                if isinstance(payload, dict) else str(payload)
            )
            elements.append(
                _make_element(text, path, "ListItem", row=index, row_data=payload)
            )
    return elements


def _parse_text(path: Path) -> list[Element]:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    elements = [_make_element(f"Document: {path.stem}", path, "Title")]
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        lines = block.splitlines()
        if block.startswith("#"):
            category = "Title"
            block = re.sub(r"^#{1,6}\s*", "", block).strip()
        elif len(lines) == 1 and len(block) < 120:
            category = "ListItem"
        else:
            category = "NarrativeText"
        elements.append(_make_element(block, path, category))
    return elements


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[tuple[str, str]] = []
        self._heading: int | None = None
        self._buffer: list[str] = []

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in {"script", "style"}:
            return
        if re.fullmatch(r"h[1-6]", tag):
            self._flush()
            self._heading = int(tag[1])

    def handle_endtag(self, tag: str) -> None:
        if re.fullmatch(r"h[1-6]", tag):
            self._flush()
        elif tag in {"p", "div", "li", "br", "tr", "section"}:
            self._flush()

    def handle_data(self, data: str) -> None:
        if data.strip():
            self._buffer.append(data.strip())

    def _flush(self) -> None:
        text = " ".join(self._buffer).strip()
        if text:
            self.parts.append(("Title" if self._heading else "NarrativeText", text))
        self._buffer.clear()
        self._heading = None

    def result(self) -> list[tuple[str, str]]:
        self._flush()
        return self.parts


def _parse_html(path: Path) -> list[Element]:
    extractor = _TextExtractor()
    extractor.feed(path.read_text(encoding="utf-8-sig", errors="replace"))
    elements = [_make_element(f"HTML: {path.stem}", path, "Title")]
    elements.extend(
        _make_element(text, path, category) for category, text in extractor.result()
    )
    return elements


def _parse_email(path: Path) -> list[Element]:
    message = BytesParser(policy=policy.default).parsebytes(path.read_bytes())
    elements = [
        _make_element(
            str(message.get("subject", "(no subject)")), path, "Title",
            subject=str(message.get("subject", "")),
            sent_from=str(message.get("from", "")),
            sent_to=str(message.get("to", "")),
            date=str(message.get("date", "")),
        )
    ]
    for part in message.walk():
        if part.get_content_type() == "text/plain":
            body = part.get_content()
            if isinstance(body, str) and body.strip():
                for block in re.split(r"\n\s*\n", body):
                    if block.strip():
                        elements.append(_make_element(block, path, "NarrativeText"))
    return elements


def _parse_pdf(path: Path) -> list[Element]:
    reader_cls = None
    for module_name in ("pypdf", "PyPDF2"):
        try:
            module = __import__(module_name)
            reader_cls = module.PdfReader
            break
        except ImportError:
            continue
    if reader_cls is None:
        return [
            _make_element(
                "PDF text extraction needs 'pypdf' or Unstructured.io. "
                "Install: pip install pypdf",
                path, "Error",
                error="missing_pdf_backend",
            )
        ]
    reader = reader_cls(str(path))
    elements: list[Element] = []
    for index, page in enumerate(getattr(reader, "pages", []), start=1):
        text = (page.extract_text() or "").strip()
        if text:
            elements.append(
                _make_element(text, path, "NarrativeText", page_number=index)
            )
    if not elements:
        elements.append(
            _make_element(
                "No selectable text found; scanned PDFs need OCR (Unstructured hi_res).",
                path, "Error", error="no_text",
            )
        )
    return elements


def _parse_docx(path: Path) -> list[Element]:
    try:
        from docx import Document
    except ImportError:
        return [
            _make_element(
                "DOCX parsing needs 'python-docx'. Install: pip install python-docx",
                path, "Error", error="missing_docx_backend",
            )
        ]
    document = Document(str(path))
    elements: list[Element] = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            category = "Title" if paragraph.style.name.startswith("Heading") else "NarrativeText"
            elements.append(_make_element(text, path, category))
    for table in document.tables:
        rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
        if not rows:
            continue
        header = rows[0]
        html_table = "<table><tr>" + "".join(
            f"<th>{html.escape(cell)}</th>" for cell in header
        ) + "</tr>"
        for row in rows[1:]:
            html_table += "<tr>" + "".join(
                f"<td>{html.escape(cell)}</td>" for cell in row
            ) + "</tr>"
        html_table += "</table>"
        elements.append(
            _make_element(" ".join(header), path, "Table", text_as_html=html_table)
        )
    return elements


def _parse_image(path: Path, settings: Settings) -> list[Element]:
    """Read text embedded in image metadata, plus optional OCR when available.

    Images carry provenance (size/format) like any other element. With an API
    key configured later, Qwen-VL can be used for richer image understanding;
    the built-in path stays dependency-free.
    """
    metadata = _base_metadata(path)
    texts: list[str] = []
    try:
        from PIL import Image

        with Image.open(path) as image:
            metadata.update(
                {
                    "image_size": list(image.size),
                    "image_format": image.format or "",
                    "image_mode": image.mode,
                }
            )
            for key in ("Description", "ImageDescription", "Comment", "Title", "Author", "Software"):
                value = image.info.get(key)
                if isinstance(value, bytes):
                    value = value.decode("utf-8", errors="replace")
                if isinstance(value, str) and value.strip():
                    texts.append(value.strip())
    except ImportError:
        texts.append("Image metadata needs 'pillow'. Install: pip install pillow")
    except Exception as exc:
        texts.append(f"Image could not be read: {exc}")

    # Qwen-VL: transcribe text and describe the image when a key is configured.
    if settings.has_llm_key:
        try:
            from ..ai.vision import describe_image

            vision_text = describe_image(path, settings)
            if vision_text:
                texts.insert(0, vision_text)
                metadata["vision_model"] = settings.vision_model
        except Exception as exc:
            from ..ai.http import describe_http_error

            texts.append(f"Vision extraction unavailable: {describe_http_error(exc)}")

    # Real OCR is used automatically when pytesseract + Tesseract are installed.
    try:
        import pytesseract  # type: ignore
        from PIL import Image  # type: ignore

        with Image.open(path) as image:
            ocr_text = pytesseract.image_to_string(image).strip()
        if ocr_text:
            texts.append(ocr_text)
    except Exception:
        pass

    if not texts:
        texts.append(
            f"Image {path.name} ({metadata.get('image_size')}) has no embedded text. "
            "Install pytesseract + Tesseract for OCR or add an API key for Qwen-VL."
        )

    elements = [_make_element(f"Image: {path.stem}", path, "Title")]
    elements.extend(_make_element(text, path, "Image", **metadata) for text in texts)
    return elements
