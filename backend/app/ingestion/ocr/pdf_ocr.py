"""Per-page PDF text extraction with selective OCR for weak native pages."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF
import pytesseract
from pypdf import PdfReader

from app.core.config import Settings, get_settings


@dataclass
class PdfExtractionReport:
    """Structured extraction summary for API/metadata."""

    ocr_enabled: bool
    pages_total: int
    pages_native_strong: int
    pages_ocrd: int
    pages_weak_native: int
    ocr_errors: list[str] = field(default_factory=list)
    tesseract_invoked: bool = False

    def to_metadata_dict(self) -> dict[str, object]:
        return {
            "pdf_ocr_enabled": self.ocr_enabled,
            "pdf_pages_total": self.pages_total,
            "pdf_pages_native_strong": self.pages_native_strong,
            "pdf_pages_ocrd": self.pages_ocrd,
            "pdf_pages_weak_native": self.pages_weak_native,
            "pdf_ocr_errors": list(self.ocr_errors),
            "pdf_tesseract_invoked": self.tesseract_invoked,
        }


def _configure_tesseract(settings: Settings) -> None:
    if settings.tesseract_cmd.strip():
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd.strip()


def _page_needs_ocr(native_text: str, settings: Settings) -> bool:
    s = native_text.strip()
    if not s:
        return True
    if len(s) < settings.ocr_min_native_chars:
        return True
    if len(s) < 240:
        alnum = sum(1 for c in s if c.isalnum())
        density = alnum / max(len(s), 1)
        if density < settings.ocr_min_native_density:
            return True
    return False


def _ocr_page_image(doc: fitz.Document, page_index_zero_based: int, settings: Settings) -> tuple[str, str | None]:
    """Return (ocr_text, error_message)."""
    page = doc[page_index_zero_based]
    mat = fitz.Matrix(settings.ocr_dpi / 72.0, settings.ocr_dpi / 72.0)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    try:
        from PIL import Image

        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    except Exception as exc:  # noqa: BLE001
        return "", f"pil_convert:{exc}"
    try:
        text = pytesseract.image_to_string(img, lang=settings.ocr_lang)
    except Exception as exc:  # noqa: BLE001
        return "", f"tesseract:{exc}"
    return (text or "").strip(), None


def extract_pdf_pages_with_ocr(path: Path, settings: Settings | None = None) -> tuple[list[tuple[int, str]], PdfExtractionReport]:
    """
    Extract PDF text page-by-page: strong native pages keep pypdf text; weak pages run OCR.

    Returns page blocks ``(1-based page_number, text)`` and a structured report for metadata.
    """
    settings = settings or get_settings()
    report = PdfExtractionReport(
        ocr_enabled=settings.ocr_enabled,
        pages_total=0,
        pages_native_strong=0,
        pages_ocrd=0,
        pages_weak_native=0,
    )

    reader = PdfReader(str(path))
    report.pages_total = len(reader.pages)
    if report.pages_total == 0:
        return [], report

    doc = fitz.open(str(path))
    try:
        blocks: list[tuple[int, str]] = []
        if settings.ocr_enabled:
            _configure_tesseract(settings)

        for i, page in enumerate(reader.pages, start=1):
            native = page.extract_text() or ""
            needs = _page_needs_ocr(native, settings)

            if not needs:
                report.pages_native_strong += 1
                blocks.append((i, native))
                continue

            report.pages_weak_native += 1
            if not settings.ocr_enabled:
                blocks.append((i, native))
                continue

            report.tesseract_invoked = True
            ocr_text, err = _ocr_page_image(doc, i - 1, settings)
            if err:
                report.ocr_errors.append(f"page {i}: {err}")
            if ocr_text.strip():
                report.pages_ocrd += 1
                blocks.append((i, ocr_text))
            elif native.strip():
                # Weak native but OCR produced nothing — keep native as last resort.
                blocks.append((i, native))
            else:
                blocks.append((i, ""))
        return blocks, report
    finally:
        doc.close()
