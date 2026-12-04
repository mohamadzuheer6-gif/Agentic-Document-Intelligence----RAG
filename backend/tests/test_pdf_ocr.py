"""Tests for PDF page extraction + selective OCR."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.ingestion.ocr.pdf_ocr import PdfExtractionReport, extract_pdf_pages_with_ocr


def _settings(**kwargs: object) -> MagicMock:
    m = MagicMock()
    m.ocr_enabled = kwargs.get("ocr_enabled", True)
    m.ocr_lang = kwargs.get("ocr_lang", "eng")
    m.ocr_dpi = kwargs.get("ocr_dpi", 150)
    m.ocr_min_native_chars = kwargs.get("ocr_min_native_chars", 40)
    m.ocr_min_native_density = kwargs.get("ocr_min_native_density", 0.12)
    m.tesseract_cmd = kwargs.get("tesseract_cmd", "")
    return m


def test_searchable_pdf_uses_native_only(tmp_path: Path) -> None:
    """Strong native text on all pages → no tesseract calls."""
    pdf = tmp_path / "native.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")  # content unused; mocks drive behavior

    mock_page = MagicMock()
    mock_page.extract_text.return_value = "This is a long enough native paragraph for page one. " * 3

    mock_reader = MagicMock()
    mock_reader.pages = [mock_page, mock_page]

    mock_fitz_doc = MagicMock()
    mock_fitz_doc.__enter__ = MagicMock(return_value=mock_fitz_doc)
    mock_fitz_doc.__exit__ = MagicMock(return_value=False)
    mock_fitz_doc.close = MagicMock()

    with (
        patch("app.ingestion.ocr.pdf_ocr.PdfReader", return_value=mock_reader),
        patch("app.ingestion.ocr.pdf_ocr.fitz.open", return_value=mock_fitz_doc),
        patch("app.ingestion.ocr.pdf_ocr.pytesseract.image_to_string") as ocr_mock,
    ):
        blocks, report = extract_pdf_pages_with_ocr(pdf, _settings())

    assert len(blocks) == 2
    assert all(t.strip() for _, t in blocks)
    assert report.pages_ocrd == 0
    assert report.pages_native_strong == 2
    ocr_mock.assert_not_called()


def test_scanned_pdf_triggers_ocr(tmp_path: Path) -> None:
    mock_page = MagicMock()
    mock_page.extract_text.return_value = ""

    mock_reader = MagicMock()
    mock_reader.pages = [mock_page]

    mock_pix = MagicMock()
    mock_pix.width = 10
    mock_pix.height = 10
    mock_pix.samples = b"\x00" * 300

    mock_fpage = MagicMock()
    mock_fpage.get_pixmap.return_value = mock_pix

    mock_fitz_doc = MagicMock()
    mock_fitz_doc.__len__ = MagicMock(return_value=1)
    mock_fitz_doc.__getitem__ = MagicMock(return_value=mock_fpage)
    mock_fitz_doc.close = MagicMock()

    with (
        patch("app.ingestion.ocr.pdf_ocr.PdfReader", return_value=mock_reader),
        patch("app.ingestion.ocr.pdf_ocr.fitz.open", return_value=mock_fitz_doc),
        patch("app.ingestion.ocr.pdf_ocr.pytesseract.image_to_string", return_value="ocr text line\n"),
        patch("PIL.Image.frombytes", return_value=MagicMock()),
    ):
        blocks, report = extract_pdf_pages_with_ocr(tmp_path / "x.pdf", _settings())

    assert blocks[0][1].strip() == "ocr text line"
    assert report.pages_ocrd == 1
    assert report.tesseract_invoked is True


def test_ocr_disabled_keeps_empty_pages(tmp_path: Path) -> None:
    mock_page = MagicMock()
    mock_page.extract_text.return_value = ""
    mock_reader = MagicMock()
    mock_reader.pages = [mock_page]
    mock_fitz_doc = MagicMock()
    mock_fitz_doc.close = MagicMock()

    with (
        patch("app.ingestion.ocr.pdf_ocr.PdfReader", return_value=mock_reader),
        patch("app.ingestion.ocr.pdf_ocr.fitz.open", return_value=mock_fitz_doc),
        patch("app.ingestion.ocr.pdf_ocr.pytesseract.image_to_string") as ocr_mock,
    ):
        blocks, report = extract_pdf_pages_with_ocr(tmp_path / "x.pdf", _settings(ocr_enabled=False))

    assert blocks[0][1] == ""
    assert report.pages_ocrd == 0
    ocr_mock.assert_not_called()


def test_mixed_pdf_ocr_only_weak_page(tmp_path: Path) -> None:
    strong = MagicMock()
    strong.extract_text.return_value = "A" * 80
    weak = MagicMock()
    weak.extract_text.return_value = ""

    mock_reader = MagicMock()
    mock_reader.pages = [strong, weak]

    mock_pix = MagicMock()
    mock_pix.width = 8
    mock_pix.height = 8
    mock_pix.samples = b"\xff" * 192

    mock_fpage = MagicMock()
    mock_fpage.get_pixmap.return_value = mock_pix

    mock_fitz_doc = MagicMock()
    mock_fitz_doc.__getitem__ = MagicMock(side_effect=lambda i: mock_fpage)
    mock_fitz_doc.close = MagicMock()

    with (
        patch("app.ingestion.ocr.pdf_ocr.PdfReader", return_value=mock_reader),
        patch("app.ingestion.ocr.pdf_ocr.fitz.open", return_value=mock_fitz_doc),
        patch("app.ingestion.ocr.pdf_ocr.pytesseract.image_to_string", return_value="page2 ocr"),
        patch("PIL.Image.frombytes", return_value=MagicMock()),
    ):
        blocks, report = extract_pdf_pages_with_ocr(tmp_path / "m.pdf", _settings())

    assert "A" * 80 in blocks[0][1]
    assert blocks[1][1].strip() == "page2 ocr"
    assert report.pages_native_strong == 1
    assert report.pages_ocrd == 1


@pytest.mark.asyncio
async def test_pipeline_marks_failed_when_no_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ingestion fails visibly when PDF yields no chunkable text."""
    from uuid import uuid4

    from app.ingestion import pipeline as pipe

    doc_id = uuid4()
    pdf = tmp_path / "empty.pdf"
    pdf.write_bytes(b"x")

    class FakeRepo:
        def __init__(self, *_a: object, **_k: object) -> None:
            pass

        async def update_status(self, *a: object, **k: object) -> None:
            return None

        async def get_by_id(self, _id: object):
            from types import SimpleNamespace

            return SimpleNamespace(
                id=doc_id,
                storage_path=pdf,
            )

    class FakeMaker:
        def __call__(self) -> object:
            class Ctx:
                async def __aenter__(self) -> object:
                    return object()

                async def __aexit__(self, *exc: object) -> bool:
                    return False

            return Ctx()

    calls: list[tuple[str, str]] = []

    class TrackingDocs(FakeRepo):
        async def update_status(self, did, status, **kw):  # type: ignore[no-untyped-def]
            calls.append((status, str(kw.get("error_message", ""))))

    monkeypatch.setattr(pipe, "get_session_factory", lambda: FakeMaker())
    monkeypatch.setattr(pipe, "DocumentsRepository", TrackingDocs)
    monkeypatch.setattr(pipe, "ChunksRepository", FakeRepo)
    monkeypatch.setattr(pipe, "EmbeddingsRepository", FakeRepo)
    report = PdfExtractionReport(
        ocr_enabled=True,
        pages_total=1,
        pages_native_strong=0,
        pages_ocrd=0,
        pages_weak_native=1,
    )
    monkeypatch.setattr(pipe, "extract_pdf_pages_with_ocr", lambda *_a, **_k: ([(1, "   ")], report))
    monkeypatch.setattr(pipe, "chunk_page_blocks", lambda **k: [])
    monkeypatch.setattr(pipe, "get_settings", lambda: _settings())

    await pipe.run_ingestion_job(doc_id)

    assert any(c[0] == "failed" for c in calls)
    assert any("No extractable text" in c[1] for c in calls)
