"""Asynchronous document ingestion pipeline."""

from pathlib import Path
from uuid import UUID

from app.core.config import get_settings
from app.ingestion.chunking.chunker import chunk_page_blocks
from app.ingestion.indexing.embedder import EmbeddingService
from app.ingestion.indexing.index_writer import IndexWriter
from app.ingestion.metadata.extractor import extract_metadata
from app.ingestion.ocr.ocr_fallback import run_ocr_fallback
from app.ingestion.ocr.pdf_ocr import PdfExtractionReport, extract_pdf_pages_with_ocr
from app.ingestion.parsers.factory import resolve_parser
from app.storage.db.repositories.chunks_repo import ChunksRepository
from app.storage.db.repositories.documents_repo import DocumentsRepository
from app.storage.db.repositories.embeddings_repo import EmbeddingsRepository
from app.storage.db.session import get_session_factory


def _merge_extraction_metadata(
    base: dict[str, object],
    pdf_report: PdfExtractionReport | None,
    *,
    used_legacy_ocr_hook: bool,
) -> dict[str, object]:
    out = dict(base)
    ex: dict[str, object] = {}
    if pdf_report is not None:
        ex.update(pdf_report.to_metadata_dict())
    if used_legacy_ocr_hook:
        ex["non_pdf_empty_text_hook_invoked"] = True
        ex["non_pdf_empty_text_hook_note"] = (
            "Legacy OCR hook ran for non-PDF; repository OCR is PDF-first (hook may be empty)."
        )
    if ex:
        out["extraction"] = ex
    return out


async def run_ingestion_job(document_id: UUID) -> None:
    """Run parse -> metadata -> chunk -> embed -> index for one document."""
    session_factory = get_session_factory()
    settings = get_settings()
    async with session_factory() as session:
        documents_repo = DocumentsRepository(session)
        chunks_repo = ChunksRepository(session)
        embeddings_repo = EmbeddingsRepository(session)

        await documents_repo.update_status(document_id, "processing")
        record = await documents_repo.get_by_id(document_id)
        if record is None:
            return

        source_path = Path(record.storage_path)
        pdf_report: PdfExtractionReport | None = None
        used_legacy_hook = False
        try:
            if source_path.suffix.lower() == ".pdf":
                page_blocks, pdf_report = extract_pdf_pages_with_ocr(source_path, settings)
                parser_name = "pdf"
            else:
                parser_name, parser = resolve_parser(source_path)
                page_blocks = parser(source_path)
                if not any(text.strip() for _, text in page_blocks):
                    used_legacy_hook = True
                    page_blocks = run_ocr_fallback(source_path)

            metadata = extract_metadata(source_path, page_blocks)
            metadata = _merge_extraction_metadata(
                metadata,
                pdf_report,
                used_legacy_ocr_hook=used_legacy_hook,
            )

            chunks = chunk_page_blocks(
                page_blocks=page_blocks,
                source_name=source_path.name,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )

            if not chunks:
                parts = [
                    "No extractable text after parsing",
                ]
                if pdf_report and pdf_report.ocr_errors:
                    parts.append(f"OCR issues: {'; '.join(pdf_report.ocr_errors[:5])}")
                if pdf_report and not settings.ocr_enabled:
                    parts.append("OCR is disabled (OCR_ENABLED=false).")
                await documents_repo.update_status(
                    record.id,
                    "failed",
                    parser_used=parser_name,
                    metadata_json=metadata,
                    error_message=". ".join(parts) + ".",
                )
                return

            chunk_records = await chunks_repo.create_many(record.id, chunks)
            index_writer = IndexWriter(
                embeddings_repo=embeddings_repo,
                embedding_service=EmbeddingService(settings),
            )
            await index_writer.index_chunks(chunk_records)
            await documents_repo.update_status(
                record.id,
                "indexed",
                parser_used=parser_name,
                metadata_json=metadata,
            )
        except Exception as exc:  # noqa: BLE001
            await documents_repo.update_status(
                record.id,
                "failed",
                error_message=str(exc),
            )
