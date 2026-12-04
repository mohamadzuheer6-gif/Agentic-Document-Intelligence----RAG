"""Document upload and status endpoints."""

from __future__ import annotations

import hashlib
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile, status

from app.api.schemas.document_requests import DocumentStatusResponse, DocumentUploadResponse
from app.core.config import get_settings
from app.ingestion.pipeline import run_ingestion_job
from app.storage.db.repositories.documents_repo import DocumentsRepository
from app.storage.db.session import get_session_factory

router = APIRouter()

_SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".xlsx"}


@router.post(
    "",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload document for ingestion",
    description="Accepts PDF/DOCX/TXT/XLSX and starts async ingestion pipeline.",
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
) -> DocumentUploadResponse:
    """Accept uploaded document and queue async ingestion."""
    settings = get_settings()
    if file.filename is None:
        raise HTTPException(status_code=400, detail="filename is required")

    filename = Path(file.filename).name
    extension = Path(filename).suffix.lower()
    if extension not in _SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"unsupported file type: {extension}")

    upload_dir = settings.upload_dir
    upload_dir.mkdir(parents=True, exist_ok=True)
    stored_path = upload_dir / filename
    raw_bytes = await file.read()
    stored_path.write_bytes(raw_bytes)
    checksum = hashlib.sha256(raw_bytes).hexdigest()

    session_factory = get_session_factory()
    async with session_factory() as session:
        repository = DocumentsRepository(session)
        record = await repository.create(
            filename=filename,
            content_type=file.content_type or "application/octet-stream",
            storage_path=stored_path,
            checksum=checksum,
        )

    background_tasks.add_task(run_ingestion_job, record.id)
    return DocumentUploadResponse(document_id=record.id, status=record.status)


@router.get(
    "",
    response_model=list[DocumentStatusResponse],
    summary="List recent documents",
    description="Returns recent uploaded documents with processing state.",
)
async def list_documents() -> list[DocumentStatusResponse]:
    """List recent document processing records."""
    session_factory = get_session_factory()
    async with session_factory() as session:
        repository = DocumentsRepository(session)
        records = await repository.list_recent()
        return [
            DocumentStatusResponse(
                document_id=record.id,
                filename=record.filename,
                status=record.status,
                parser_used=record.parser_used,
                metadata=record.metadata_json,
                error_message=record.error_message,
                updated_at=record.updated_at,
            )
            for record in records
        ]


@router.get(
    "/{document_id}",
    response_model=DocumentStatusResponse,
    summary="Get document processing status",
    description="Returns queued/processing/indexed/failed status and parser metadata.",
)
async def get_document_status(document_id: UUID) -> DocumentStatusResponse:
    """Return processing status for one uploaded document."""
    session_factory = get_session_factory()
    async with session_factory() as session:
        repository = DocumentsRepository(session)
        record = await repository.get_by_id(document_id)
        if record is None:
            raise HTTPException(status_code=404, detail="document not found")
        return DocumentStatusResponse(
            document_id=record.id,
            filename=record.filename,
            status=record.status,
            parser_used=record.parser_used,
            metadata=record.metadata_json,
            error_message=record.error_message,
            updated_at=record.updated_at,
        )
