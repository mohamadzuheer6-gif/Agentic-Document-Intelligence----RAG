"""Document API request/response models."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel


class DocumentUploadResponse(BaseModel):
    """Response after accepting an upload for ingestion."""

    document_id: UUID
    status: str


class DocumentStatusResponse(BaseModel):
    """Response for document processing status."""

    document_id: UUID
    filename: str
    status: str
    parser_used: str | None
    metadata: dict[str, object]
    error_message: str | None
    updated_at: datetime
