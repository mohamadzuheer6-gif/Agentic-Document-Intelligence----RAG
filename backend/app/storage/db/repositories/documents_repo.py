"""Document repository functions."""

from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.storage.db.models import DocumentRecord


class DocumentsRepository:
    """Persistence operations for document records."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        filename: str,
        content_type: str,
        storage_path: Path,
        checksum: str,
    ) -> DocumentRecord:
        """Create a new queued document record."""
        record = DocumentRecord(
            filename=filename,
            content_type=content_type,
            storage_path=str(storage_path),
            checksum=checksum,
            status="queued",
            metadata_json={},
        )
        self._session.add(record)
        await self._session.commit()
        await self._session.refresh(record)
        return record

    async def get_by_id(self, document_id: UUID) -> DocumentRecord | None:
        """Get a document by id."""
        result = await self._session.execute(
            select(DocumentRecord).where(DocumentRecord.id == document_id)
        )
        return result.scalar_one_or_none()

    async def list_recent(self, limit: int = 100) -> list[DocumentRecord]:
        """List recent document records."""
        result = await self._session.execute(
            select(DocumentRecord).order_by(DocumentRecord.updated_at.desc()).limit(limit)
        )
        return list(result.scalars().all())

    async def update_status(
        self,
        document_id: UUID,
        status: str,
        *,
        parser_used: str | None = None,
        metadata_json: dict[str, object] | None = None,
        error_message: str | None = None,
    ) -> None:
        """Update document status and optional payload fields."""
        record = await self.get_by_id(document_id)
        if record is None:
            return
        record.status = status
        if parser_used is not None:
            record.parser_used = parser_used
        if metadata_json is not None:
            record.metadata_json = metadata_json
        if error_message is not None:
            record.error_message = error_message
        record.updated_at = datetime.now(tz=UTC)
        await self._session.commit()
