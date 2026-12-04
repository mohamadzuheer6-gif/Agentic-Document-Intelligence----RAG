"""Chunk repository functions."""

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.ingestion.chunking.chunker import ChunkResult
from app.storage.db.models import ChunkRecord


class ChunksRepository:
    """Persistence operations for chunk records."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_many(self, document_id: UUID, chunks: list[ChunkResult]) -> list[ChunkRecord]:
        """Persist chunk rows for a document."""
        records: list[ChunkRecord] = []
        for chunk in chunks:
            record = ChunkRecord(
                document_id=document_id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                source_name=chunk.source_name,
                page_number=chunk.page_number,
                start_char=chunk.start_char,
                end_char=chunk.end_char,
                metadata_json=chunk.metadata,
            )
            self._session.add(record)
            records.append(record)
        await self._session.commit()
        for record in records:
            await self._session.refresh(record)
        return records
