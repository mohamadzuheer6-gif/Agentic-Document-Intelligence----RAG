"""Embedding repository functions."""

from math import sqrt
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.storage.db.models import EmbeddingRecord


class EmbeddingsRepository:
    """Persistence operations for embedding rows."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        chunk_id: UUID,
        embedding_model: str,
        vector: list[float],
        metadata_json: dict[str, object],
    ) -> EmbeddingRecord:
        """Persist one chunk embedding."""
        norm = sqrt(sum(component * component for component in vector))
        record = EmbeddingRecord(
            chunk_id=chunk_id,
            embedding_model=embedding_model,
            vector=vector,
            metadata_json=metadata_json,
            norm=norm,
        )
        self._session.add(record)
        await self._session.commit()
        await self._session.refresh(record)
        return record
