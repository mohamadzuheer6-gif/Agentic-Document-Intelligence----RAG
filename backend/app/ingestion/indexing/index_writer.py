"""Vector index writing orchestration."""

from app.ingestion.indexing.embedder import EmbeddingService
from app.storage.db.models import ChunkRecord
from app.storage.db.repositories.embeddings_repo import EmbeddingsRepository


class IndexWriter:
    """Generate and persist embeddings for chunks."""

    def __init__(self, embeddings_repo: EmbeddingsRepository, embedding_service: EmbeddingService) -> None:
        self._embeddings_repo = embeddings_repo
        self._embedding_service = embedding_service

    async def index_chunks(self, chunks: list[ChunkRecord]) -> None:
        """Embed and index each chunk with citation metadata."""
        for chunk in chunks:
            vector = await self._embedding_service.embed_text(chunk.content)
            await self._embeddings_repo.create(
                chunk_id=chunk.id,
                embedding_model=self._embedding_service._settings.embedding_model,
                vector=vector,
                metadata_json={
                    "source_name": chunk.source_name,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                },
            )
