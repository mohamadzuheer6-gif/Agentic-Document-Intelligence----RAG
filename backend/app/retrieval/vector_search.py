"""Semantic retrieval via pgvector similarity search."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.ingestion.indexing.embedder import EmbeddingService
from app.retrieval.schemas import RetrievedChunk


class SemanticRetriever:
    """Query pgvector index and return top-K chunks."""

    def __init__(
        self,
        session: AsyncSession,
        embedding_service: EmbeddingService,
        settings: Settings | None = None,
    ) -> None:
        self._session = session
        self._embedding_service = embedding_service
        self._settings = settings or get_settings()

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve semantically similar chunks.

        When ``document_ids`` is non-empty, search is restricted to those documents only.
        Otherwise the previous global top-K behavior applies (any chunk may rank).
        """
        query_vector = await self._embedding_service.embed_text(query)
        vector_literal = "[" + ",".join(f"{value:.12f}" for value in query_vector) + "]"
        limit = top_k or self._settings.retrieval_top_k
        base_select = """
            SELECT
                c.document_id::text AS document_id,
                c.id::text AS chunk_id,
                c.source_name AS source_name,
                c.page_number AS page_number,
                c.chunk_index AS chunk_index,
                c.content AS content,
                c.metadata_json AS metadata_json,
                1 - (e.vector <=> CAST(:query_vector AS vector)) AS retrieval_score
            FROM chunk_embeddings e
            JOIN chunks c ON c.id = e.chunk_id
        """
        if document_ids:
            statement = text(
                base_select
                + """
            WHERE c.document_id IN :doc_ids
            ORDER BY e.vector <=> CAST(:query_vector AS vector)
            LIMIT :limit
            """
            ).bindparams(bindparam("doc_ids", expanding=True, type_=PG_UUID(as_uuid=True)))
            params = {
                "query_vector": vector_literal,
                "limit": limit,
                "doc_ids": [UUID(d) for d in document_ids],
            }
        else:
            statement = text(
                base_select
                + """
            ORDER BY e.vector <=> CAST(:query_vector AS vector)
            LIMIT :limit
            """
            )
            params = {"query_vector": vector_literal, "limit": limit}
        result = await self._session.execute(statement, params)
        rows = result.mappings().all()
        return [
            RetrievedChunk(
                document_id=row["document_id"],
                chunk_id=row["chunk_id"],
                source=row["source_name"],
                page=row["page_number"],
                chunk_index=row["chunk_index"],
                content=row["content"],
                retrieval_score=float(row["retrieval_score"]),
                metadata=row["metadata_json"] or {},
            )
            for row in rows
        ]
