"""PostgreSQL full-text (lexical) retrieval over chunk content."""

from __future__ import annotations

import logging
from uuid import UUID

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.retrieval.schemas import RetrievedChunk

logger = logging.getLogger(__name__)

# FTS config for chunk bodies; ``simple`` is tokenizer-friendly for mixed text / identifiers.
FTS_CONFIG = "simple"


def _lexical_sql_core(use_websearch: bool) -> str:
    ts_func = "websearch_to_tsquery" if use_websearch else "plainto_tsquery"
    return f"""
            SELECT
                c.document_id::text AS document_id,
                c.id::text AS chunk_id,
                c.source_name AS source_name,
                c.page_number AS page_number,
                c.chunk_index AS chunk_index,
                c.content AS content,
                c.metadata_json AS metadata_json,
                ts_rank_cd(
                    to_tsvector('{FTS_CONFIG}', coalesce(c.content, '')),
                    {ts_func}('{FTS_CONFIG}', :query_text)
                ) AS lexical_rank
            FROM chunks c
            WHERE to_tsvector('{FTS_CONFIG}', coalesce(c.content, ''))
              @@ {ts_func}('{FTS_CONFIG}', :query_text)
            """


def _rows_to_chunks(rows: list[object]) -> list[RetrievedChunk]:
    out: list[RetrievedChunk] = []
    for row in rows:
        m = row["metadata_json"]
        md = dict(m) if isinstance(m, dict) else {}
        md["retrieval_source"] = "lexical"
        out.append(
            RetrievedChunk(
                document_id=row["document_id"],
                chunk_id=row["chunk_id"],
                source=row["source_name"],
                page=row["page_number"],
                chunk_index=row["chunk_index"],
                content=row["content"],
                retrieval_score=float(row["lexical_rank"] or 0.0),
                rerank_score=None,
                metadata=md,
            )
        )
    return out


class LexicalRetriever:
    """Top-K lexical retrieval using PostgreSQL FTS + ``ts_rank_cd``."""

    def __init__(self, session: AsyncSession, settings: Settings | None = None) -> None:
        self._session = session
        self._settings = settings or get_settings()

    async def _run(
        self,
        q: str,
        limit: int,
        document_ids: list[str] | None,
        *,
        use_websearch: bool,
    ) -> list[RetrievedChunk]:
        tail = """
            ORDER BY lexical_rank DESC
            LIMIT :limit
            """
        if document_ids:
            statement = text(
                _lexical_sql_core(use_websearch)
                + " AND c.document_id IN :doc_ids "
                + tail
            ).bindparams(bindparam("doc_ids", expanding=True, type_=PG_UUID(as_uuid=True)))
            params: dict[str, object] = {
                "query_text": q,
                "limit": limit,
                "doc_ids": [UUID(d) for d in document_ids],
            }
        else:
            statement = text(_lexical_sql_core(use_websearch) + tail)
            params = {"query_text": q, "limit": limit}

        result = await self._session.execute(statement, params)
        return _rows_to_chunks(result.mappings().all())

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        q = (query or "").strip()
        if not q:
            return []

        limit = top_k or self._settings.retrieval_top_k
        try:
            return await self._run(q, limit, document_ids, use_websearch=True)
        except SQLAlchemyError as exc:
            logger.warning(
                "lexical retrieval websearch_to_tsquery path failed, falling back to plainto_tsquery: %s",
                exc,
            )
            return await self._run(q, limit, document_ids, use_websearch=False)
