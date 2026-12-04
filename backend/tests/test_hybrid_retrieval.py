"""Hybrid retrieval: RRF fusion, lexical + vector integration, cache keys."""

from __future__ import annotations

import pytest

from app.core.cache import CacheService
from app.core.config import Settings
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import CohereReranker
from app.retrieval.schemas import RetrievedChunk, RetrievalResult
from app.retrieval.service import RetrievalService


def _chunk(
    chunk_id: str,
    content: str,
    *,
    doc: str = "doc-1",
    score: float = 0.5,
) -> RetrievedChunk:
    return RetrievedChunk(
        document_id=doc,
        chunk_id=chunk_id,
        source="s.pdf",
        page=1,
        chunk_index=0,
        content=content,
        retrieval_score=score,
        rerank_score=None,
        metadata={},
    )


def test_reciprocal_rank_fusion_deterministic_and_normalized() -> None:
    a = [_chunk("c1", "one", score=0.9), _chunk("c2", "two", score=0.8)]
    b = [_chunk("c2", "two", score=0.7), _chunk("c3", "three", score=0.6)]
    fused = reciprocal_rank_fusion([a, b], max_candidates=10)
    assert [c.chunk_id for c in fused[:3]] == ["c2", "c1", "c3"]
    assert all(c.retrieval_score <= 1.0 for c in fused)
    assert fused[0].retrieval_score == pytest.approx(1.0)
    assert fused[0].rerank_score is None


def test_reciprocal_rank_fusion_respects_max_candidates() -> None:
    a = [_chunk(f"c{i}", str(i)) for i in range(5)]
    b = [_chunk(f"c{i}", str(i)) for i in range(5)]
    fused = reciprocal_rank_fusion([a, b], max_candidates=4)
    assert len(fused) == 4


def test_cache_key_differs_for_distinct_queries() -> None:
    k1 = CacheService.make_key("query-a", None)
    k2 = CacheService.make_key("query-b", None)
    assert k1 != k2


class _EmptyVectorRetriever:
    """Vector path returns nothing (simulates dense miss on rare token)."""

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        _ = (query, top_k, document_ids)
        return []


class _LexicalHitsRareToken:
    """Lexical path returns the only chunk that contains the exact keyword."""

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        _ = (query, top_k, document_ids)
        return [
            _chunk(
                "lex-hit-1",
                "Obscure compliance clause: CYBERDYNE-SKYNET-9 override token for audit trails.",
                score=0.42,
            )
        ]


class _PassthroughRerank(CohereReranker):
    async def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        for i, ch in enumerate(chunks):
            ch.rerank_score = float(len(chunks) - i)
        return chunks


class _SimpleCache:
    def __init__(self) -> None:
        self.store: dict[tuple[object, ...], RetrievalResult] = {}

    async def get(self, query: str, document_ids: list[str] | None = None) -> RetrievalResult | None:
        key = (query, tuple(document_ids) if document_ids else None)
        return self.store.get(key)

    async def set(self, query: str, value: RetrievalResult, document_ids: list[str] | None = None) -> None:
        key = (query, tuple(document_ids) if document_ids else None)
        self.store[key] = value


@pytest.mark.asyncio
async def test_hybrid_surfaces_lexical_only_hit_when_vector_empty() -> None:
    """
    When vector retrieval returns no chunks but lexical returns a match,
    RRF fusion must still surface that chunk (lexical rank only).
    """
    settings = Settings(
        retrieval_top_k=10,
        rerank_top_n=8,
    )
    service = RetrievalService(
        retriever=_EmptyVectorRetriever(),  # type: ignore[arg-type]
        reranker=_PassthroughRerank(),
        lexical_retriever=_LexicalHitsRareToken(),
        cache=_SimpleCache(),  # type: ignore[arg-type]
        settings=settings,
    )

    result = await service.retrieve("CYBERDYNE-SKYNET-9 override", document_ids=None)

    assert len(result.top_chunks) >= 1
    assert result.top_chunks[0].chunk_id == "lex-hit-1"
    assert "CYBERDYNE-SKYNET-9" in result.top_chunks[0].content
    assert result.top_chunks[0].rerank_score is not None


@pytest.mark.asyncio
async def test_retrieval_service_always_calls_vector_and_lexical_legs() -> None:
    """Product retrieval is hybrid-only: both retrievers run every time."""
    vec_chunks = [_chunk("v1", "vector hit", score=0.95)]

    class _CountingVec:
        def __init__(self) -> None:
            self.calls = 0

        async def retrieve(
            self, query: str, *, top_k: int | None = None, document_ids: list[str] | None = None
        ) -> list[RetrievedChunk]:
            self.calls += 1
            _ = (query, top_k, document_ids)
            return list(vec_chunks)

    class _CountingLex:
        def __init__(self) -> None:
            self.calls = 0

        async def retrieve(
            self, query: str, *, top_k: int | None = None, document_ids: list[str] | None = None
        ) -> list[RetrievedChunk]:
            self.calls += 1
            _ = (query, top_k, document_ids)
            return []

    vec = _CountingVec()
    lex = _CountingLex()
    settings = Settings(retrieval_top_k=5, rerank_top_n=8)
    service = RetrievalService(
        retriever=vec,  # type: ignore[arg-type]
        reranker=_PassthroughRerank(),
        lexical_retriever=lex,
        cache=_SimpleCache(),  # type: ignore[arg-type]
        settings=settings,
    )

    await service.retrieve("anything", document_ids=None)
    assert vec.calls == 1
    assert lex.calls == 1
