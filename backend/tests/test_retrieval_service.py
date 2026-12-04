"""Retrieval service tests."""

from __future__ import annotations

import pytest

from app.retrieval.reranker import CohereReranker
from app.retrieval.schemas import RetrievedChunk
from app.retrieval.service import RetrievalService
from app.retrieval.vector_search import SemanticRetriever
from tests.fixtures.retrieval_fixtures import sample_retrieved_chunks


class FakeRetriever(SemanticRetriever):
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks

    async def retrieve(
        self, query: str, *, top_k: int | None = None, document_ids: list[str] | None = None
    ) -> list[RetrievedChunk]:
        assert query
        _ = document_ids
        if top_k is not None:
            return self._chunks[:top_k]
        return self._chunks


class FakeReranker(CohereReranker):
    async def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        assert query
        for index, chunk in enumerate(chunks):
            chunk.rerank_score = 1.0 - (index * 0.1)
        return chunks


class FakeCache:
    def __init__(self) -> None:
        self.store: dict[tuple[object, ...], object] = {}

    async def get(self, query: str, document_ids: list[str] | None = None) -> object | None:
        key = (query, tuple(document_ids) if document_ids else None)
        return self.store.get(key)

    async def set(self, query: str, value: object, document_ids: list[str] | None = None) -> None:
        key = (query, tuple(document_ids) if document_ids else None)
        self.store[key] = value


class FakeLexicalEmpty:
    async def retrieve(
        self, query: str, *, document_ids: list[str] | None = None, top_k: int | None = None
    ) -> list[RetrievedChunk]:
        _ = (query, document_ids, top_k)
        return []


class FakeTracker:
    def estimate_tokens(self, text: str) -> int:
        return max(1, len(text.split()))

    def estimate_cost_usd(self, tokens_in: int, tokens_out: int) -> float:
        return (tokens_in + tokens_out) * 0.000001

    def log_event(self, operation: str, tokens_in: int, tokens_out: int, usd_cost: float) -> None:
        _ = (operation, tokens_in, tokens_out, usd_cost)

    def total_spend(self) -> float:
        return 0.0


class FakeBudget:
    def ensure_within_budget(self, projected_increment_usd: float) -> None:
        _ = projected_increment_usd


@pytest.mark.asyncio
async def test_retrieval_service_returns_evidence_rich_output() -> None:
    """Service should return top chunks and citations with scores/source/page."""
    retriever = FakeRetriever(sample_retrieved_chunks())
    reranker = FakeReranker()
    service = RetrievalService(
        retriever=retriever,
        reranker=reranker,
        lexical_retriever=FakeLexicalEmpty(),
        cache=FakeCache(),  # type: ignore[arg-type]
        tracker=FakeTracker(),  # type: ignore[arg-type]
        budget_guard=FakeBudget(),  # type: ignore[arg-type]
    )

    result = await service.retrieve("What changed in financial performance?")

    assert result.query.startswith("What changed")
    assert len(result.top_chunks) == 2
    assert len(result.evidence.citations) == 2
    first = result.evidence.citations[0]
    assert first.source == "report_a.pdf"
    assert first.page == 2
    assert first.chunk_id == "chunk-1"
    assert first.score == 1.0


@pytest.mark.asyncio
async def test_retrieval_service_preserves_retrieved_chunks_schema() -> None:
    """Retrieved chunk schema should contain retrieval and rerank signals."""
    retriever = FakeRetriever(sample_retrieved_chunks())
    reranker = FakeReranker()
    service = RetrievalService(
        retriever=retriever,
        reranker=reranker,
        lexical_retriever=FakeLexicalEmpty(),
        cache=FakeCache(),  # type: ignore[arg-type]
        tracker=FakeTracker(),  # type: ignore[arg-type]
        budget_guard=FakeBudget(),  # type: ignore[arg-type]
    )

    result = await service.retrieve("Show evidence")
    chunk = result.evidence.retrieved_chunks[0]

    assert chunk.document_id == "doc-1"
    assert chunk.page == 2
    assert chunk.chunk_index == 0
    assert chunk.retrieval_score > 0
    assert chunk.rerank_score is not None
    assert chunk.metadata["source_name"] == "report_a.pdf"
