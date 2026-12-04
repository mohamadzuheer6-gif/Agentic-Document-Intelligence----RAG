"""Budget guard and cache-first retrieval tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.budget import BudgetExceededError, BudgetGuard
from app.observability.cost_tracker import CostTracker
from app.retrieval.schemas import RetrievedChunk
from app.retrieval.service import RetrievalService


class FakeCache:
    def __init__(self) -> None:
        self._store: dict[tuple[str, tuple[str, ...] | None], RetrievalResult] = {}

    async def get(self, query: str, document_ids: list[str] | None = None) -> RetrievalResult | None:
        key = (query, tuple(sorted(document_ids)) if document_ids else None)
        return self._store.get(key)

    async def set(self, query: str, value: RetrievalResult, document_ids: list[str] | None = None) -> None:
        key = (query, tuple(sorted(document_ids)) if document_ids else None)
        self._store[key] = value


class FakeRetriever:
    def __init__(self) -> None:
        self.calls = 0

    async def retrieve(
        self, query: str, *, document_ids: list[str] | None = None, top_k: int | None = None
    ) -> list:
        self.calls += 1
        _ = (document_ids, top_k)
        return [
            RetrievedChunk(
                document_id="doc-1",
                chunk_id="chunk-1",
                source="report.pdf",
                page=1,
                chunk_index=0,
                content=f"content for {query}",
                retrieval_score=0.9,
                rerank_score=None,
                metadata={"source_name": "report.pdf", "page_number": 1},
            )
        ]


class FakeLexicalEmpty:
    """Lexical leg returns no rows (fusion degrades to vector-only ranks)."""

    def __init__(self) -> None:
        self.calls = 0

    async def retrieve(
        self, query: str, *, document_ids: list[str] | None = None, top_k: int | None = None
    ) -> list:
        self.calls += 1
        _ = (query, document_ids, top_k)
        return []


class FakeReranker:
    async def rerank(self, query: str, chunks: list) -> list:
        _ = query
        chunks[0].rerank_score = 0.95
        return chunks


class FakeCostTracker:
    def estimate_tokens(self, text: str) -> int:
        return max(1, len(text.split()))

    def estimate_cost_usd(self, tokens_in: int, tokens_out: int) -> float:
        return (tokens_in + tokens_out) * 0.000005

    def log_event(self, operation: str, tokens_in: int, tokens_out: int, usd_cost: float) -> None:
        _ = (operation, tokens_in, tokens_out, usd_cost)

    def total_spend(self) -> float:
        return 0.0


class OverBudgetGuard:
    def ensure_within_budget(self, projected_increment_usd: float) -> None:
        _ = projected_increment_usd
        raise BudgetExceededError("Budget exceeded")


@pytest.mark.asyncio
async def test_cache_first_skips_retriever_on_second_call() -> None:
    retriever = FakeRetriever()
    service = RetrievalService(
        retriever=retriever,  # type: ignore[arg-type]
        reranker=FakeReranker(),  # type: ignore[arg-type]
        lexical_retriever=FakeLexicalEmpty(),
        cache=FakeCache(),  # type: ignore[arg-type]
        tracker=FakeCostTracker(),  # type: ignore[arg-type]
        budget_guard=BudgetGuard(FakeCostTracker()),  # type: ignore[arg-type]
    )

    first = await service.retrieve("alpha query")
    second = await service.retrieve("alpha query")

    assert first.query == "alpha query"
    assert second.query == "alpha query"
    assert retriever.calls == 1


@pytest.mark.asyncio
async def test_cache_distinguishes_document_scope() -> None:
    """Same query with different document_ids must not share cache entries."""
    retriever = FakeRetriever()
    service = RetrievalService(
        retriever=retriever,  # type: ignore[arg-type]
        reranker=FakeReranker(),  # type: ignore[arg-type]
        lexical_retriever=FakeLexicalEmpty(),
        cache=FakeCache(),  # type: ignore[arg-type]
        tracker=FakeCostTracker(),  # type: ignore[arg-type]
        budget_guard=BudgetGuard(FakeCostTracker()),  # type: ignore[arg-type]
    )

    await service.retrieve("alpha query", document_ids=["aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"])
    await service.retrieve("alpha query", document_ids=["bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"])

    assert retriever.calls == 2


@pytest.mark.asyncio
async def test_budget_guard_fails_gracefully_before_compute() -> None:
    retriever = FakeRetriever()
    service = RetrievalService(
        retriever=retriever,  # type: ignore[arg-type]
        reranker=FakeReranker(),  # type: ignore[arg-type]
        lexical_retriever=FakeLexicalEmpty(),
        cache=FakeCache(),  # type: ignore[arg-type]
        tracker=FakeCostTracker(),  # type: ignore[arg-type]
        budget_guard=OverBudgetGuard(),  # type: ignore[arg-type]
    )

    with pytest.raises(BudgetExceededError):
        await service.retrieve("expensive query")
    assert retriever.calls == 0


def test_cost_tracker_jsonl_integration(tmp_path: Path) -> None:
    from app.core.config import Settings

    settings = Settings(COST_LOG_PATH=tmp_path / "cost_log.jsonl")
    tracker = CostTracker(settings=settings)
    tracker.log_event("retrieval", tokens_in=10, tokens_out=20, usd_cost=0.05)
    tracker.log_event("retrieval", tokens_in=5, tokens_out=10, usd_cost=0.02)
    assert tracker.total_spend() == pytest.approx(0.07)
