"""Tests for one-shot weak retrieval recovery in ``search_documents_node``."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.orchestration.nodes import search_documents_node
from app.orchestration.retrieval_recovery import (
    pick_better_retrieval,
    retrieval_is_weak,
    rewrite_for_retrieval,
)
from app.orchestration.state import GraphState
from app.orchestration.tool_contracts import SearchDocumentsOutput
from app.retrieval.schemas import Citation, EvidenceObject, RetrievedChunk, RetrievalResult
from tests.fixtures.retrieval_fixtures import sample_retrieved_chunks


def _result_from_chunks(query: str, chunks: list[RetrievedChunk]) -> RetrievalResult:
    citations = [
        Citation(source=c.source, page=c.page, chunk_id=c.chunk_id, score=float(c.retrieval_score))
        for c in chunks
    ]
    return RetrievalResult(query=query, top_chunks=chunks, evidence=EvidenceObject(citations=citations, retrieved_chunks=chunks))


def test_retrieval_is_weak_empty() -> None:
    r = RetrievalResult(
        query="q",
        top_chunks=[],
        evidence=EvidenceObject(citations=[], retrieved_chunks=[]),
    )
    assert retrieval_is_weak(r) is True


def test_retrieval_is_weak_strong_fixture() -> None:
    chunks = sample_retrieved_chunks()
    r = _result_from_chunks("revenue", chunks)
    assert retrieval_is_weak(r) is False


def test_pick_better_prefers_non_weak() -> None:
    weak = RetrievalResult(
        query="q",
        top_chunks=[],
        evidence=EvidenceObject(citations=[], retrieved_chunks=[]),
    )
    strong = _result_from_chunks("q", sample_retrieved_chunks())
    out, which = pick_better_retrieval(weak, strong)
    assert which == "second"
    assert out is strong


@pytest.mark.asyncio
async def test_search_documents_strong_first_no_second_retrieval(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    async def fake_search(inp: object) -> SearchDocumentsOutput:
        q = inp.query  # type: ignore[attr-defined]
        calls.append(q)
        chunks = sample_retrieved_chunks()
        return SearchDocumentsOutput(retrieval=_result_from_chunks(q, chunks))

    mock_rewrite = AsyncMock(return_value="should-not-be-used")
    monkeypatch.setattr("app.orchestration.nodes.rewrite_for_retrieval", mock_rewrite)

    tools = MagicMock()
    tools.search_documents = AsyncMock(side_effect=fake_search)

    state = GraphState(query="What is revenue?", operation="ask", document_ids=[])
    out = await search_documents_node(state, tools)  # type: ignore[arg-type]

    assert calls == ["What is revenue?"]
    assert out.retrieval_retry_used is False
    assert out.retrieval_recovery_log.get("weak_first") is False
    assert out.retrieval_recovery_log.get("retry_used") is False
    assert out.query == "What is revenue?"
    mock_rewrite.assert_not_called()


@pytest.mark.asyncio
async def test_search_documents_weak_triggers_rewrite_and_second_retrieval(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    async def fake_search(inp: object) -> SearchDocumentsOutput:
        q = inp.query  # type: ignore[attr-defined]
        calls.append(q)
        if q == "original":
            tiny = RetrievedChunk(
                document_id="d1",
                chunk_id="c1",
                source="s",
                page=1,
                chunk_index=0,
                content="x",
                retrieval_score=0.01,
                rerank_score=0.01,
                metadata={},
            )
            return SearchDocumentsOutput(retrieval=_result_from_chunks(q, [tiny]))
        chunks = sample_retrieved_chunks()
        return SearchDocumentsOutput(retrieval=_result_from_chunks(q, chunks))

    monkeypatch.setattr(
        "app.orchestration.nodes.rewrite_for_retrieval",
        AsyncMock(return_value="rewritten search line"),
    )

    tools = MagicMock()
    tools.search_documents = AsyncMock(side_effect=fake_search)

    state = GraphState(query="original", operation="ask", document_ids=[], conversation_history=None)
    out = await search_documents_node(state, tools)  # type: ignore[arg-type]

    assert calls == ["original", "rewritten search line"]
    assert out.retrieval_retry_used is True
    assert out.retrieval_recovery_log.get("weak_first") is True
    assert out.retrieval_recovery_log.get("retry_used") is True
    assert out.query == "original"
    assert out.retrieval_query == "rewritten search line"


@pytest.mark.asyncio
async def test_search_documents_weak_both_no_third_call(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def tiny_result(q: str) -> RetrievalResult:
        tiny = RetrievedChunk(
            document_id="d1",
            chunk_id="c1",
            source="s",
            page=1,
            chunk_index=0,
            content="y",
            retrieval_score=0.01,
            rerank_score=0.01,
            metadata={},
        )
        return _result_from_chunks(q, [tiny])

    async def fake_search(inp: object) -> SearchDocumentsOutput:
        q = inp.query  # type: ignore[attr-defined]
        calls.append(q)
        return SearchDocumentsOutput(retrieval=tiny_result(q))

    monkeypatch.setattr(
        "app.orchestration.nodes.rewrite_for_retrieval",
        AsyncMock(return_value="second line"),
    )

    tools = MagicMock()
    tools.search_documents = AsyncMock(side_effect=fake_search)

    state = GraphState(query="weakq", operation="ask", document_ids=[])
    await search_documents_node(state, tools)  # type: ignore[arg-type]

    assert len(calls) == 2
    assert calls[0] == "weakq"
    assert calls[1] == "second line"


@pytest.mark.asyncio
async def test_subsequent_search_skips_recovery() -> None:
    calls: list[str] = []

    async def fake_search(inp: object) -> SearchDocumentsOutput:
        q = inp.query  # type: ignore[attr-defined]
        calls.append(q)
        chunks = sample_retrieved_chunks()
        return SearchDocumentsOutput(retrieval=_result_from_chunks(q, chunks))

    tools = MagicMock()
    tools.search_documents = AsyncMock(side_effect=fake_search)

    state = GraphState(
        query="q1",
        operation="ask",
        document_ids=[],
        retrieval_recovery_pending=False,
    )
    await search_documents_node(state, tools)  # type: ignore[arg-type]

    assert calls == ["q1"]


def test_cache_key_differs_for_rewritten_query() -> None:
    from app.core.cache import CacheService

    k1 = CacheService.make_key("hello", None)
    k2 = CacheService.make_key("hello rewritten", None)
    assert k1 != k2


@pytest.mark.asyncio
async def test_rewrite_for_retrieval_heuristic_without_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(
        "app.orchestration.retrieval_recovery.get_settings",
        lambda: SimpleNamespace(openai_api_key="", generation_model="gpt-4o"),
    )
    out = await rewrite_for_retrieval(
        user_query="refund policy",
        conversation_history="[User]: What about EU?\n[Assistant]: Not sure.",
    )
    assert "refund" in out.lower()
