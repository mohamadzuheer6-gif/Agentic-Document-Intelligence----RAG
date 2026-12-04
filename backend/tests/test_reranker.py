"""Tests for Cohere reranker resilience and score fallback."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.retrieval.reranker import CohereReranker
from app.retrieval.schemas import RetrievedChunk


def _chunk(content: str, score: float, idx: int = 0) -> RetrievedChunk:
    return RetrievedChunk(
        document_id="d1",
        chunk_id=f"c{idx}",
        source="s",
        page=1,
        chunk_index=idx,
        content=content,
        retrieval_score=score,
    )


def _settings(**overrides: object) -> SimpleNamespace:
    base = {
        "cohere_api_key": "test-key",
        "cohere_rerank_model": "rerank-v4.0-fast",
        "rerank_top_n": 2,
        "cohere_rerank_timeout_seconds": 120.0,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.mark.asyncio
async def test_rerank_read_timeout_falls_back_to_retrieval_scores() -> None:
    class _ClientCM:
        async def __aenter__(self) -> _ClientCM:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def post(self, *args: object, **kwargs: object) -> None:
            raise httpx.ReadTimeout("timed out")

    with patch("app.retrieval.reranker.httpx.AsyncClient", return_value=_ClientCM()):
        reranker = CohereReranker(_settings())
        chunks = [_chunk("a", 0.2, 0), _chunk("b", 0.9, 1), _chunk("c", 0.5, 2)]
        out = await reranker.rerank("q", chunks)

    assert len(out) == 2
    assert [c.chunk_id for c in out] == ["c1", "c2"]
    assert out[0].rerank_score == 0.9
    assert out[1].rerank_score == 0.5


@pytest.mark.asyncio
async def test_rerank_empty_api_results_falls_back() -> None:
    mock_response = AsyncMock()
    mock_response.raise_for_status = lambda: None
    mock_response.json = lambda: {"results": []}

    class _ClientCM:
        async def __aenter__(self) -> SimpleNamespace:
            return SimpleNamespace(post=AsyncMock(return_value=mock_response))

        async def __aexit__(self, *args: object) -> None:
            return None

    with patch("app.retrieval.reranker.httpx.AsyncClient", return_value=_ClientCM()):
        reranker = CohereReranker(_settings())
        chunks = [_chunk("low", 0.1, 0), _chunk("high", 0.8, 1)]
        out = await reranker.rerank("q", chunks)

    assert len(out) == 2
    assert out[0].content == "high"
    assert out[0].rerank_score == 0.8
