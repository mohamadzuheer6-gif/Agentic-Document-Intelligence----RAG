"""Stage-2 reranking with Cohere."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

from app.core.config import Settings, get_settings
from app.retrieval.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _RerankDecision:
    index: int
    score: float


def _score_fallback(chunks: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
    ordered = sorted(chunks, key=lambda item: item.retrieval_score, reverse=True)
    out = ordered[:top_n]
    for chunk in out:
        chunk.rerank_score = chunk.retrieval_score
    return out


class CohereReranker:
    """Apply optional Cohere reranking over retrieved chunks."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    async def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Rerank chunks and return top-N with rerank scores."""
        if not chunks:
            return []

        top_n = min(self._settings.rerank_top_n, len(chunks))
        if not self._settings.cohere_api_key:
            return _score_fallback(chunks, top_n)

        payload = {
            "model": self._settings.cohere_rerank_model,
            "query": query,
            "documents": [chunk.content for chunk in chunks],
            "top_n": top_n,
        }
        headers = {
            "Authorization": f"Bearer {self._settings.cohere_api_key}",
            "Content-Type": "application/json",
        }
        timeout = httpx.Timeout(self._settings.cohere_rerank_timeout_seconds)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(
                    "https://api.cohere.com/v2/rerank", json=payload, headers=headers
                )
                response.raise_for_status()
                data = response.json()

            raw_results = data.get("results", [])
            decisions = [
                _RerankDecision(index=int(item["index"]), score=float(item["relevance_score"]))
                for item in raw_results
            ]
        except (
            httpx.RequestError,
            httpx.HTTPStatusError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
        ) as exc:
            logger.warning(
                "Cohere rerank failed (%s); using retrieval_score ordering for top_n=%s",
                exc,
                top_n,
            )
            return _score_fallback(chunks, top_n)

        if not decisions:
            logger.warning("Cohere rerank returned no results; using retrieval_score ordering")
            return _score_fallback(chunks, top_n)

        reranked: list[RetrievedChunk] = []
        for decision in decisions:
            selected = chunks[decision.index]
            selected.rerank_score = decision.score
            reranked.append(selected)
        return reranked
