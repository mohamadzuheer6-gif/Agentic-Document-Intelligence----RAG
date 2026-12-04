"""Retrieval service composition."""

from __future__ import annotations

from app.core.budget import BudgetExceededError, BudgetGuard
from app.core.cache import CacheService
from app.core.config import Settings, get_settings
from app.observability.cost_tracker import CostTracker
from app.observability.tracing import traceable_run_type
from app.retrieval.evidence_builder import build_evidence
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.lexical_search import LexicalRetriever
from app.retrieval.reranker import CohereReranker
from app.retrieval.schemas import RetrievalResult
from app.retrieval.vector_search import SemanticRetriever


class RetrievalService:
    """Hybrid retrieval: dense vector + PostgreSQL FTS, RRF fusion, then a single rerank pass."""

    def __init__(
        self,
        retriever: SemanticRetriever,
        reranker: CohereReranker,
        *,
        lexical_retriever: LexicalRetriever,
        cache: CacheService | None = None,
        tracker: CostTracker | None = None,
        budget_guard: BudgetGuard | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._retriever = retriever
        self._lexical_retriever = lexical_retriever
        self._reranker = reranker
        self._cache = cache or CacheService()
        self._tracker = tracker or CostTracker()
        self._budget_guard = budget_guard or BudgetGuard(self._tracker)
        self._settings = settings or get_settings()

    @traceable_run_type(run_type="chain", name="retrieval_service_retrieve")
    async def retrieve(self, query: str, *, document_ids: list[str] | None = None) -> RetrievalResult:
        """Retrieve via vector + lexical top_k, RRF (cap ``2 * top_k``), rerank, evidence; cache-first.

        ``retrieval_score`` on fused chunks is normalized RRF before reranking.
        """
        scope = document_ids if document_ids else None
        cached = await self._cache.get(query, scope)
        if cached is not None:
            _langsmith_tag_cache_hit(True)
            return cached

        tokens_in = self._tracker.estimate_tokens(query)
        projected = self._tracker.estimate_cost_usd(tokens_in=tokens_in, tokens_out=120)
        self._budget_guard.ensure_within_budget(projected)

        top_k = self._settings.retrieval_top_k
        vec_chunks = await self._retriever.retrieve(query, document_ids=document_ids, top_k=top_k)
        lex_chunks = await self._lexical_retriever.retrieve(query, document_ids=document_ids, top_k=top_k)
        stage1_chunks = reciprocal_rank_fusion(
            [vec_chunks, lex_chunks],
            max_candidates=2 * top_k,
        )

        stage2_chunks = await self._reranker.rerank(query, stage1_chunks)
        evidence = build_evidence(stage2_chunks)
        result = RetrievalResult(query=query, top_chunks=stage2_chunks, evidence=evidence)

        tokens_out = self._tracker.estimate_tokens(
            " ".join(chunk.content[:200] for chunk in stage2_chunks)
        )
        usd_cost = self._tracker.estimate_cost_usd(tokens_in=tokens_in, tokens_out=tokens_out)
        self._tracker.log_event(
            operation="retrieval",
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            usd_cost=usd_cost,
        )
        await self._cache.set(query, result, scope)
        _langsmith_tag_cache_hit(False)
        return result


def _langsmith_tag_cache_hit(hit: bool) -> None:
    """Annotate the active retrieval span so LangSmith latency stats are interpretable (cache vs live)."""
    try:
        from langsmith.run_helpers import set_run_metadata

        set_run_metadata(retrieval_cache_hit=hit)
    except Exception:
        return
