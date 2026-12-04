"""LangGraph-backed query execution used by /query and /chat."""

from __future__ import annotations

from fastapi import HTTPException

from app.api.execution_path import query_execution_path
from app.api.schemas.query_requests import QueryRequest, QueryResponse, TokenUsage
from app.core.config import get_settings
from app.ingestion.indexing.embedder import EmbeddingService
from app.observability.cost_tracker import CostTracker
from app.orchestration.agent_loop import response_operation_type
from app.orchestration.graph import build_graph
from app.orchestration.state import GraphState
from app.orchestration.tools import OrchestrationTools
from app.retrieval.lexical_search import LexicalRetriever
from app.retrieval.reranker import CohereReranker
from app.retrieval.schemas import RetrievalResult
from app.retrieval.service import RetrievalService
from app.retrieval.vector_search import SemanticRetriever
from app.storage.db.session import get_session_factory


def _usage_cost_from_state(state: GraphState) -> tuple[TokenUsage, float]:
    u = TokenUsage(
        prompt_tokens=state.llm_prompt_tokens,
        completion_tokens=state.llm_completion_tokens,
        total_tokens=state.llm_total_tokens,
    )
    cost = CostTracker.estimate_cost_usd(state.llm_prompt_tokens, state.llm_completion_tokens)
    return u, cost


async def execute_graph_query(
    request: QueryRequest,
    *,
    injected_retrieval: RetrievalResult | None = None,
) -> QueryResponse:
    """Run the same LangGraph agent loop as ``/query`` / ``/chat``, with optional injected retrieval (benchmark isolated mode)."""
    if request.operation == "compare" and len(request.document_ids) < 2:
        raise HTTPException(status_code=400, detail="compare requires two document_ids")

    session_factory = get_session_factory()
    async with session_factory() as session:
        settings = get_settings()
        retriever = SemanticRetriever(session=session, embedding_service=EmbeddingService())
        reranker = CohereReranker()
        lexical = LexicalRetriever(session=session, settings=settings)
        retrieval_service = RetrievalService(
            retriever=retriever,
            reranker=reranker,
            lexical_retriever=lexical,
            settings=settings,
        )
        tools = OrchestrationTools(retrieval_service=retrieval_service)
        graph = build_graph(tools)
        initial = GraphState(
            query=request.query,
            operation=request.operation,
            document_ids=list(request.document_ids),
            agent_max_steps=settings.agent_max_internal_steps,
            injected_retrieval=injected_retrieval,
            conversation_history=request.conversation_history,
        )
        raw = await graph.ainvoke(initial)
        state = GraphState.model_validate(raw)

        if state.retrieval_result is None:
            raise HTTPException(status_code=500, detail="retrieval did not complete")

        if request.document_ids and not state.retrieval_result.top_chunks:
            raise HTTPException(status_code=404, detail="No retrieved chunks for selected document_ids")

        u, cost = _usage_cost_from_state(state)
        resolved_operation = response_operation_type(state)
        return QueryResponse(
            operation=resolved_operation,
            result=state.output,
            retrieval=state.retrieval_result,
            model=state.llm_model,
            usage=u,
            cost_usd=cost,
            execution_path=query_execution_path(
                operation_hint=request.operation,
                internal_steps=list(state.agent_steps_log),
            ),
            agent_steps_log=list(state.agent_steps_log),
        )


async def execute_query(request: QueryRequest) -> QueryResponse:
    """Run ask/summarize/compare/action-items/draft via compiled LangGraph (full DB retrieval)."""
    return await execute_graph_query(request, injected_retrieval=None)
