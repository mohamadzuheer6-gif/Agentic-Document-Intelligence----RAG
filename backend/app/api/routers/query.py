"""Query and analysis endpoints."""

import time
from uuid import uuid4

from fastapi import APIRouter, HTTPException

from app.api.execution_path import query_execution_path
from app.api.query_execution import execute_query
from app.api.schemas.query_requests import QueryRequest, QueryResponse
from app.core.config import get_settings
from app.evaluation.online_sampling import maybe_record_online_eval_sample
from app.observability.tracing import traceable_chain

router = APIRouter()


@router.post("", response_model=QueryResponse, summary="Run analysis operation on documents")
async def run_query(request: QueryRequest) -> QueryResponse:
    """Run ask/summarize/compare/action-items/draft operation over retrieved evidence."""
    return await _run_query_impl(request)


@traceable_chain(
    "query_turn",
    exceptions_to_handle=(HTTPException,),
)
async def _run_query_impl(request: QueryRequest) -> QueryResponse:
    run_id = str(uuid4())
    settings = get_settings()
    t0 = time.perf_counter()
    qres = await execute_query(request)
    latency_ms = (time.perf_counter() - t0) * 1000
    exec_path = query_execution_path(
        operation_hint=request.operation,
        internal_steps=list(qres.agent_steps_log),
    )
    await maybe_record_online_eval_sample(
        settings=settings,
        run_id=run_id,
        query_text=request.query,
        operation=str(qres.operation),
        result=qres.result,
        retrieval=qres.retrieval,
        execution_path=exec_path,
        latency_ms=round(latency_ms, 2),
        cost_usd=float(qres.cost_usd or 0.0),
        usage=qres.usage,
        source_route="query",
    )
    return qres
