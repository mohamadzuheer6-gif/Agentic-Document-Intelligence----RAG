"""Agent chat: intent routing + same retrieval/generation pipeline as /query."""

from __future__ import annotations

import time
from uuid import UUID, uuid4

from fastapi import APIRouter, Body, HTTPException

from app.api.chat_approval import (
    draft_action_from_result,
    evidence_envelope,
    infer_target_from_message,
    payload_hash,
)
from app.api.execution_path import chat_budget_blocked_execution_path, chat_execution_path
from app.api.query_execution import execute_query
from app.api.schemas.chat_requests import (
    ChatMessageOut,
    ChatObservability,
    ChatRequest,
    ChatResponse,
    ChatThreadCreateRequest,
    ChatThreadCreateResponse,
    ChatThreadSummary,
    PipelineStep,
    ThreadMessagesResponse,
)
from app.api.schemas.query_requests import QueryRequest, TokenUsage
from app.core.budget import BudgetExceededError
from app.core.config import get_settings
from app.domain.chat_memory import ChatTurn, assistant_reply_excerpt, build_conversation_context
from app.evaluation.online_sampling import maybe_record_online_eval_sample
from app.observability.cost_tracker import CostTracker
from app.observability.tracing import traceable_chain
from app.orchestration.intent_router import classify_intent
from app.retrieval.schemas import EvidenceObject, RetrievalResult
from app.storage.db.models import ChatMessageRecord
from app.storage.db.repositories.approvals_repo import ApprovalsRepository
from app.storage.db.repositories.chat_repo import ChatRepository
from app.storage.db.session import get_session_factory

router = APIRouter()


def _merge_usage(a: TokenUsage | None, b: TokenUsage | None) -> TokenUsage:
    out = TokenUsage()
    for u in (a, b):
        if u:
            out.prompt_tokens += u.prompt_tokens
            out.completion_tokens += u.completion_tokens
            out.total_tokens += u.total_tokens
    return out


def _empty_retrieval(message: str) -> RetrievalResult:
    return RetrievalResult(
        query=message,
        top_chunks=[],
        evidence=EvidenceObject(citations=[], retrieved_chunks=[]),
    )


def _history_from_prior_rows(
    prior: list[ChatMessageRecord],
    *,
    max_chars: int,
    max_turns: int,
) -> str:
    turns: list[ChatTurn] = []
    for row in prior:
        if row.role not in ("user", "assistant"):
            continue
        turns.append(ChatTurn(role=row.role, text=row.content))
    return build_conversation_context(turns, max_chars=max_chars, max_turns=max_turns)


async def _resolve_thread_head(
    request: ChatRequest,
) -> tuple[UUID, list[ChatMessageRecord]]:
    """Create or load thread and return (thread_id, prior messages before this turn)."""
    session_factory = get_session_factory()
    async with session_factory() as session:
        repo = ChatRepository(session)
        if request.thread_id is None:
            thread = await repo.create_thread("Conversation")
            tid = thread.id
            snippet = request.message.strip().replace("\n", " ")
            if len(snippet) > 120:
                snippet = snippet[:117] + "…"
            if snippet:
                await repo.maybe_set_title(tid, snippet)
            return tid, []
        thread = await repo.get_thread(request.thread_id)
        if thread is None:
            raise HTTPException(status_code=404, detail="chat thread not found")
        prior = await repo.list_messages_chronological(request.thread_id)
        return thread.id, prior


async def _persist_chat_messages(
    thread_id: UUID,
    request: ChatRequest,
    response: ChatResponse,
    *,
    run_id: str,
) -> None:
    """Append user + assistant rows for this completed turn."""
    session_factory = get_session_factory()
    async with session_factory() as session:
        repo = ChatRepository(session)
        await repo.add_message(
            thread_id,
            role="user",
            content=request.message,
            metadata_json={"document_ids": list(request.document_ids)},
            run_id=None,
        )
        await repo.add_message(
            thread_id,
            role="assistant",
            content=assistant_reply_excerpt(response.result),
            metadata_json={"chat_response": response.model_dump(mode="json")},
            run_id=run_id,
        )


@router.get("/threads", response_model=list[ChatThreadSummary], summary="List recent chat threads")
async def list_chat_threads(limit: int = 50) -> list[ChatThreadSummary]:
    """Return recent threads with message counts (server-side source of truth)."""
    session_factory = get_session_factory()
    async with session_factory() as session:
        repo = ChatRepository(session)
        rows = await repo.list_thread_summaries(min(limit, 100))
        return [
            ChatThreadSummary(
                thread_id=t.id,
                title=t.title,
                updated_at=t.updated_at,
                message_count=c,
            )
            for t, c in rows
        ]


@router.post(
    "/threads",
    response_model=ChatThreadCreateResponse,
    summary="Create an empty chat thread",
)
async def create_chat_thread(
    body: ChatThreadCreateRequest | None = Body(default=None),
) -> ChatThreadCreateResponse:
    """Start a new conversation without sending a message yet (optional UX)."""
    title = (body.title if body and body.title else "Conversation")[:512]
    session_factory = get_session_factory()
    async with session_factory() as session:
        repo = ChatRepository(session)
        thread = await repo.create_thread(title)
        return ChatThreadCreateResponse(
            thread_id=thread.id,
            title=thread.title,
            created_at=thread.created_at,
        )


@router.get(
    "/threads/{thread_id}/messages",
    response_model=ThreadMessagesResponse,
    summary="Load persisted messages for a thread",
)
async def get_thread_messages(thread_id: UUID) -> ThreadMessagesResponse:
    """Hydrate UI from Postgres (ordered chronologically)."""
    session_factory = get_session_factory()
    async with session_factory() as session:
        repo = ChatRepository(session)
        thread = await repo.get_thread(thread_id)
        if thread is None:
            raise HTTPException(status_code=404, detail="chat thread not found")
        rows = await repo.list_messages_chronological(thread_id)
        out: list[ChatMessageOut] = []
        for m in rows:
            payload = None
            if m.role == "assistant":
                raw = m.metadata_json.get("chat_response")
                if isinstance(raw, dict):
                    payload = raw
            out.append(
                ChatMessageOut(
                    id=m.id,
                    role=m.role,  # type: ignore[arg-type]
                    content=m.content,
                    created_at=m.created_at,
                    run_id=m.run_id,
                    assistant_payload=payload,
                )
            )
        return ThreadMessagesResponse(thread_id=thread.id, title=thread.title, messages=out)


@router.post("", response_model=ChatResponse, summary="Chat turn with automatic tool selection")
async def chat_turn(request: ChatRequest) -> ChatResponse:
    """Thin route; body is traced as one LangSmith chain when configured."""
    return await _chat_turn_impl(request)


@traceable_chain(
    "chat_turn",
    exceptions_to_handle=(HTTPException,),
)
async def _chat_turn_impl(request: ChatRequest) -> ChatResponse:
    """
    Classify intent, run retrieval + selected tool, return trace for UI.

    Flow: resolve thread → prior history → intent → execute_query (LangGraph) → persist messages.
    """
    run_id = str(uuid4())
    t0 = time.perf_counter()
    settings = get_settings()

    thread_id, prior_messages = await _resolve_thread_head(request)
    history_str = _history_from_prior_rows(
        prior_messages,
        max_chars=settings.chat_history_max_chars,
        max_turns=settings.chat_history_max_turns,
    )
    history_opt = history_str if history_str else None

    steps: list[PipelineStep] = []
    steps.append(
        PipelineStep(
            step="user_message",
            detail=request.message[:500] + ("…" if len(request.message) > 500 else ""),
            tool=None,
        )
    )

    operation, reasoning, intent_usage = await classify_intent(
        request.message,
        request.document_ids,
        conversation_history=history_opt,
    )
    steps.append(
        PipelineStep(
            step="intent_classification",
            detail=reasoning,
            tool="classify_intent",
        )
    )

    steps.append(
        PipelineStep(
            step="search_documents",
            detail="Hybrid retrieval (pgvector + full-text, fused) + rerank + evidence",
            tool="search_documents",
        )
    )

    qreq = QueryRequest(
        operation=operation,
        query=request.message,
        document_ids=request.document_ids,
        conversation_history=history_opt,
    )
    steps.append(
        PipelineStep(
            step="generation",
            detail=f"LLM tool: {operation}",
            tool=operation,
        )
    )

    try:
        qres = await execute_query(qreq)
    except BudgetExceededError:  # pragma: no cover - exercised via integration
        latency_ms = (time.perf_counter() - t0) * 1000
        merged = _merge_usage(intent_usage, None)
        cost = CostTracker.estimate_cost_usd(merged.prompt_tokens, merged.completion_tokens)
        tracker = CostTracker()
        total_spent = tracker.total_spend()
        trace_url = "https://smith.langchain.com/" if settings.langsmith_api_key else None
        ls_proj = settings.langsmith_project if settings.langsmith_api_key else None
        blocked = ChatResponse(
            thread_id=thread_id,
            message=request.message,
            selected_operation=operation,
            intent_reasoning=reasoning,
            steps=steps,
            execution_path=chat_budget_blocked_execution_path(),
            result={
                "error": "budget_blocked",
                "detail": "Retrieval or pipeline blocked: hard budget would be exceeded.",
            },
            retrieval=_empty_retrieval(request.message),
            document_ids=list(request.document_ids),
            observability=ChatObservability(
                run_id=run_id,
                status="blocked_budget",
                latency_ms=round(latency_ms, 2),
                model=settings.generation_model,
                usage=merged,
                cost_usd=round(cost, 8),
                budget_remaining_usd=round(max(0.0, settings.hard_budget_usd - total_spent), 6),
                budget_blocked=True,
                trace_id=run_id,
                trace_url=trace_url,
                langsmith_project=ls_proj,
                errors=["Budget guard blocked retrieval or generation."],
            ),
        )
        await _persist_chat_messages(thread_id, request, blocked, run_id=run_id)
        return blocked

    approval_id: str | None = None
    payload_hash_hex: str | None = None
    pending_approval_flag = False

    if qres.operation == "draft_external_action":
        try:
            da = draft_action_from_result(qres.result)
            da = infer_target_from_message(request.message, da)
            inner = qres.result.get("draft")
            if isinstance(inner, dict):
                inner.update(da)
            ph = payload_hash(da)
            ev = evidence_envelope(run_id, request, qres, ph)
            session_factory = get_session_factory()
            async with session_factory() as session:
                repo = ApprovalsRepository(session)
                record = await repo.create(draft_action_json=da, evidence_json=ev)
            approval_id = str(record.id)
            payload_hash_hex = ph
            pending_approval_flag = True
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Could not persist approval for external draft: {exc}",
            ) from exc
        steps.append(
            PipelineStep(
                step="approval_gate",
                detail="Pending human approval — draft saved (approval_requests)",
                tool="persist_approval",
            )
        )

    steps.append(
        PipelineStep(
            step="complete",
            detail="Retrieval and generation finished",
            tool=None,
        )
    )

    merged = _merge_usage(intent_usage, qres.usage)
    cost = CostTracker.estimate_cost_usd(merged.prompt_tokens, merged.completion_tokens)
    CostTracker().log_event(
        operation=f"chat:{run_id}",
        tokens_in=merged.prompt_tokens,
        tokens_out=merged.completion_tokens,
        usd_cost=cost,
    )
    tracker = CostTracker()
    total_spent = tracker.total_spend()
    latency_ms = (time.perf_counter() - t0) * 1000

    exec_path_labels = chat_execution_path(
        operation_hint=operation,
        internal_steps=qres.agent_steps_log,
        approval_saved=pending_approval_flag,
    )
    await maybe_record_online_eval_sample(
        settings=settings,
        run_id=run_id,
        query_text=request.message,
        operation=str(qres.operation),
        result=qres.result,
        retrieval=qres.retrieval,
        execution_path=exec_path_labels,
        latency_ms=round(latency_ms, 2),
        cost_usd=round(cost, 8),
        usage=merged,
        source_route="chat",
    )

    approval_required = qres.operation == "draft_external_action"
    trace_url = "https://smith.langchain.com/" if settings.langsmith_api_key else None
    ls_proj = settings.langsmith_project if settings.langsmith_api_key else None

    exec_status = "pending_approval" if pending_approval_flag else "success"

    observability = ChatObservability(
        run_id=run_id,
        status=exec_status,
        latency_ms=round(latency_ms, 2),
        model=qres.model or settings.generation_model,
        usage=merged,
        cost_usd=round(cost, 8),
        budget_remaining_usd=round(max(0.0, settings.hard_budget_usd - total_spent), 6),
        budget_blocked=False,
        trace_id=run_id,
        trace_url=trace_url,
        langsmith_project=ls_proj,
        blocked_pending_approval=approval_required,
        approval_required=approval_required,
    )

    response = ChatResponse(
        thread_id=thread_id,
        message=request.message,
        selected_operation=qres.operation,
        intent_reasoning=reasoning,
        steps=steps,
        execution_path=exec_path_labels,
        result=qres.result,
        retrieval=qres.retrieval,
        document_ids=list(request.document_ids),
        observability=observability,
        approval_id=approval_id,
        pending_approval=pending_approval_flag,
        payload_hash=payload_hash_hex,
        agent_steps_log=list(qres.agent_steps_log),
    )
    await _persist_chat_messages(thread_id, request, response, run_id=run_id)
    return response
