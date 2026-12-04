"""Schemas for agent chat endpoint."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.api.schemas.query_requests import OperationType, TokenUsage
from app.retrieval.schemas import RetrievalResult


class ChatRequest(BaseModel):
    """User message and optional document scope for agent routing."""

    message: str = Field(min_length=1)
    document_ids: list[str] = Field(default_factory=list)
    thread_id: UUID | None = Field(
        default=None,
        description="Continue this server-side thread; omit to start a new thread for this turn.",
    )


class PipelineStep(BaseModel):
    """Single step in the agent trace for UI."""

    step: str
    detail: str
    tool: str | None = None


class ChatObservability(BaseModel):
    """Per-turn monitoring: cost, tokens, model, trace correlation, policy flags."""

    run_id: str
    status: Literal["success", "error", "blocked_budget", "pending_approval"]
    latency_ms: float
    model: str
    usage: TokenUsage
    cost_usd: float
    budget_remaining_usd: float | None = None
    budget_blocked: bool = False
    trace_id: str | None = None
    trace_url: str | None = None
    langsmith_project: str | None = Field(
        default=None,
        description="LangSmith project name (traces land under this project; trace_id is local run correlation).",
    )
    errors: list[str] = Field(default_factory=list)
    blocked_pending_approval: bool = False
    approval_required: bool = False


class ChatResponse(BaseModel):
    """Agent turn: routed operation, trace, result, and evidence."""

    thread_id: UUID = Field(description="Server thread this turn was persisted under.")
    message: str
    selected_operation: OperationType
    intent_reasoning: str | None = None
    steps: list[PipelineStep]
    execution_path: list[str] = Field(
        default_factory=list,
        description="Ordered labels for tracing UI; intent + LangGraph + optional approval.",
    )
    result: dict[str, object]
    retrieval: RetrievalResult
    observability: ChatObservability | None = None
    document_ids: list[str] = Field(default_factory=list)
    approval_id: str | None = Field(
        default=None,
        description="approval_requests.id when draft is persisted for HITL.",
    )
    pending_approval: bool = Field(
        default=False,
        description="True when run stopped at approval gate with persisted draft.",
    )
    payload_hash: str | None = Field(default=None, description="SHA-256 of canonical draft_action for audit.")
    agent_steps_log: list[str] = Field(
        default_factory=list,
        description="Internal tools executed in the bounded agent loop (initial retrieval excluded).",
    )


class ChatThreadCreateRequest(BaseModel):
    """Optional body for POST /chat/threads."""

    title: str | None = Field(default=None, max_length=512)


class ChatThreadSummary(BaseModel):
    """One row for GET /chat/threads."""

    thread_id: UUID
    title: str
    updated_at: datetime
    message_count: int = Field(ge=0, description="Approximate count of stored messages in the thread.")


class ChatThreadCreateResponse(BaseModel):
    """Response for POST /chat/threads."""

    thread_id: UUID
    title: str
    created_at: datetime


class ChatMessageOut(BaseModel):
    """One persisted message for thread replay."""

    id: UUID
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime
    run_id: str | None = None
    #: Present for assistant rows: full ``ChatResponse``-compatible dict for UI hydration.
    assistant_payload: dict[str, object] | None = None


class ThreadMessagesResponse(BaseModel):
    """GET /chat/threads/{id}/messages."""

    thread_id: UUID
    title: str
    messages: list[ChatMessageOut]
