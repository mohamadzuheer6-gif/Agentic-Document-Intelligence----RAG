"""Schemas for query and analysis endpoints."""

from typing import Literal

from pydantic import BaseModel, Field

from app.retrieval.schemas import RetrievalResult

OperationType = Literal[
    "ask",
    "summarize",
    "compare",
    "action_items",
    "draft_external_action",
]


class QueryRequest(BaseModel):
    """Request payload for analysis operations."""

    operation: OperationType
    query: str
    document_ids: list[str] = Field(default_factory=list)
    #: Optional prior dialogue (``/chat`` only). ``/query`` callers omit; retrieval still uses ``query``.
    conversation_history: str | None = Field(
        default=None,
        description="Bounded prior user/assistant turns for planner and generation; not used for embedding.",
    )


class TokenUsage(BaseModel):
    """OpenAI-style token counts for one or more model calls."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class QueryResponse(BaseModel):
    """Response payload with operation result and evidence."""

    operation: OperationType
    result: dict[str, object]
    retrieval: RetrievalResult
    model: str | None = None
    usage: TokenUsage | None = None
    cost_usd: float | None = None
    execution_path: list[str] = Field(
        default_factory=list,
        description="Ordered labels for tracing UI; reflects LangGraph runtime for this query.",
    )
    agent_steps_log: list[str] = Field(
        default_factory=list,
        description="Internal tools executed in the bounded agent loop (initial retrieval excluded).",
    )
