"""LangGraph state schema."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.api.schemas.query_requests import OperationType
from app.retrieval.schemas import RetrievalResult


class ExternalActionDraft(BaseModel):
    """Proposed external action draft, not executed."""

    target_system: str
    title: str
    body: str
    approval_required: bool = True


class GraphState(BaseModel):
    """Canonical runtime state passed through LangGraph nodes."""

    query: str
    operation: OperationType
    document_ids: list[str] = Field(default_factory=list)
    #: When set (benchmark / tests), ``search_documents_node`` uses this instead of vector DB retrieval.
    injected_retrieval: RetrievalResult | None = None
    #: Bounded prior /chat turns (chronological text block); not used for embedding retrieval.
    conversation_history: str | None = None
    #: Last query string used for an optional second vector search (rewrite path); ``state.query`` unchanged.
    retrieval_query: str | None = None
    #: True only after a second ``search_documents``/retrieve with a rewritten query actually ran.
    retrieval_retry_used: bool = False
    #: When True, the next ``search_documents_node`` may run weak-detection + one rewrite + one retry.
    retrieval_recovery_pending: bool = True
    #: Debug / observability: weak_first, retry_used, selected, rewritten_query, weak_second, etc.
    retrieval_recovery_log: dict[str, object] = Field(default_factory=dict)
    retrieval_result: RetrievalResult | None = None
    output: dict[str, object] = Field(default_factory=dict)
    external_action_draft: ExternalActionDraft | None = None
    llm_model: str | None = None
    llm_prompt_tokens: int = 0
    llm_completion_tokens: int = 0
    llm_total_tokens: int = 0
    # Bounded multi-step agent loop (LangGraph): plan → execute until stop.
    agent_max_steps: int = 8
    agent_step_count: int = 0
    agent_steps_log: list[str] = Field(default_factory=list)
    agent_accumulated_context: str = ""
    agent_planner_reasoning: str | None = None
    pending_internal_tool: str | None = None
    plan_chose_finish: bool = False
    agent_stop_after_step: bool = False
