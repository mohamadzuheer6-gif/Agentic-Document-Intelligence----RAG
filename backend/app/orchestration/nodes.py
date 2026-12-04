"""LangGraph node functions (runtime path for document operations)."""

from __future__ import annotations

import logging

from app.orchestration.generation import GenerationResult
from app.orchestration.retrieval_recovery import (
    pick_better_retrieval,
    retrieval_is_weak,
    rewrite_for_retrieval,
)
from app.orchestration.retrieval_utils import filter_retrieval_by_document_ids
from app.orchestration.state import GraphState
from app.orchestration.tool_contracts import (
    CompareDocumentsInput,
    DraftExternalActionInput,
    ExtractActionItemsInput,
    SearchDocumentsInput,
    SummarizeDocumentInput,
)
from app.orchestration.tools import OrchestrationTools

_log = logging.getLogger(__name__)


def _accumulate_llm(state: GraphState, gen: GenerationResult) -> GraphState:
    """Sum token usage across multiple planner/generation calls in one graph run."""
    state.llm_model = gen.model
    state.llm_prompt_tokens += gen.prompt_tokens
    state.llm_completion_tokens += gen.completion_tokens
    state.llm_total_tokens += gen.total_tokens
    return state


async def search_documents_node(state: GraphState, tools: OrchestrationTools) -> GraphState:
    if state.injected_retrieval is not None:
        state.retrieval_result = filter_retrieval_by_document_ids(
            state.injected_retrieval.model_copy(deep=True),
            state.document_ids,
        )
        state.retrieval_recovery_pending = False
        return state

    if not state.retrieval_recovery_pending:
        result = await tools.search_documents(
            SearchDocumentsInput(query=state.query, document_ids=state.document_ids)
        )
        state.retrieval_result = filter_retrieval_by_document_ids(result.retrieval, state.document_ids)
        return state

    state.retrieval_recovery_pending = False

    result1 = await tools.search_documents(
        SearchDocumentsInput(query=state.query, document_ids=state.document_ids)
    )
    first = filter_retrieval_by_document_ids(result1.retrieval, state.document_ids)
    weak_first = retrieval_is_weak(first)
    recovery_log: dict[str, object] = {
        "weak_first": weak_first,
        "retry_used": False,
        "selected": "first",
        "rewritten_query": None,
        "original_query": state.query,
    }

    if not weak_first:
        state.retrieval_result = first
        state.retrieval_recovery_log = recovery_log
        _log.info(
            "retrieval_recovery: weak_first=%s retry_used=%s selected=%s",
            weak_first,
            False,
            "first",
        )
        return state

    rewritten = await rewrite_for_retrieval(
        user_query=state.query,
        conversation_history=state.conversation_history,
    )
    state.retrieval_query = rewritten
    recovery_log["rewritten_query"] = rewritten

    if rewritten.strip().lower() == state.query.strip().lower():
        state.retrieval_result = first
        state.retrieval_recovery_log = recovery_log
        _log.info(
            "retrieval_recovery: weak_first=%s retry_skipped_same_query selected=%s",
            weak_first,
            "first",
        )
        return state

    result2 = await tools.search_documents(
        SearchDocumentsInput(query=rewritten, document_ids=state.document_ids)
    )
    second = filter_retrieval_by_document_ids(result2.retrieval, state.document_ids)
    state.retrieval_retry_used = True
    recovery_log["retry_used"] = True
    recovery_log["weak_second"] = retrieval_is_weak(second)

    chosen, which = pick_better_retrieval(first, second)
    state.retrieval_result = chosen
    recovery_log["selected"] = which
    state.retrieval_recovery_log = recovery_log

    _log.info(
        "retrieval_recovery: weak_first=%s retry_used=%s selected=%s rewritten=%r",
        weak_first,
        True,
        which,
        rewritten[:200],
    )
    return state


async def ask_documents_node(state: GraphState, tools: OrchestrationTools) -> GraphState:
    if state.retrieval_result is None:
        return state
    result_dict, gen = await tools.ask_documents(
        state.query,
        state.retrieval_result,
        artifact_context=state.agent_accumulated_context or None,
        conversation_history=state.conversation_history,
    )
    state.output = result_dict
    return _accumulate_llm(state, gen)


async def summarize_document_node(state: GraphState, tools: OrchestrationTools) -> GraphState:
    if state.retrieval_result is None:
        return state
    result, gen = await tools.summarize_document(
        SummarizeDocumentInput(
            query=state.query,
            retrieval=state.retrieval_result,
            artifact_context=state.agent_accumulated_context or None,
            conversation_history=state.conversation_history,
        )
    )
    state.output = result.model_dump()
    return _accumulate_llm(state, gen)


async def compare_documents_node(state: GraphState, tools: OrchestrationTools) -> GraphState:
    if state.retrieval_result is None:
        return state
    result, gen = await tools.compare_documents(
        CompareDocumentsInput(
            query=state.query,
            retrieval=state.retrieval_result,
            artifact_context=state.agent_accumulated_context or None,
            conversation_history=state.conversation_history,
        )
    )
    state.output = result.model_dump()
    return _accumulate_llm(state, gen)


async def extract_action_items_node(state: GraphState, tools: OrchestrationTools) -> GraphState:
    if state.retrieval_result is None:
        return state
    result, gen = await tools.extract_action_items(
        ExtractActionItemsInput(
            query=state.query,
            retrieval=state.retrieval_result,
            artifact_context=state.agent_accumulated_context or None,
            conversation_history=state.conversation_history,
        )
    )
    state.output = result.model_dump()
    return _accumulate_llm(state, gen)


async def draft_external_action_node(state: GraphState, tools: OrchestrationTools) -> GraphState:
    if state.retrieval_result is None:
        return state
    result, gen = await tools.draft_external_action(
        DraftExternalActionInput(
            query=state.query,
            retrieval=state.retrieval_result,
            artifact_context=state.agent_accumulated_context or None,
            conversation_history=state.conversation_history,
        )
    )
    state.output = result.model_dump()
    state.external_action_draft = result.draft
    return _accumulate_llm(state, gen)
