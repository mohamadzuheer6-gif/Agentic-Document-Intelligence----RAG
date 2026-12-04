"""Bounded internal tool planner for the LangGraph agent loop (closed tool set only)."""

from __future__ import annotations

import json
from typing import Final

from openai import AsyncOpenAI

from app.api.schemas.query_requests import OperationType, TokenUsage
from app.core.config import Settings, get_settings
from app.orchestration.external_intent import infer_internal_operation_from_query, query_implies_external_delivery
from app.orchestration.state import GraphState

INTERNAL_TOOLS: Final[frozenset[str]] = frozenset(
    {
        "search_documents",
        "ask_documents",
        "summarize_document",
        "compare_documents",
        "extract_action_items",
        "draft_external_action",
        "finish",
    }
)

_PLAN_JSON_SCHEMA_WITH_DRAFT = (
    '{"next_tool":"search_documents|ask_documents|summarize_document|compare_documents|'
    'extract_action_items|draft_external_action|finish",'
    '"reasoning":"one short sentence"}'
)

_PLAN_JSON_SCHEMA_NO_DRAFT = (
    '{"next_tool":"search_documents|ask_documents|summarize_document|compare_documents|'
    'extract_action_items|finish",'
    '"reasoning":"one short sentence"}'
)


def _usage_from_response(response: object) -> TokenUsage | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    pt = getattr(usage, "prompt_tokens", None)
    ct = getattr(usage, "completion_tokens", None)
    tt = getattr(usage, "total_tokens", None)
    if pt is None and ct is None:
        return None
    pi = int(pt or 0)
    ci = int(ct or 0)
    ti = int(tt or 0) if tt else pi + ci
    return TokenUsage(prompt_tokens=pi, completion_tokens=ci, total_tokens=ti)


def safe_operation_hint_to_internal_tool(state: GraphState) -> str:
    """Map API/intent hint to an internal tool, never ``draft_external_action`` without external intent."""
    op = state.operation
    if op == "draft_external_action" and not query_implies_external_delivery(state.query):
        op = infer_internal_operation_from_query(state.query, len(state.document_ids))
    return operation_hint_to_internal_tool(op, len(state.document_ids))


def operation_hint_to_internal_tool(operation: OperationType, num_document_ids: int) -> str:
    """Map API / intent operation hint to a single internal tool name."""
    if operation == "compare" and num_document_ids < 2:
        return "ask_documents"
    mapping: dict[OperationType, str] = {
        "ask": "ask_documents",
        "summarize": "summarize_document",
        "compare": "compare_documents",
        "action_items": "extract_action_items",
        "draft_external_action": "draft_external_action",
    }
    return mapping[operation]


def _heuristic_plan(state: GraphState) -> tuple[str, str, TokenUsage | None]:
    """Single internal step from operation hint, then finish (no OpenAI key)."""
    if state.agent_steps_log:
        return "finish", "heuristic: one bounded step completed", None
    tool = safe_operation_hint_to_internal_tool(state)
    return tool, "heuristic: operation hint without planner LLM", None


async def plan_next_internal_tool(
    state: GraphState,
    settings: Settings | None = None,
) -> tuple[str, str, TokenUsage | None]:
    """
    Choose the next internal tool or ``finish`` from the approved closed set.

    External Slack/Monday execution is never a tool option; only ``draft_external_action``.
    """
    settings = settings or get_settings()
    if not settings.openai_api_key:
        return _heuristic_plan(state)

    allow_draft = query_implies_external_delivery(state.query)
    compare_ok = len(state.document_ids) >= 2
    steps_so_far = ", ".join(state.agent_steps_log) if state.agent_steps_log else "(none)"
    schema = _PLAN_JSON_SCHEMA_WITH_DRAFT if allow_draft else _PLAN_JSON_SCHEMA_NO_DRAFT
    draft_rules = (
        "- Use draft_external_action ONLY when the user explicitly asked to send/post/push/prepare "
        "content for Slack, Monday.com, or a similar external system (not for internal-only analysis).\n"
        "- After draft_external_action the graph stops; choose it only as the final step when external "
        "delivery was truly requested.\n"
        if allow_draft
        else (
            "- NEVER choose draft_external_action. The user query has no Slack/Monday/external posting intent; "
            "only internal document tools are allowed.\n"
        )
    )
    system = (
        "You are a bounded planner for an enterprise document intelligence workflow.\n"
        "Choose exactly ONE next internal tool from the approved list, OR finish.\n"
        "Rules:\n"
        "- You NEVER send messages to Slack or Monday; there is no such tool.\n"
        f"{draft_rules}"
        "- Run only tools that help the user query; prefer minimal steps.\n"
        "- If the user needs multiple internal steps (e.g. summarize then extract action items), "
        "do one tool per plan call; you will be invoked again after execution.\n"
        "- Use compare_documents ONLY when at least two document_ids are selected "
        f"(current count: {len(state.document_ids)}).\n"
        "- search_documents re-runs hybrid retrieval (vector + full-text, fused) if the query scope should change.\n"
        f"- Operation hint from API/intent (soft): {state.operation}\n"
        f"- Internal steps already executed: {steps_so_far}\n"
        f"- Max internal executions remaining before hard stop: {max(0, state.agent_max_steps - state.agent_step_count)}\n"
        f"Return ONLY valid JSON: {schema}\n"
    )
    history_prefix = ""
    if state.conversation_history and state.conversation_history.strip():
        history_prefix = (
            "Prior conversation in this thread (resolve pronouns; choose tools for the latest user query):\n"
            f"{state.conversation_history.strip()}\n\n"
        )
    user = (
        f"{history_prefix}"
        f"User query:\n{state.query}\n\n"
        f"Planner memory (prior artifacts):\n{state.agent_accumulated_context.strip() or '(empty)'}\n"
    )
    client = AsyncOpenAI(api_key=settings.openai_api_key)
    response = await client.chat.completions.create(
        model=settings.generation_model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )
    text = response.choices[0].message.content or "{}"
    usage = _usage_from_response(response)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return _heuristic_plan(state)

    raw = str(parsed.get("next_tool", "finish")).strip()
    reasoning = str(parsed.get("reasoning", "")).strip() or "planner"
    if raw not in INTERNAL_TOOLS:
        return "finish", reasoning + " (invalid tool coerced to finish)", usage
    if raw == "compare_documents" and not compare_ok:
        return (
            "ask_documents",
            reasoning + " (compare unavailable: fewer than two document_ids)",
            usage,
        )
    if raw == "draft_external_action" and not allow_draft:
        if state.agent_steps_log:
            return "finish", reasoning + " (draft disallowed: no external-delivery intent)", usage
        raw = safe_operation_hint_to_internal_tool(state)
        reasoning = reasoning + " (draft disallowed: mapped to internal hint)"
    return raw, reasoning, usage
