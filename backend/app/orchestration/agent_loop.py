"""Bounded plan → execute loop over approved internal tools (no external dispatch)."""

from __future__ import annotations

from langgraph.graph import END

from app.api.schemas.query_requests import OperationType
from app.core.config import get_settings
from app.orchestration.nodes import (
    ask_documents_node,
    compare_documents_node,
    draft_external_action_node,
    extract_action_items_node,
    search_documents_node,
    summarize_document_node,
)
from app.orchestration.external_intent import query_implies_external_delivery
from app.orchestration.planner import plan_next_internal_tool, safe_operation_hint_to_internal_tool
from app.orchestration.state import GraphState
from app.orchestration.tools import OrchestrationTools

_MAX_ARTIFACT_CHARS = 6000


def merge_step_output(base: dict[str, object], step: dict[str, object]) -> dict[str, object]:
    """Merge a new tool payload into the session result (union; combine action_items)."""
    out = dict(base)
    for k, v in step.items():
        if k == "action_items" and isinstance(out.get("action_items"), list) and isinstance(v, list):
            merged = list(out["action_items"]) + list(v)
            out[k] = list(dict.fromkeys(merged))
        else:
            out[k] = v
    return out


def _append_snippet(state: GraphState, label: str, text: str) -> None:
    clip = text[:2400].strip()
    if not clip:
        return
    block = f"\n--- {label} ---\n{clip}\n"
    acc = state.agent_accumulated_context + block
    if len(acc) > _MAX_ARTIFACT_CHARS:
        state.agent_accumulated_context = acc[-_MAX_ARTIFACT_CHARS:]
    else:
        state.agent_accumulated_context = acc


def _refresh_artifact_context(state: GraphState, tool: str) -> None:
    o = state.output
    if tool == "ask_documents" and "answer" in o:
        _append_snippet(state, "answer", str(o["answer"]))
    elif tool == "summarize_document" and "summary" in o:
        _append_snippet(state, "summary", str(o["summary"]))
    elif tool == "compare_documents" and "comparison" in o:
        _append_snippet(state, "comparison", str(o["comparison"]))
    elif tool == "extract_action_items" and "action_items" in o:
        items = o["action_items"]
        if isinstance(items, list):
            _append_snippet(state, "action_items", "\n".join(str(x) for x in items[:40]))
    elif tool == "draft_external_action":
        d = o.get("draft")
        if isinstance(d, dict):
            title = str(d.get("title", ""))
            body = str(d.get("body", ""))
            _append_snippet(state, "external_draft", f"{title}\n{body}")


async def plan_internal_node(state: GraphState, tools: OrchestrationTools) -> GraphState:
    _ = tools
    settings = get_settings()
    tool, reasoning, usage = await plan_next_internal_tool(state, settings)
    if usage:
        state.llm_prompt_tokens += usage.prompt_tokens
        state.llm_completion_tokens += usage.completion_tokens
        state.llm_total_tokens += usage.total_tokens
        state.llm_model = settings.generation_model
    state.agent_planner_reasoning = reasoning
    if tool == "finish" and not state.agent_steps_log:
        tool = safe_operation_hint_to_internal_tool(state)
    if tool == "finish":
        state.plan_chose_finish = True
        state.pending_internal_tool = None
    else:
        state.plan_chose_finish = False
        state.pending_internal_tool = tool
    return state


def route_after_plan(state: GraphState) -> object:
    if state.plan_chose_finish:
        return END
    return "execute_internal"


async def execute_internal_node(state: GraphState, tools: OrchestrationTools) -> GraphState:
    tool = state.pending_internal_tool
    state.pending_internal_tool = None
    if not tool:
        return state

    if tool == "draft_external_action" and not query_implies_external_delivery(state.query):
        state.agent_stop_after_step = True
        return state

    state.agent_step_count += 1
    state.agent_steps_log.append(tool)

    snapshot = dict(state.output)

    if tool == "search_documents":
        await search_documents_node(state, tools)
    elif tool == "ask_documents":
        await ask_documents_node(state, tools)
        state.output = merge_step_output(snapshot, state.output)
    elif tool == "summarize_document":
        await summarize_document_node(state, tools)
        state.output = merge_step_output(snapshot, state.output)
    elif tool == "compare_documents":
        if len(state.document_ids) < 2:
            await ask_documents_node(state, tools)
            state.output = merge_step_output(snapshot, state.output)
        else:
            await compare_documents_node(state, tools)
            state.output = merge_step_output(snapshot, state.output)
    elif tool == "extract_action_items":
        await extract_action_items_node(state, tools)
        state.output = merge_step_output(snapshot, state.output)
    elif tool == "draft_external_action":
        await draft_external_action_node(state, tools)
        state.output = merge_step_output(snapshot, state.output)
        state.agent_stop_after_step = True
    else:
        # Unknown tool name — safe no-op
        state.agent_stop_after_step = True

    if tool != "search_documents":
        _refresh_artifact_context(state, tool)

    if state.agent_step_count >= state.agent_max_steps:
        state.agent_stop_after_step = True

    return state


def route_after_execute(state: GraphState) -> object:
    if state.agent_stop_after_step or state.agent_step_count >= state.agent_max_steps:
        return END
    return "plan_internal"


def response_operation_type(state: GraphState) -> OperationType:
    """Map executed internal tools to the API ``operation`` field (chat + /query)."""
    if query_implies_external_delivery(state.query) and (
        "draft_external_action" in state.agent_steps_log or state.external_action_draft is not None
    ):
        return "draft_external_action"
    tool_to_op: dict[str, OperationType] = {
        "ask_documents": "ask",
        "summarize_document": "summarize",
        "compare_documents": "compare",
        "extract_action_items": "action_items",
    }
    for step in reversed(state.agent_steps_log):
        if step in tool_to_op:
            return tool_to_op[step]
    return state.operation
