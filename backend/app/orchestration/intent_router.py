"""Semantic / heuristic routing from user message to analysis operation."""

from __future__ import annotations

import json

from openai import AsyncOpenAI

from app.api.schemas.query_requests import OperationType, TokenUsage
from app.core.config import Settings, get_settings
from app.orchestration.external_intent import infer_internal_operation_from_query, query_implies_external_delivery


def _summarize_and_external_send(message: str) -> bool:
    """True when user asks for a summary AND sending/posting externally in one turn."""
    lower = message.lower()
    hebrew = message
    has_summarize = any(k in lower for k in ("summarize", "summary", "tl;dr", "tldr", "brief", "overview")) or any(
        x in hebrew for x in ("סיכום", "תקציר", "סכם", "בקצרה")
    )
    has_external = any(
        k in lower for k in ("slack", "monday", "send", "dispatch", "post to", "post it")
    ) or any(x in hebrew for x in ("סלאק", "מאנדיי", "שלח", "שליחה", "טיוטה לשליחה"))
    return has_summarize and has_external


def _intent_user_block(message: str, conversation_history: str | None) -> str:
    """Combine optional thread history with the latest user message for routing."""
    if conversation_history and conversation_history.strip():
        return (
            "Prior conversation in this thread:\n"
            f"{conversation_history.strip()}\n\n"
            "Latest user message (classify this turn):\n"
            f"{message}"
        )
    return message


def _heuristic_intent(message: str, num_selected_docs: int) -> tuple[OperationType, str, TokenUsage | None]:
    """Keyword-based intent when LLM is unavailable."""
    lower = message.lower()
    hebrew = message

    if _summarize_and_external_send(message):
        return "draft_external_action", "heuristic: summarize + Slack/Monday/send in one request", None

    if query_implies_external_delivery(message):
        return "draft_external_action", "heuristic: external delivery / integration intent", None

    # Action items (only when not clearly an external send — draft_keys already matched Slack/Monday above)
    action_keys = (
        "action item",
        "action items",
        "todo",
        "tasks",
        "next steps",
        "משימות",
        "פעולות",
        "מה לעשות",
    )
    if any(k in lower for k in action_keys) or "משימה" in hebrew:
        return "action_items", "heuristic: action items / tasks", None

    # Summarize
    summarize_keys = ("summarize", "summary", "tl;dr", "tldr", "brief", "overview")
    if any(k in lower for k in summarize_keys) or any(
        x in hebrew for x in ("סיכום", "תקציר", "סכם", "בקצרה")
    ):
        return "summarize", "heuristic: summary intent", None

    # Compare (needs two documents)
    compare_keys = ("compare", "versus", " vs ", "difference", "diff ", "contrast")
    compare_he = ("השוואה", "השווה", "מול", "בין", "הבדל")
    if num_selected_docs >= 2 and (
        any(k in lower for k in compare_keys) or any(k in hebrew for k in compare_he)
    ):
        return "compare", "heuristic: comparison with 2+ documents selected", None

    return "ask", "heuristic: default Q&A", None


_LLM_SCHEMA = (
    '{"operation":"ask|summarize|compare|action_items|draft_external_action",'
    '"reasoning":"one short sentence"}'
)


def _intent_usage_from_response(response: object) -> TokenUsage | None:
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


async def classify_intent(
    message: str,
    document_ids: list[str],
    settings: Settings | None = None,
    *,
    conversation_history: str | None = None,
) -> tuple[OperationType, str, TokenUsage | None]:
    """
    Classify user message into an analysis operation.

    Uses OpenAI JSON when configured; otherwise heuristic keywords.
    Enforces compare only when at least two documents are selected.
    """
    settings = settings or get_settings()
    num_docs = len(document_ids)

    if not settings.openai_api_key:
        op, reason, _ = _heuristic_intent(_intent_user_block(message, conversation_history), num_docs)
        if op == "compare" and num_docs < 2:
            return "ask", reason + " (adjusted: compare needs 2 documents; using ask)", None
        return op, reason, None

    client = AsyncOpenAI(api_key=settings.openai_api_key)
    system = (
        "You route user messages to exactly one document analysis operation.\n"
        "Operations:\n"
        "- ask: questions, explanations, lookups\n"
        "- summarize: summarize, overview, brief, TL;DR\n"
        "- compare: differences/similarities between documents (ONLY if user selected 2+ document IDs)\n"
        "- action_items: ONLY for an internal list of tasks/next steps with NO Slack, Monday, send, post, "
        "approval, or external integration. If the user might later send this list outside the app, do NOT use this.\n"
        "- draft_external_action: ONLY when the user explicitly wants to send/post/push/prepare delivery to "
        "Slack, Monday.com, or a similar external system (mentions Slack, Monday, channel post, dispatch, etc.). "
        "NEVER use this for internal-only summarize, Q&A, compare, or action-item lists that stay in the app.\n"
        "CRITICAL: If the user asks to summarize AND send/post to Slack/Monday in the same message, use "
        "draft_external_action (the draft body should contain the summary text for the channel).\n"
        "If the user only asks for internal analysis (even multiple steps), use summarize, action_items, ask, or compare — "
        "not draft_external_action.\n"
        f"Return ONLY valid JSON: {_LLM_SCHEMA}\n"
        f"Selected document count: {num_docs}. If operation would be compare but count < 2, use ask.\n"
    )
    user_block = _intent_user_block(message, conversation_history)
    response = await client.chat.completions.create(
        model=settings.generation_model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_block},
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )
    text = response.choices[0].message.content or "{}"
    usage = _intent_usage_from_response(response)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return _heuristic_intent(_intent_user_block(message, conversation_history), num_docs)

    raw_op = str(parsed.get("operation", "ask")).strip()
    reasoning = str(parsed.get("reasoning", "")).strip() or "model routing"

    allowed: set[str] = {"ask", "summarize", "compare", "action_items", "draft_external_action"}
    if raw_op not in allowed:
        return _heuristic_intent(_intent_user_block(message, conversation_history), num_docs)

    op: OperationType = raw_op  # type: ignore[assignment]
    if op == "compare" and num_docs < 2:
        return "ask", f"{reasoning} (adjusted: compare requires 2 documents; using ask)", usage

    if op == "summarize" and _summarize_and_external_send(message):
        return (
            "draft_external_action",
            "override: summarize + external send in one request (use draft, not summarize)",
            usage,
        )

    if op == "draft_external_action" and not query_implies_external_delivery(message):
        op = infer_internal_operation_from_query(message, num_docs)
        reasoning = f"{reasoning} (corrected: no external-delivery signals in user text)"

    if op == "compare" and num_docs < 2:
        return "ask", f"{reasoning} (adjusted: compare requires 2 documents; using ask)", usage

    return op, reasoning, usage


def normalize_operation_for_tests(message: str, num_docs: int) -> tuple[OperationType, str]:
    """Expose heuristic path for unit tests without API calls."""
    op, reason, _ = _heuristic_intent(message, num_docs)
    return op, reason
