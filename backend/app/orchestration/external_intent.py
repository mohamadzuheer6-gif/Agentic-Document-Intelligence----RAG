"""Detect whether a user query actually asks for Slack/Monday (or similar) external delivery."""

from __future__ import annotations

import re

from app.api.schemas.query_requests import OperationType


def query_implies_external_delivery(query: str) -> bool:
    """
    True only when the wording reasonably requests posting/sending/pushing to an external system.

    Internal-only asks (summarize, action items, compare, Q&A) must return False so the bounded
    planner never selects ``draft_external_action`` and the approval flow does not run.
    """
    text = query.strip()
    if not text:
        return False
    lower = text.lower()
    hebrew = text

    # Product / integration names (strong signals)
    if "slack" in lower or "סלאק" in hebrew:
        return True
    if "monday.com" in lower or "monday com" in lower:
        return True
    if "מאנדיי" in hebrew:
        return True

    # "Monday" as a product / board (avoid bare weekday: require companion terms)
    # Avoid matching calendar "on Monday" without product context (do not use bare "update" — substring of "summarize").
    if re.search(r"\bmonday\b", lower) and any(
        re.search(p, lower)
        for p in (
            r"\bmonday\s+board\b",
            r"\bmonday\s+item\b",
            r"\bmonday\s+pulse\b",
            r"\bmonday\s+column\b",
        )
    ):
        return True

    # Explicit send/post/dispatch toward Slack or Monday
    if re.search(
        r"\b(send|post|push|publish|dispatch|upload)\b.{0,40}\b(slack|monday)\b",
        lower,
        re.DOTALL,
    ):
        return True
    if re.search(
        r"\b(slack|monday)\b.{0,20}\b(send|post|push|publish|dispatch|message|update)\b",
        lower,
        re.DOTALL,
    ):
        return True

    if "send to slack" in lower or "send to monday" in lower:
        return True
    if "post to slack" in lower or "post to monday" in lower:
        return True
    if "prepare a slack" in lower or "prepare slack" in lower:
        return True
    if "slack message" in lower or "message to slack" in lower:
        return True
    if "monday update" in lower or "update to monday" in lower or "to monday board" in lower:
        return True

    # Tasks / updates explicitly for Monday (product), not calendar "on Monday" alone
    if re.search(r"\bmonday\b", lower) and (
        "task" in lower or "action item" in lower or "משימות" in hebrew
    ):
        return True

    # Hebrew: sending to Slack/Monday-style systems
    if any(
        x in hebrew
        for x in (
            "לסלאק",
            "למאנדיי",
            "שלח לסלאק",
            "שלח למאנדיי",
            "טיוטה לשליחה",
            "טיוטה חיצונית",
        )
    ):
        return True

    # Generic external / HITL dispatch language (narrow)
    if "draft external" in lower or "external action" in lower:
        return True
    if "hitl" in lower and ("slack" in lower or "monday" in lower or "dispatch" in lower):
        return True

    return False


def infer_internal_operation_from_query(message: str, num_selected_docs: int) -> OperationType:
    """Best-effort internal operation when ``draft_external_action`` is not allowed."""
    lower = message.lower()
    hebrew = message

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
        return "action_items"

    summarize_keys = ("summarize", "summary", "tl;dr", "tldr", "brief", "overview")
    if any(k in lower for k in summarize_keys) or any(x in hebrew for x in ("סיכום", "תקציר", "סכם", "בקצרה")):
        return "summarize"

    compare_keys = ("compare", "versus", " vs ", "difference", "diff ", "contrast")
    compare_he = ("השוואה", "השווה", "מול", "בין", "הבדל")
    if num_selected_docs >= 2 and (
        any(k in lower for k in compare_keys) or any(k in hebrew for k in compare_he)
    ):
        return "compare"

    return "ask"
