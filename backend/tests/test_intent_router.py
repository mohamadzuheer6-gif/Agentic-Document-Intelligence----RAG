"""Tests for heuristic intent routing (no API calls)."""

from app.orchestration.intent_router import normalize_operation_for_tests


def test_heuristic_ask_default() -> None:
    op, _ = normalize_operation_for_tests("What is the refund policy?", 1)
    assert op == "ask"


def test_heuristic_summarize() -> None:
    op, _ = normalize_operation_for_tests("Please summarize the key points", 1)
    assert op == "summarize"


def test_heuristic_summarize_hebrew() -> None:
    op, _ = normalize_operation_for_tests("תן סיכום קצר של המסמך", 1)
    assert op == "summarize"


def test_heuristic_action_items() -> None:
    op, _ = normalize_operation_for_tests("List action items and next steps", 1)
    assert op == "action_items"


def test_heuristic_compare_requires_two_docs() -> None:
    op, _ = normalize_operation_for_tests("Compare the two contracts", 1)
    assert op == "ask"


def test_heuristic_compare_with_two_docs() -> None:
    op, _ = normalize_operation_for_tests("Compare pricing between documents", 2)
    assert op == "compare"


def test_heuristic_draft_external() -> None:
    op, _ = normalize_operation_for_tests("Draft a Slack update from this", 1)
    assert op == "draft_external_action"


def test_heuristic_summarize_slack_hebrew() -> None:
    """Combined summarize + Slack in one Hebrew sentence routes to draft + HITL."""
    op, _ = normalize_operation_for_tests("סכם את המסמך ושלח לסלאק", 1)
    assert op == "draft_external_action"


def test_heuristic_tasks_for_monday_prefers_draft_not_action_items() -> None:
    """Monday/Slack keywords are checked before action_items; combined asks should route to draft."""
    op, _ = normalize_operation_for_tests(
        "תנתח את המסמך ותוציא משימות קריטיות ל Monday", 1
    )
    assert op == "draft_external_action"
