"""Execution path strings for tracing UI."""

from app.api.execution_path import (
    chat_budget_blocked_execution_path,
    chat_execution_path,
    query_execution_path,
)


def test_query_path_has_no_intent() -> None:
    p = query_execution_path(operation_hint="summarize", internal_steps=["summarize_document"])
    assert "Intent classified" not in p
    assert p[0] == "Graph execution started"
    assert "Operation hint: summarize" in p
    assert "Internal step: summarize_document" in p
    assert p[-1] == "Completed"


def test_chat_path_includes_intent() -> None:
    p = chat_execution_path(operation_hint="ask", internal_steps=["ask_documents"], approval_saved=False)
    assert p[0] == "Intent classified"
    assert "Graph execution started" in p
    assert "Approval saved" not in p


def test_chat_path_approval_only_when_saved() -> None:
    p = chat_execution_path(
        operation_hint="draft_external_action",
        internal_steps=["summarize_document", "draft_external_action"],
        approval_saved=True,
    )
    assert "Approval saved" in p
    idx = p.index("Approval saved")
    assert idx < p.index("Completed")


def test_budget_path() -> None:
    p = chat_budget_blocked_execution_path()
    assert "Intent classified" in p
    assert "Graph execution started" not in p
