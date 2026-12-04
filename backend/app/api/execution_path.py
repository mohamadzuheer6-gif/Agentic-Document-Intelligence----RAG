"""Server-built execution path lines for tracing UI (LangGraph + /chat intent).

These strings are the product-facing narrative; they reflect the real order of work:
/chat runs intent classification, then ``execute_query`` (bounded LangGraph: initial
retrieval, then plan/execute loop over approved internal tools).
/query runs only ``execute_query`` (no intent).
"""

from __future__ import annotations


def query_execution_path(*, operation_hint: str, internal_steps: list[str]) -> list[str]:
    """Path for POST /query (no intent classification)."""
    lines = [
        "Graph execution started",
        "Initial retrieval (search + rerank + evidence)",
        f"Operation hint: {operation_hint}",
        "Bounded agent loop",
    ]
    for label in internal_steps:
        lines.append(f"Internal step: {label}")
    lines.append("Completed")
    return lines


def chat_execution_path(
    *,
    operation_hint: str,
    internal_steps: list[str],
    approval_saved: bool,
) -> list[str]:
    """Path for POST /chat after a successful graph run."""
    lines = [
        "Intent classified",
        "Graph execution started",
        "Initial retrieval (search + rerank + evidence)",
        f"Operation hint: {operation_hint}",
        "Bounded agent loop",
    ]
    for label in internal_steps:
        lines.append(f"Internal step: {label}")
    lines.append("Generated response")
    if approval_saved:
        lines.append("Approval saved")
    lines.append("Completed")
    return lines


def chat_budget_blocked_execution_path() -> list[str]:
    """Path when budget guard stops before ``execute_query``."""
    return [
        "Intent classified",
        "Budget blocked — graph execution skipped",
    ]
