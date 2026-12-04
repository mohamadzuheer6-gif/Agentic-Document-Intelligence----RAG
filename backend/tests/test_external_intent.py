"""External vs internal delivery intent (approval gate)."""

import pytest

from app.orchestration.external_intent import infer_internal_operation_from_query, query_implies_external_delivery


@pytest.mark.parametrize(
    "query",
    [
        "summarize this document",
        "extract action items from this document",
        "summarize and extract action items",
        "compare these two documents and summarize the differences",
        "What is the refund policy?",
        "Give me a summary by Monday end of day",  # deadline, not Monday.com
    ],
)
def test_internal_only_queries_not_external(query: str) -> None:
    assert query_implies_external_delivery(query) is False


@pytest.mark.parametrize(
    "query",
    [
        "summarize this document and send it to Slack",
        "extract action items and create a Monday update",
        "prepare a Slack message from this document",
        "send the extracted tasks to Monday",
        "post to slack with the summary",
        "Dispatch this to Monday board",
        "סכם את המסמך ושלח לסלאק",
    ],
)
def test_external_queries_detected(query: str) -> None:
    assert query_implies_external_delivery(query) is True


def test_infer_internal_prefers_action_items() -> None:
    assert infer_internal_operation_from_query("list action items", 1) == "action_items"


def test_infer_internal_prefers_summarize() -> None:
    assert infer_internal_operation_from_query("summarize the contract", 1) == "summarize"
