"""Chat response schema round-trip."""

from uuid import uuid4

from app.api.schemas.chat_requests import ChatRequest, ChatResponse, PipelineStep
from app.retrieval.schemas import EvidenceObject, RetrievalResult


def test_chat_request_minimal() -> None:
    req = ChatRequest(message="Hello")
    assert req.document_ids == []


def test_chat_response_optional_approval_fields() -> None:
    retrieval = RetrievalResult(
        query="q",
        top_chunks=[],
        evidence=EvidenceObject(citations=[], retrieved_chunks=[]),
    )
    res = ChatResponse(
        thread_id=uuid4(),
        message="Hello",
        selected_operation="draft_external_action",
        intent_reasoning=None,
        steps=[],
        result={"draft": {"title": "t", "body": "b"}},
        retrieval=retrieval,
        approval_id="550e8400-e29b-41d4-a716-446655440000",
        pending_approval=True,
        payload_hash="abc" * 10,
    )
    dumped = res.model_dump()
    assert dumped["pending_approval"] is True
    assert dumped["approval_id"] is not None
    assert dumped["payload_hash"] is not None


def test_chat_response_serialization() -> None:
    retrieval = RetrievalResult(
        query="q",
        top_chunks=[],
        evidence=EvidenceObject(citations=[], retrieved_chunks=[]),
    )
    res = ChatResponse(
        thread_id=uuid4(),
        message="Hello",
        selected_operation="ask",
        intent_reasoning="test",
        steps=[
            PipelineStep(step="intent_classification", detail="r", tool="classify_intent"),
        ],
        result={"answer": "ok"},
        retrieval=retrieval,
    )
    dumped = res.model_dump()
    assert dumped["selected_operation"] == "ask"
    assert dumped["steps"][0]["tool"] == "classify_intent"
    assert dumped["document_ids"] == []
