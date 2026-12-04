"""Tests for LangGraph routing behavior (runtime graph)."""

from __future__ import annotations

import pytest

import app.orchestration.agent_loop as agent_loop_mod
from app.orchestration.generation import AnalysisGenerator, GenerationResult
from app.orchestration.graph import build_graph
from app.orchestration.state import GraphState
from app.orchestration.tools import OrchestrationTools
from app.retrieval.schemas import Citation, EvidenceObject, RetrievalResult
from tests.fixtures.retrieval_fixtures import sample_retrieved_chunks


class FakeRetrievalService:
    async def retrieve(self, query: str, *, document_ids: list[str] | None = None) -> RetrievalResult:
        _ = document_ids
        chunks = sample_retrieved_chunks()
        citations = [
            Citation(
                source=chunk.source,
                page=chunk.page,
                chunk_id=chunk.chunk_id,
                score=chunk.retrieval_score,
            )
            for chunk in chunks
        ]
        return RetrievalResult(
            query=query,
            top_chunks=chunks,
            evidence=EvidenceObject(citations=citations, retrieved_chunks=chunks),
        )


async def _fake_generate(
    self: AnalysisGenerator,
    operation: str,
    query: str,
    retrieval: object,
    *,
    artifact_context: str | None = None,
    conversation_history: str | None = None,
) -> GenerationResult:
    _ = (self, query, retrieval, artifact_context, conversation_history)
    payloads: dict[str, dict[str, object]] = {
        "ask": {"answer": "stub answer"},
        "summarize": {"summary": "stub summary"},
        "compare": {"comparison": "stub comparison"},
        "action_items": {"action_items": ["item-a"]},
        "draft_external_action": {
            "draft_title": "t",
            "draft_body": "b",
            "target_system": "slack",
        },
    }
    return GenerationResult(
        payload=payloads[operation],
        prompt_tokens=1,
        completion_tokens=1,
        total_tokens=2,
        model="test-model",
    )


def _planner_sequence(first_tool: str) -> object:
    async def _fake_plan(state: GraphState, settings: object | None = None) -> tuple[str, str, None]:
        _ = settings
        if not state.agent_steps_log:
            return first_tool, "stub plan", None
        return "finish", "stub done", None

    return _fake_plan


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "expected_key", "first_tool", "user_query"),
    [
        ("ask", "answer", "ask_documents", "test query"),
        ("summarize", "summary", "summarize_document", "test query"),
        ("compare", "comparison", "compare_documents", "test query"),
        ("action_items", "action_items", "extract_action_items", "test query"),
        (
            "draft_external_action",
            "draft",
            "draft_external_action",
            "summarize and send the result to Slack",
        ),
    ],
)
async def test_graph_routes_to_expected_node(
    operation: str,
    expected_key: str,
    first_tool: str,
    user_query: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(AnalysisGenerator, "generate", _fake_generate)
    monkeypatch.setattr(agent_loop_mod, "plan_next_internal_tool", _planner_sequence(first_tool))

    tools = OrchestrationTools(retrieval_service=FakeRetrievalService())  # type: ignore[arg-type]
    graph = build_graph(tools)
    initial = GraphState(
        query=user_query,
        operation=operation,  # type: ignore[arg-type]
        document_ids=["a", "b"] if operation == "compare" else [],
        agent_max_steps=8,
    )

    raw_result = await graph.ainvoke(initial)
    result = GraphState.model_validate(raw_result)

    assert result.retrieval_result is not None
    assert expected_key in result.output
    assert first_tool in result.agent_steps_log
    if operation == "draft_external_action":
        assert result.external_action_draft is not None
        assert result.external_action_draft.approval_required is True


@pytest.mark.asyncio
async def test_multi_step_merges_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(AnalysisGenerator, "generate", _fake_generate)

    async def _sequential(state: GraphState, settings: object | None = None) -> tuple[str, str, None]:
        _ = settings
        log = state.agent_steps_log
        if not log:
            return "summarize_document", "summarize first", None
        if log == ["summarize_document"]:
            return "extract_action_items", "actions second", None
        return "finish", "done", None

    monkeypatch.setattr(agent_loop_mod, "plan_next_internal_tool", _sequential)

    tools = OrchestrationTools(retrieval_service=FakeRetrievalService())  # type: ignore[arg-type]
    graph = build_graph(tools)
    initial = GraphState(
        query="test query",
        operation="summarize",  # type: ignore[arg-type]
        document_ids=[],
        agent_max_steps=8,
    )
    raw = await graph.ainvoke(initial)
    result = GraphState.model_validate(raw)
    assert "summary" in result.output
    assert "action_items" in result.output
    assert result.agent_steps_log == ["summarize_document", "extract_action_items"]


@pytest.mark.asyncio
async def test_execute_blocks_draft_without_external_intent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Defense in depth: never run draft node when the user query has no external-delivery intent."""

    async def _bad_planner(state: GraphState, settings: object | None = None) -> tuple[str, str, None]:
        _ = settings
        if not state.agent_steps_log:
            return ("summarize_document", "first", None)
        return ("draft_external_action", "should not run", None)

    monkeypatch.setattr(AnalysisGenerator, "generate", _fake_generate)
    monkeypatch.setattr(agent_loop_mod, "plan_next_internal_tool", _bad_planner)

    tools = OrchestrationTools(retrieval_service=FakeRetrievalService())  # type: ignore[arg-type]
    graph = build_graph(tools)
    initial = GraphState(
        query="summarize this document only",
        operation="summarize",  # type: ignore[arg-type]
        document_ids=[],
        agent_max_steps=8,
    )
    raw = await graph.ainvoke(initial)
    result = GraphState.model_validate(raw)
    assert "summary" in result.output
    assert "draft_external_action" not in result.agent_steps_log
    assert result.agent_steps_log == ["summarize_document"]
