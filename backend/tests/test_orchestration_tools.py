"""Tests for orchestration tool outputs."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.orchestration.nodes import search_documents_node
from app.orchestration.state import GraphState
from app.orchestration.tool_contracts import (
    CompareDocumentsInput,
    DraftExternalActionInput,
    ExtractActionItemsInput,
    SearchDocumentsInput,
    SummarizeDocumentInput,
)
from app.orchestration.tools import OrchestrationTools
from app.retrieval.schemas import Citation, EvidenceObject, RetrievedChunk, RetrievalResult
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


@pytest.mark.asyncio
async def test_search_documents_output_contract() -> None:
    tools = OrchestrationTools(retrieval_service=FakeRetrievalService())  # type: ignore[arg-type]
    result = await tools.search_documents(SearchDocumentsInput(query="find revenue"))
    assert result.retrieval.query == "find revenue"
    assert len(result.retrieval.top_chunks) > 0


@pytest.mark.asyncio
async def test_specialized_tools_return_citations_and_content() -> None:
    tools = OrchestrationTools(retrieval_service=FakeRetrievalService())  # type: ignore[arg-type]
    retrieval = (await tools.search_documents(SearchDocumentsInput(query="q"))).retrieval

    summary, _sg = await tools.summarize_document(
        SummarizeDocumentInput(query="summarize", retrieval=retrieval)
    )
    comparison, _cg = await tools.compare_documents(
        CompareDocumentsInput(query="compare", retrieval=retrieval)
    )
    actions, _ag = await tools.extract_action_items(
        ExtractActionItemsInput(query="actions", retrieval=retrieval)
    )
    draft, _dg = await tools.draft_external_action(
        DraftExternalActionInput(query="draft", retrieval=retrieval)
    )

    assert isinstance(summary.summary, str) and summary.citations
    assert isinstance(comparison.comparison, str) and comparison.citations
    assert isinstance(actions.action_items, list) and actions.citations
    assert draft.draft.approval_required is True
    assert draft.draft.target_system == "pending_selection"


@pytest.mark.asyncio
async def test_search_documents_node_skips_tools_when_injected_retrieval_set() -> None:
    tools = MagicMock()
    tools.search_documents = AsyncMock(side_effect=AssertionError("vector search should not run"))

    injected = RetrievalResult(
        query="q",
        top_chunks=[
            RetrievedChunk(
                document_id="d1",
                chunk_id="c1",
                source="bench",
                page=1,
                chunk_index=0,
                content="injected body",
                retrieval_score=0.9,
                rerank_score=0.9,
                metadata={},
            )
        ],
        evidence=EvidenceObject(citations=[], retrieved_chunks=[]),
    )
    state = GraphState(query="q", operation="ask", document_ids=[], injected_retrieval=injected)
    out = await search_documents_node(state, tools)  # type: ignore[arg-type]
    assert out.retrieval_result is not None
    assert out.retrieval_result.top_chunks[0].content == "injected body"
    tools.search_documents.assert_not_called()
