"""Tests for query analysis endpoint."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import app.api.query_execution as query_execution
import app.orchestration.agent_loop as agent_loop_mod
from app.orchestration.generation import GenerationResult
from app.retrieval.schemas import Citation, EvidenceObject, RetrievalResult, RetrievedChunk


class _FakeSessionContext:
    def __init__(self) -> None:
        self.session = object()

    async def __aenter__(self) -> object:
        return self.session

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> bool:
        return False


def _fake_session_factory() -> _FakeSessionContext:
    return _FakeSessionContext()


def _sample_retrieval(query: str) -> RetrievalResult:
    chunk = RetrievedChunk(
        document_id="doc-1",
        chunk_id="chunk-1",
        source="sample.txt",
        page=1,
        chunk_index=0,
        content=f"Answer context for {query}",
        retrieval_score=0.9,
        rerank_score=0.95,
        metadata={"source_name": "sample.txt", "page_number": 1},
    )
    citation = Citation(source="sample.txt", page=1, chunk_id="chunk-1", score=0.95)
    return RetrievalResult(query=query, top_chunks=[chunk], evidence=EvidenceObject(citations=[citation], retrieved_chunks=[chunk]))


async def _stub_planner_ask(state: object, settings: object | None = None) -> tuple[str, str, None]:
    _ = settings
    log = getattr(state, "agent_steps_log", [])
    if not log:
        return ("ask_documents", "stub", None)
    return ("finish", "done", None)


def test_query_ask_endpoint_returns_answer(test_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeTools:
        def __init__(self, retrieval_service: object) -> None:
            _ = retrieval_service

        async def search_documents(self, input_data: object) -> object:
            query = input_data.query
            return type("Out", (), {"retrieval": _sample_retrieval(query)})()

        async def ask_documents(
            self,
            query: str,
            retrieval: object,
            *,
            artifact_context: str | None = None,
            conversation_history: str | None = None,
        ) -> tuple[dict[str, object], GenerationResult]:
            _ = (retrieval, artifact_context, conversation_history)
            gen = GenerationResult(
                payload={"answer": f"answer for {query}"},
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
                model="gpt-4o",
            )
            return {"answer": f"answer for {query}"}, gen

    class FakeRetrievalService:
        def __init__(self, *args: object, **kwargs: object) -> None:
            _ = (args, kwargs)

    monkeypatch.setattr(query_execution, "get_session_factory", lambda: _fake_session_factory)
    monkeypatch.setattr(query_execution, "SemanticRetriever", lambda session, embedding_service: object())
    monkeypatch.setattr(query_execution, "EmbeddingService", lambda: object())
    monkeypatch.setattr(query_execution, "CohereReranker", lambda: object())
    monkeypatch.setattr(query_execution, "LexicalRetriever", lambda session, settings=None: object())
    monkeypatch.setattr(query_execution, "RetrievalService", FakeRetrievalService)
    monkeypatch.setattr(query_execution, "OrchestrationTools", FakeTools)
    monkeypatch.setattr(agent_loop_mod, "plan_next_internal_tool", _stub_planner_ask)

    response = test_client.post(
        "/query",
        json={"operation": "ask", "query": "What is in document?", "document_ids": []},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["operation"] == "ask"
    assert "answer" in payload["result"]
    path = payload.get("execution_path")
    assert isinstance(path, list)
    assert path[0] == "Graph execution started"
    assert "Intent classified" not in path
    assert path[-1] == "Completed"


def test_query_compare_requires_two_documents(test_client: TestClient) -> None:
    class FakeTools:
        def __init__(self, retrieval_service: object) -> None:
            _ = retrieval_service

        async def search_documents(self, input_data: object) -> object:
            query = input_data.query
            return type("Out", (), {"retrieval": _sample_retrieval(query)})()

        async def ask_documents(
            self,
            query: str,
            retrieval: object,
            *,
            artifact_context: str | None = None,
            conversation_history: str | None = None,
        ) -> tuple[dict[str, object], GenerationResult]:
            _ = (query, retrieval, artifact_context, conversation_history)
            gen = GenerationResult(
                payload={"answer": "ok"},
                prompt_tokens=1,
                completion_tokens=1,
                total_tokens=2,
                model="gpt-4o",
            )
            return {"answer": "ok"}, gen

    class FakeRetrievalService:
        def __init__(self, *args: object, **kwargs: object) -> None:
            _ = (args, kwargs)

    from pytest import MonkeyPatch

    monkeypatch = MonkeyPatch()
    monkeypatch.setattr(query_execution, "get_session_factory", lambda: _fake_session_factory)
    monkeypatch.setattr(query_execution, "SemanticRetriever", lambda session, embedding_service: object())
    monkeypatch.setattr(query_execution, "EmbeddingService", lambda: object())
    monkeypatch.setattr(query_execution, "CohereReranker", lambda: object())
    monkeypatch.setattr(query_execution, "LexicalRetriever", lambda session, settings=None: object())
    monkeypatch.setattr(query_execution, "RetrievalService", FakeRetrievalService)
    monkeypatch.setattr(query_execution, "OrchestrationTools", FakeTools)

    response = test_client.post(
        "/query",
        json={"operation": "compare", "query": "compare docs", "document_ids": ["doc-1"]},
    )
    assert response.status_code == 400
    monkeypatch.undo()
