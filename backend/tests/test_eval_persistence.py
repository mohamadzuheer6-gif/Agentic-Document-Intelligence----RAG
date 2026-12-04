"""Tests for online eval sampling and benchmark persistence helpers."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from app.evaluation.online_sampling import should_sample_online_eval


def test_normalize_online_eval_review_status_for_api() -> None:
    from app.api.routers.evaluation import normalize_online_eval_review_status_for_api

    assert normalize_online_eval_review_status_for_api("pending") == "pending"
    assert normalize_online_eval_review_status_for_api("skipped") == "skipped"
    assert normalize_online_eval_review_status_for_api("judged") == "judged"
    assert normalize_online_eval_review_status_for_api("helpful") == "judged"
    assert normalize_online_eval_review_status_for_api("not_helpful") == "judged"


def test_should_sample_deterministic() -> None:
    assert should_sample_online_eval("run-a", 0.0) is False
    assert should_sample_online_eval("run-a", 1.0) is True
    a = should_sample_online_eval("fixed-id-001", 0.5)
    b = should_sample_online_eval("fixed-id-001", 0.5)
    assert a == b


@pytest.mark.asyncio
async def test_maybe_record_online_eval_respects_rate_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation import online_sampling as oe

    called = False

    async def boom(*a: object, **k: object) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(oe, "get_session_factory", boom)
    settings = MagicMock()
    settings.online_eval_sample_rate = 0.0
    await oe.maybe_record_online_eval_sample(
        settings=settings,
        run_id="x",
        query_text="q",
        operation="ask",
        result={},
        retrieval=MagicMock(
            top_chunks=[],
            evidence=MagicMock(citations=[]),
        ),
        execution_path=[],
        latency_ms=1.0,
        cost_usd=0.0,
        usage=None,
    )
    assert called is False


def test_contexts_for_online_eval_judge_prefers_retrieval_payload() -> None:
    from app.evaluation.online_sampling import contexts_for_online_eval_judge
    from app.retrieval.schemas import EvidenceObject, RetrievedChunk, RetrievalResult

    full = RetrievalResult(
        query="q",
        top_chunks=[
            RetrievedChunk(
                document_id="d",
                chunk_id="c",
                source="s",
                page=1,
                chunk_index=0,
                content="FULL CHUNK BODY FROM PIPELINE",
                retrieval_score=0.9,
                rerank_score=0.9,
                metadata={},
            )
        ],
        evidence=EvidenceObject(citations=[], retrieved_chunks=[]),
    )
    payload = full.model_dump(mode="json")
    ctx = contexts_for_online_eval_judge(
        retrieval_payload_json=payload,
        contexts_json=["truncated preview"],
    )
    assert ctx == ["FULL CHUNK BODY FROM PIPELINE"]


@pytest.mark.asyncio
async def test_run_query_impl_invokes_online_eval_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.api.routers import query as qr
    from app.api.schemas.query_requests import QueryRequest, QueryResponse, TokenUsage
    from app.retrieval.schemas import EvidenceObject, RetrievalResult

    calls: list[dict[str, object]] = []

    async def fake_maybe_record(**kwargs: object) -> None:
        calls.append(dict(kwargs))

    async def fake_execute(request: QueryRequest) -> QueryResponse:
        assert request.query == "hello?"
        return QueryResponse(
            operation="ask",
            result={"answer": "ok"},
            retrieval=RetrievalResult(
                query=request.query,
                top_chunks=[],
                evidence=EvidenceObject(citations=[], retrieved_chunks=[]),
            ),
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            cost_usd=0.001,
            agent_steps_log=["ask_documents"],
        )

    class S:
        online_eval_sample_rate = 1.0

    monkeypatch.setattr(qr, "maybe_record_online_eval_sample", fake_maybe_record)
    monkeypatch.setattr(qr, "execute_query", fake_execute)
    monkeypatch.setattr(qr, "get_settings", lambda: S())

    req = QueryRequest(operation="ask", query="hello?", document_ids=[])
    out = await qr._run_query_impl(req)
    assert out.result.get("answer") == "ok"
    assert len(calls) == 1
    assert calls[0]["source_route"] == "query"
    assert calls[0]["query_text"] == "hello?"


@pytest.mark.asyncio
async def test_persist_full_benchmark_writes_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation.benchmark_persist import persist_full_benchmark
    from app.retrieval.schemas import EvidenceObject, RetrievalResult

    rrid = uuid4()

    class FakeRun:
        id = rrid

    fake_repo = MagicMock()
    fake_repo.create_run = AsyncMock(return_value=FakeRun())
    fake_repo.add_case_result = AsyncMock(return_value=None)

    class FakeSession:
        async def __aenter__(self) -> FakeSession:
            return self

        async def __aexit__(self, *a: object) -> bool:
            return False

        async def commit(self) -> None:
            return None

    class FakeMaker:
        def __call__(self) -> FakeSession:
            return FakeSession()

    monkeypatch.setattr(
        "app.evaluation.benchmark_persist.get_session_factory",
        lambda: FakeMaker(),
    )
    monkeypatch.setattr(
        "app.evaluation.benchmark_persist.BenchmarkRunsRepository",
        lambda _s: fake_repo,
    )

    retrieval = RetrievalResult(
        query="q",
        top_chunks=[],
        evidence=EvidenceObject(citations=[], retrieved_chunks=[]),
    )
    raw = {
        "suite_verdict_pass": True,
        "rows_passed": 1,
        "rows_total": 1,
        "executed_at": "t",
        "judge_model": "m",
        "generation_model": "g",
        "retrieval_mode": "isolated",
        "rows": [
            {
                "test_id": "T-01",
                "title": "t",
                "category": "c",
                "question": "q?",
                "reference_answer": "a",
                "agent_answer": "aa",
                "expected_behavior": "eb",
                "execution_status": "success",
                "error": None,
                "latency_ms": 1.0,
                "classified_operation": "ask",
                "executed_operation": "ask",
                "intent_matches_expected": True,
                "suite_row_pass": True,
                "intent_reasoning": "ir",
                "retrieval_preview": "p",
                "retrieval": retrieval,
                "citations": [],
                "result_payload": {"answer": "x"},
                "usage": MagicMock(model_dump=lambda mode="json": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}),
                "cost_usd": 0.01,
                "judge": {"used": True, "verdict": "pass"},
                "failure_reasons": [],
                "retrieval_source": "isolated",
            }
        ],
    }

    out = await persist_full_benchmark(raw)
    assert out == rrid
    assert fake_repo.create_run.await_count == 1
    assert fake_repo.add_case_result.await_count == 1


def test_json_safe_dict_coerces_nested_nonjson() -> None:
    from datetime import UTC, datetime

    from app.evaluation.benchmark_persist import _json_safe_dict

    d = {"ts": datetime(2024, 1, 2, tzinfo=UTC), "n": 1}
    out = _json_safe_dict(d)
    assert out["n"] == 1
    assert isinstance(out["ts"], str)
