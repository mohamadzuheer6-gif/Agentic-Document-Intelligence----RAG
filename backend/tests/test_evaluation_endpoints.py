"""Tests for evaluation and RAGAS endpoints."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

import app.api.routers.evaluation as evaluation_router


class _FakeSessionContext:
    def __init__(self) -> None:
        self.session = object()

    async def __aenter__(self) -> object:
        return self.session

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> bool:
        return False


def _fake_session_factory() -> _FakeSessionContext:
    return _FakeSessionContext()


def test_evaluation_summary_endpoint(test_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeDocumentsRepository:
        def __init__(self, _: object) -> None:
            pass

        async def list_recent(self, limit: int = 10) -> list[SimpleNamespace]:
            _ = limit
            return [
                SimpleNamespace(
                    id=uuid4(),
                    filename="sample.txt",
                    status="indexed",
                    updated_at=datetime.now(tz=UTC),
                )
            ]

    class FakeApprovalsRepository:
        def __init__(self, _: object) -> None:
            pass

        async def list_recent(self, limit: int = 10, status: str | None = None) -> list[SimpleNamespace]:
            _ = (limit, status)
            return [
                SimpleNamespace(
                    id=uuid4(),
                    status="PENDING",
                    draft_action_json={"target_system": "slack"},
                    updated_at=datetime.now(tz=UTC),
                )
            ]

    monkeypatch.setattr(evaluation_router, "get_session_factory", lambda: _fake_session_factory)
    monkeypatch.setattr(evaluation_router, "DocumentsRepository", FakeDocumentsRepository)
    monkeypatch.setattr(evaluation_router, "ApprovalsRepository", FakeApprovalsRepository)
    monkeypatch.setattr(
        evaluation_router,
        "_read_recent_cost_events",
        lambda limit=20: [
            evaluation_router.CostEventView(
                operation="retrieval",
                tokens_in=10,
                tokens_out=20,
                usd_cost=0.001,
                timestamp="2026-01-01T00:00:00+00:00",
            )
        ],
    )

    response = test_client.get("/evaluation/summary")
    assert response.status_code == 200
    payload = response.json()
    assert payload["total_calls"] == 1
    assert "recent_documents" in payload
    assert "recent_approvals" in payload


def test_benchmark_catalog_endpoint(test_client: TestClient) -> None:
    response = test_client.get("/evaluation/benchmark/catalog")
    assert response.status_code == 200
    payload = response.json()
    assert "suite_version" in payload
    assert isinstance(payload["cases"], list)
    assert len(payload["cases"]) >= 1
    c0 = payload["cases"][0]
    assert c0["test_id"]
    assert isinstance(c0["expected_tools"], list)
    assert "expected_behavior" in c0
    assert "question" in c0
    assert "expect_strict_suite_match" in c0
    assert c0["expect_strict_suite_match"] is True
    t07 = next(x for x in payload["cases"] if x["test_id"] == "T-07")
    assert t07["expect_strict_suite_match"] is False


def test_ragas_endpoint_returns_counts(test_client: TestClient) -> None:
    response = test_client.post(
        "/evaluation/ragas",
        json={
            "questions": ["What is key?"],
            "answers": ["Key is x"],
            "contexts": [["chunk 1", "chunk 2"]],
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["question_count"] == 1
    assert payload["answer_count"] == 1
    assert payload["context_count"] == 1
    assert "status" in payload
    assert "overall_pass" in payload
    assert "metric_rows" in payload


def test_ragas_baseline_endpoint(test_client: TestClient) -> None:
    response = test_client.get("/evaluation/ragas/baseline")
    assert response.status_code == 200
    payload = response.json()
    assert payload["evaluation_source"] == "baseline_suite"
    assert payload["question_count"] >= 1
    assert isinstance(payload["metric_rows"], list)
    assert payload["llm_judge_enabled"] is False
    assert payload["llm_judge_overall_pass"] is None
    first = payload["case_results"][0]
    assert "expect_judge_grounded" in first
    assert first["row_verdict"] in ("pass", "fail")
    assert first["judge_verdict"] == "not_run"
    assert "expected_outcome" in first
    assert "metrics_proxy" in first
    assert "context_precision_proxy" in first
    assert first["metrics_judge"] is None


async def _fake_judge_baseline_case(case: object, settings: object | None = None) -> dict[str, object]:
    """Deterministic judge aligned with expect_judge_grounded (no API)."""
    from app.evaluation.baseline_suite import RagTestCase

    assert isinstance(case, RagTestCase)
    _ = settings
    grounded = bool(case.contexts)
    return {
        "used": True,
        "model": "mock",
        "grounded_in_context": grounded,
        "answers_question": True,
        "faithfulness_1_5": 4,
        "relevance_1_5": 4,
        "findings": "mock",
        "verdict": "pass",
        "matches_expectation": grounded == case.expect_judge_grounded,
        "error": None,
    }


def test_ragas_baseline_with_llm_judge_mocked(test_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluation_router, "judge_baseline_case", _fake_judge_baseline_case)
    response = test_client.get("/evaluation/ragas/baseline?include_llm_judge=true")
    assert response.status_code == 200
    payload = response.json()
    assert payload["llm_judge_enabled"] is True
    assert payload["llm_judge_overall_pass"] is True
    t06 = next(r for r in payload["case_results"] if r["id"] == "T-06")
    assert t06["llm_judge"]["used"] is True
    assert t06["llm_judge"]["matches_expectation"] is True
    assert t06["judge_verdict"] == "pass"
    assert t06["metrics_judge"] is not None
    assert "faithfulness_1_5" in t06["metrics_judge"]


async def _fake_judge_agent_turn(*args: object, **kwargs: object) -> dict[str, object]:
    return {
        "used": True,
        "verdict": "pass",
        "grounded_in_context": True,
        "answers_question": True,
        "matches_expectation": True,
        "short_finding": "ok",
        "error": None,
    }


async def _fake_judge_baseline_always_pass(case: object, settings: object | None = None) -> dict[str, object]:
    from app.evaluation.baseline_suite import RagTestCase

    assert isinstance(case, RagTestCase)
    _ = settings
    return {
        "used": True,
        "model": "mock",
        "grounded_in_context": True,
        "answers_question": True,
        "faithfulness_1_5": 4,
        "relevance_1_5": 4,
        "findings": "ok",
        "verdict": "pass",
        "matches_expectation": True,
        "error": None,
    }


def test_baseline_suite_judge_run_endpoint(test_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluation_router, "judge_baseline_case", _fake_judge_baseline_always_pass)
    response = test_client.get("/evaluation/baseline-suite/judge-run")
    assert response.status_code == 200
    payload = response.json()
    assert payload["rows_total"] >= 1
    assert "executed_at" in payload
    assert payload["judge_model"]
    assert isinstance(payload["rows"], list)
    row0 = payload["rows"][0]
    assert row0.get("category")
    assert row0.get("question")
    assert "golden_context_preview" in row0
    assert "reference_answer" in row0


def test_judge_turn_endpoint(test_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluation_router, "judge_agent_turn", _fake_judge_agent_turn)
    response = test_client.post(
        "/evaluation/judge-turn",
        json={
            "question": "What is the risk?",
            "answer": "Ownership is unclear.",
            "contexts": ["Risk: ownership unclear."],
            "expect_judge_grounded": True,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["verdict"] == "pass"
    assert payload["short_finding"] == "ok"
    assert payload["used"] is True


def test_score_turn_endpoint(test_client: TestClient) -> None:
    response = test_client.post(
        "/evaluation/score-turn",
        json={
            "question": "What is the main risk?",
            "answer": "The main risk is dependency ownership unclear.",
            "contexts": ["Risk section: delivery may slip if dependency ownership is not clear."],
            "citation_texts": ["Risk section: delivery may slip if dependency ownership is not clear."],
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert "overall_pass" in payload
    assert "faithfulness_proxy" in payload
    assert "metric_cards" in payload
    assert isinstance(payload["metric_cards"], list)
    assert "scoring_notes" in payload
    assert "embedding_boost_applied" in payload


def test_ragas_response_includes_metric_family_label(test_client: TestClient) -> None:
    response = test_client.post(
        "/evaluation/ragas",
        json={"questions": ["q"], "answers": ["a"], "contexts": [["ctx"]]},
    )
    assert response.status_code == 200
    assert response.json().get("evaluation_metric_family") == "token_overlap_proxy"


def test_benchmark_runs_list_mocked(test_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    class Ctx:
        async def __aenter__(self) -> object:
            return object()

        async def __aexit__(self, *a: object) -> bool:
            return False

    class SF:
        def __call__(self) -> Ctx:
            return Ctx()

    class BR:
        def __init__(self, _s: object) -> None:
            pass

        async def list_recent(self, limit: int = 30) -> list[object]:
            _ = limit
            return []

    monkeypatch.setattr(evaluation_router, "get_session_factory", lambda: SF())
    monkeypatch.setattr(evaluation_router, "BenchmarkRunsRepository", BR)
    response = test_client.get("/evaluation/benchmark/runs")
    assert response.status_code == 200
    assert response.json()["runs"] == []


def test_online_eval_samples_list_mocked(test_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    class Ctx:
        async def __aenter__(self) -> object:
            return object()

        async def __aexit__(self, *a: object) -> bool:
            return False

    class SF:
        def __call__(self) -> Ctx:
            return Ctx()

    class OR:
        def __init__(self, _s: object) -> None:
            pass

        async def list_recent(self, limit: int = 40) -> list[object]:
            _ = limit
            return []

    monkeypatch.setattr(evaluation_router, "get_session_factory", lambda: SF())
    monkeypatch.setattr(evaluation_router, "OnlineEvalRepository", OR)
    response = test_client.get("/evaluation/online-samples")
    assert response.status_code == 200
    assert response.json()["samples"] == []
