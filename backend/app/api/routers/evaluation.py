"""Evaluation endpoints: benchmark persistence, proxy overlap metrics, online samples, observability."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

logger = logging.getLogger(__name__)

from fastapi import APIRouter, Body, HTTPException
from pydantic import BaseModel

from app.api.schemas.evaluation import (
    BaselineSuiteJudgeResponse,
    BaselineSuiteJudgeRow,
    BenchmarkCatalogCase,
    BenchmarkCatalogResponse,
    BenchmarkFullRunRequest,
    BenchmarkFullRunResponse,
    BenchmarkFullRunRow,
    BenchmarkJudgeBlock,
    BenchmarkRunListResponse,
    BenchmarkRunSummary,
    CostEventView,
    EvaluationSummaryResponse,
    JudgeTurnRequest,
    JudgeTurnResponse,
    OnlineEvalListResponse,
    OnlineEvalReviewRequest,
    OnlineEvalSampleItem,
    RagasCaseResult,
    RagasRunRequest,
    RagasRunResponse,
    RagasSuiteCatalogItem,
    RagasSuiteCatalogResponse,
    ScoreTurnRequest,
    ScoreTurnResponse,
)
from app.api.schemas.query_requests import TokenUsage
from app.core.config import get_settings
from app.evaluation.benchmark_persist import persist_full_benchmark
from app.evaluation.benchmark_runner import run_full_benchmark_suite
from app.evaluation.baseline_report import enrich_baseline_case_row
from app.evaluation.baseline_suite import BASELINE_SUITE, SUITE_VERSION
from app.evaluation.llm_judge import judge_agent_turn, judge_baseline_case
from app.evaluation.online_sampling import contexts_for_online_eval_judge
from app.evaluation.ragas_runner import RagasHarness, score_turn_for_ui
from app.evaluation.turn_embedding_boost import enhance_turn_with_embeddings, merge_lexical_notes
from app.storage.db.models import BenchmarkCaseResultRecord, OnlineEvalSampleRecord
from app.storage.db.repositories.approvals_repo import ApprovalsRepository
from app.storage.db.repositories.documents_repo import DocumentsRepository
from app.storage.db.repositories.eval_runs_repo import BenchmarkRunsRepository, OnlineEvalRepository
from app.storage.db.session import get_session_factory

router = APIRouter()


def normalize_online_eval_review_status_for_api(stored: str | None) -> str:
    """Map DB review_status to API-facing pending | judged | skipped (legacy human labels → judged)."""
    s = (stored or "pending").strip().lower()
    if s in ("helpful", "not_helpful"):
        return "judged"
    if s in ("pending", "skipped", "judged"):
        return s
    return s


def _online_eval_item_from_record(rec: OnlineEvalSampleRecord) -> OnlineEvalSampleItem:
    j = rec.judge_payload_json if isinstance(rec.judge_payload_json, dict) else None
    judge_used = bool(j and j.get("used"))
    jv: str | None = None
    jf: str | None = None
    if j:
        if j.get("verdict") is not None:
            jv = str(j.get("verdict"))
        raw_f = j.get("short_finding")
        if raw_f is not None and str(raw_f).strip():
            jf = str(raw_f).strip()
    return OnlineEvalSampleItem(
        id=rec.id,
        run_id=rec.run_id,
        created_at=rec.created_at.isoformat(),
        query_text=rec.query_text,
        answer_text=rec.answer_text,
        operation=rec.operation,
        source_route=rec.source_route,
        citations_count=rec.citations_count,
        latency_ms=float(rec.latency_ms),
        cost_usd=float(rec.cost_usd),
        review_status=normalize_online_eval_review_status_for_api(rec.review_status),
        review_note=rec.review_note,
        judge_used=judge_used,
        judge_verdict=jv,
        judge_short_finding=jf,
    )


def _serialize_benchmark_row(row: dict[str, Any]) -> dict[str, Any]:
    """Make benchmark row JSON-safe (RetrievalResult → dict)."""
    out = dict(row)
    ret = out.get("retrieval")
    if isinstance(ret, BaseModel):
        out["retrieval"] = ret.model_dump(mode="json")
    return out


def _bench_row_from_db(cr: BenchmarkCaseResultRecord) -> BenchmarkFullRunRow:
    """Rebuild API row from persisted benchmark_case_results."""
    j = cr.judge_payload_json or {}
    if not isinstance(j, dict):
        j = {}
    judge = BenchmarkJudgeBlock(
        used=bool(j.get("used")),
        verdict=str(j.get("verdict", "skipped")),
        grounded_in_context=j.get("grounded_in_context") if isinstance(j.get("grounded_in_context"), bool) else None,
        answers_question=j.get("answers_question") if isinstance(j.get("answers_question"), bool) else None,
        matches_expectation=j.get("matches_expectation")
        if isinstance(j.get("matches_expectation"), bool)
        else None,
        short_finding=str(j.get("short_finding", "")),
        faithfulness_1_5=j.get("faithfulness_1_5") if isinstance(j.get("faithfulness_1_5"), int) else None,
        relevance_1_5=j.get("relevance_1_5") if isinstance(j.get("relevance_1_5"), int) else None,
    )
    u = cr.usage_json or {}
    usage = TokenUsage(
        prompt_tokens=int(u.get("prompt_tokens", 0)),
        completion_tokens=int(u.get("completion_tokens", 0)),
        total_tokens=int(u.get("total_tokens", 0)),
    )
    cit = cr.citations_json if isinstance(cr.citations_json, list) else []
    citations = [dict(x) for x in cit if isinstance(x, dict)]
    fr = cr.failure_reasons_json if isinstance(cr.failure_reasons_json, list) else []
    failures = [str(x) for x in fr]
    return BenchmarkFullRunRow(
        test_id=cr.case_id,
        title=cr.title,
        category=cr.category,
        expected_behavior=cr.expected_behavior,
        question=cr.question,
        reference_answer=cr.reference_answer,
        expected_tools=[],
        execution_status=cr.execution_status,
        error=cr.error_message,
        latency_ms=float(cr.latency_ms),
        classified_operation=cr.classified_operation,
        executed_operation=cr.executed_operation,
        intent_matches_expected=bool(cr.intent_matches_expected)
        if cr.intent_matches_expected is not None
        else False,
        suite_row_pass=bool(cr.suite_row_pass),
        intent_reasoning=cr.intent_reasoning,
        agent_answer=cr.agent_answer,
        result_payload=dict(cr.result_payload_json or {}),
        retrieval=dict(cr.retrieval_payload_json or {}),
        retrieval_preview=cr.retrieval_preview,
        citations=citations,
        usage=usage,
        cost_usd=float(cr.cost_usd),
        matches_expected_tools=bool(cr.intent_matches_expected),
        matches_expected_behavior=j.get("matches_expectation")
        if isinstance(j.get("matches_expectation"), bool)
        else None,
        actual_tools=[],
        judge=judge,
        failure_reasons=failures,
        retrieval_source=cr.retrieval_mode,
    )


def _read_recent_cost_events(limit: int = 20) -> list[CostEventView]:
    """Read latest cost events from JSONL file (tail-style)."""
    settings = get_settings()
    path = settings.cost_log_path
    if not path.exists():
        return []
    rows: list[CostEventView] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        rows.append(
            CostEventView(
                operation=str(payload.get("operation", "unknown")),
                tokens_in=int(payload.get("tokens_in", 0)),
                tokens_out=int(payload.get("tokens_out", 0)),
                usd_cost=float(payload.get("usd_cost", 0.0)),
                timestamp=str(payload.get("timestamp", "")),
            )
        )
    return rows[-limit:]


@router.get("/summary", response_model=EvaluationSummaryResponse, summary="Get evaluation summary")
async def get_evaluation_summary() -> EvaluationSummaryResponse:
    """Return a product-facing evaluation and observability overview."""
    settings = get_settings()
    cost_rows = _read_recent_cost_events(limit=20)
    total_calls = len(cost_rows)
    total_tokens_in = sum(row.tokens_in for row in cost_rows)
    total_tokens_out = sum(row.tokens_out for row in cost_rows)
    cost_total = sum(row.usd_cost for row in cost_rows)
    avg_cost = (cost_total / total_calls) if total_calls else 0.0
    budget_pct = (cost_total / settings.hard_budget_usd * 100.0) if settings.hard_budget_usd > 0 else 0.0

    session_factory = get_session_factory()
    async with session_factory() as session:
        documents_repo = DocumentsRepository(session)
        approvals_repo = ApprovalsRepository(session)
        documents = await documents_repo.list_recent(limit=10)
        approvals = await approvals_repo.list_recent(limit=10)

    try:
        import ragas  # noqa: F401

        ragas_available = True
    except Exception:  # noqa: BLE001
        ragas_available = False

    return EvaluationSummaryResponse(
        cost_total_usd=round(cost_total, 8),
        hard_budget_usd=settings.hard_budget_usd,
        budget_utilization_pct=round(budget_pct, 2),
        total_calls=total_calls,
        total_tokens_in=total_tokens_in,
        total_tokens_out=total_tokens_out,
        avg_cost_per_call_usd=round(avg_cost, 8),
        ragas_available=ragas_available,
        langsmith_enabled=bool(settings.langsmith_api_key),
        langsmith_project=settings.langsmith_project,
        recent_cost_events=cost_rows,
        recent_documents=[
            {
                "document_id": str(record.id),
                "filename": record.filename,
                "status": record.status,
                "updated_at": record.updated_at.isoformat(),
            }
            for record in documents
        ],
        recent_approvals=[
            {
                "approval_id": str(record.id),
                "status": record.status,
                "target_system": record.draft_action_json.get("target_system"),
                "updated_at": record.updated_at.isoformat(),
            }
            for record in approvals
        ],
    )


@router.post("/judge-turn", response_model=JudgeTurnResponse, summary="Offline LLM judge for one agent turn")
async def judge_turn(request: JudgeTurnRequest) -> JudgeTurnResponse:
    """Structured verdict for Evaluation UI (no token-overlap proxy)."""
    out = await judge_agent_turn(
        question=request.question,
        answer=request.answer,
        contexts=request.contexts,
        expect_judge_grounded=request.expect_judge_grounded,
    )
    return JudgeTurnResponse(
        verdict=str(out.get("verdict", "skipped")),
        grounded_in_context=out.get("grounded_in_context") if isinstance(out.get("grounded_in_context"), bool) else None,
        answers_question=out.get("answers_question") if isinstance(out.get("answers_question"), bool) else None,
        matches_expectation=out.get("matches_expectation")
        if isinstance(out.get("matches_expectation"), bool)
        else None,
        short_finding=str(out.get("short_finding", "")),
        used=bool(out.get("used")),
        error=out.get("error") if isinstance(out.get("error"), str) else None,
        faithfulness_1_5=out.get("faithfulness_1_5") if isinstance(out.get("faithfulness_1_5"), int) else None,
        relevance_1_5=out.get("relevance_1_5") if isinstance(out.get("relevance_1_5"), int) else None,
    )


@router.get(
    "/benchmark/catalog",
    response_model=BenchmarkCatalogResponse,
    summary="Fixed benchmark suite catalog (all stored tests, no execution)",
)
async def get_benchmark_catalog() -> BenchmarkCatalogResponse:
    """Return predefined benchmark rows for the Eval page fixed table."""
    cases = [
        BenchmarkCatalogCase(
            test_id=c.id,
            title=c.title,
            category=c.category,
            expected_behavior=c.validates,
            expected_tools=list(c.expected_tools),
            question=c.question,
            reference_answer=c.answer or None,
            edge_kind=c.edge_kind,
            expect_judge_grounded=c.expect_judge_grounded,
            expect_strict_suite_match=c.expect_strict_suite_match,
        )
        for c in BASELINE_SUITE
    ]
    return BenchmarkCatalogResponse(suite_version=SUITE_VERSION, cases=cases)


@router.post(
    "/benchmark/full-run",
    response_model=BenchmarkFullRunResponse,
    summary="Run full benchmark suite, persist run, return rows",
)
async def run_benchmark_full_pipeline(
    body: BenchmarkFullRunRequest = Body(default_factory=BenchmarkFullRunRequest),
) -> BenchmarkFullRunResponse:
    """Intent (diagnostic) → LangGraph agent loop → LLM judge. Retrieval source: isolated vs e2e per request/env."""
    raw = await run_full_benchmark_suite(retrieval_mode=body.retrieval_mode)
    rows = [BenchmarkFullRunRow.model_validate(_serialize_benchmark_row(r)) for r in raw["rows"]]
    run_id: UUID | None = None
    try:
        run_id = await persist_full_benchmark(raw)
    except Exception:
        logger.exception(
            "Benchmark persist to Postgres failed; response omits run_id. "
            "Check POSTGRES_* / Docker and server logs; JSON fields are sanitized before insert."
        )
        run_id = None
    return BenchmarkFullRunResponse(
        run_id=run_id,
        suite_verdict_pass=bool(raw["suite_verdict_pass"]),
        rows_passed=int(raw["rows_passed"]),
        rows_total=int(raw["rows_total"]),
        executed_at=str(raw["executed_at"]),
        judge_model=str(raw["judge_model"]),
        generation_model=str(raw["generation_model"]),
        retrieval_mode=str(raw.get("retrieval_mode", "isolated")),
        rows=rows,
    )


@router.get(
    "/benchmark/runs",
    response_model=BenchmarkRunListResponse,
    summary="List persisted benchmark runs (newest first)",
)
async def list_benchmark_runs(limit: int = 30) -> BenchmarkRunListResponse:
    session_factory = get_session_factory()
    async with session_factory() as session:
        repo = BenchmarkRunsRepository(session)
        runs = await repo.list_recent(limit=min(limit, 100))
    items = [
        BenchmarkRunSummary(
            run_id=r.id,
            suite_version=r.suite_version,
            retrieval_mode=r.retrieval_mode,
            started_at=r.started_at.isoformat(),
            completed_at=r.completed_at.isoformat() if r.completed_at else None,
            suite_verdict_pass=r.suite_verdict_pass,
            rows_passed=r.rows_passed,
            rows_total=r.rows_total,
            judge_model=r.judge_model,
            generation_model=r.generation_model,
        )
        for r in runs
    ]
    return BenchmarkRunListResponse(runs=items)


@router.get(
    "/benchmark/runs/latest",
    response_model=BenchmarkFullRunResponse,
    summary="Latest persisted benchmark run (full rows)",
)
async def get_latest_benchmark_run() -> BenchmarkFullRunResponse:
    session_factory = get_session_factory()
    async with session_factory() as session:
        repo = BenchmarkRunsRepository(session)
        runs = await repo.list_recent(limit=1)
        if not runs:
            raise HTTPException(status_code=404, detail="no benchmark runs stored yet")
        full = await repo.get_by_id(runs[0].id)
    if full is None:
        raise HTTPException(status_code=404, detail="run not found")
    cases = sorted(full.case_results, key=lambda c: c.case_id)
    rows = [_bench_row_from_db(c) for c in cases]
    return BenchmarkFullRunResponse(
        run_id=full.id,
        suite_verdict_pass=full.suite_verdict_pass,
        rows_passed=full.rows_passed,
        rows_total=full.rows_total,
        executed_at=full.completed_at.isoformat() if full.completed_at else full.started_at.isoformat(),
        judge_model=full.judge_model,
        generation_model=full.generation_model,
        retrieval_mode=full.retrieval_mode,
        rows=rows,
    )


@router.get(
    "/benchmark/runs/{run_id}",
    response_model=BenchmarkFullRunResponse,
    summary="One persisted benchmark run by id",
)
async def get_benchmark_run(run_id: UUID) -> BenchmarkFullRunResponse:
    session_factory = get_session_factory()
    async with session_factory() as session:
        repo = BenchmarkRunsRepository(session)
        full = await repo.get_by_id(run_id)
    if full is None:
        raise HTTPException(status_code=404, detail="run not found")
    cases = sorted(full.case_results, key=lambda c: c.case_id)
    rows = [_bench_row_from_db(c) for c in cases]
    return BenchmarkFullRunResponse(
        run_id=full.id,
        suite_verdict_pass=full.suite_verdict_pass,
        rows_passed=full.rows_passed,
        rows_total=full.rows_total,
        executed_at=full.completed_at.isoformat() if full.completed_at else full.started_at.isoformat(),
        judge_model=full.judge_model,
        generation_model=full.generation_model,
        retrieval_mode=full.retrieval_mode,
        rows=rows,
    )


@router.get(
    "/online-samples",
    response_model=OnlineEvalListResponse,
    summary="Recent sampled runs for online LLM judge / skip review",
)
async def list_online_eval_samples(limit: int = 40) -> OnlineEvalListResponse:
    session_factory = get_session_factory()
    async with session_factory() as session:
        repo = OnlineEvalRepository(session)
        rows = await repo.list_recent(limit=min(limit, 100))
    items = [_online_eval_item_from_record(r) for r in rows]
    return OnlineEvalListResponse(samples=items)


@router.patch("/online-samples/{sample_id}/review", response_model=OnlineEvalSampleItem)
async def patch_online_eval_review(sample_id: UUID, body: OnlineEvalReviewRequest) -> OnlineEvalSampleItem:
    """Mark a sample as skipped (only action besides POST …/judge)."""
    _ = body.review_status
    session_factory = get_session_factory()
    async with session_factory() as session:
        repo = OnlineEvalRepository(session)
        rec = await repo.update_review(sample_id, review_status="skipped", review_note=None)
        if rec is None:
            raise HTTPException(status_code=404, detail="sample not found")
        await session.commit()
        await session.refresh(rec)
    return _online_eval_item_from_record(rec)


@router.post("/online-samples/{sample_id}/judge", response_model=OnlineEvalSampleItem)
async def judge_online_eval_sample(sample_id: UUID) -> OnlineEvalSampleItem:
    """Run offline LLM judge on stored contexts + answer (requires OPENAI_API_KEY)."""
    settings = get_settings()
    session_factory = get_session_factory()
    async with session_factory() as session:
        repo = OnlineEvalRepository(session)
        rec = await repo.get_by_id(sample_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="sample not found")
        rp = rec.retrieval_payload_json if isinstance(rec.retrieval_payload_json, dict) else None
        cj = rec.contexts_json if isinstance(rec.contexts_json, list) else []
        contexts = contexts_for_online_eval_judge(
            retrieval_payload_json=rp,
            contexts_json=cj,
        )
        out = await judge_agent_turn(
            question=rec.query_text,
            answer=rec.answer_text,
            contexts=contexts,
            expect_judge_grounded=True,
            settings=settings,
        )
        rec.judge_payload_json = dict(out)
        rec.review_status = "judged"
        rec.review_note = None
        await session.commit()
        await session.refresh(rec)
    return _online_eval_item_from_record(rec)


@router.get(
    "/baseline-suite/judge-run",
    response_model=BaselineSuiteJudgeResponse,
    summary="Run baseline golden suite with offline LLM judge only",
)
async def run_baseline_suite_judge_only() -> BaselineSuiteJudgeResponse:
    """No proxy/RAGAS metrics — judge rows only."""
    settings = get_settings()
    executed_at = datetime.now(tz=UTC).isoformat()
    judge_model = settings.eval_judge_model
    rows: list[BaselineSuiteJudgeRow] = []
    for case in BASELINE_SUITE:
        fj = await judge_baseline_case(case)
        used = bool(fj.get("used"))
        g = fj.get("grounded_in_context")
        aq = fj.get("answers_question")
        mx = fj.get("matches_expectation")
        f15 = fj.get("faithfulness_1_5")
        r15 = fj.get("relevance_1_5")
        ctx_joined = "\n\n".join(case.contexts)
        ctx_preview = ctx_joined if len(ctx_joined) <= 1200 else ctx_joined[:1197] + "…"
        rows.append(
            BaselineSuiteJudgeRow(
                test_id=case.id,
                title=case.title,
                edge_kind=case.edge_kind,
                expected_behavior=case.validates,
                judge_verdict=str(fj.get("verdict", "skipped")),
                grounded=g if isinstance(g, bool) else None,
                answers_question=aq if isinstance(aq, bool) else None,
                matches_expected=mx if isinstance(mx, bool) else None,
                short_finding=str(fj.get("findings", "")),
                faithfulness_1_5=f15 if isinstance(f15, int) else None,
                relevance_1_5=r15 if isinstance(r15, int) else None,
                judge_used=used,
                category=case.category,
                question=case.question,
                golden_context_preview=ctx_preview,
                reference_answer=case.answer,
            )
        )
    rows_total = len(rows)
    rows_passed = sum(1 for r in rows if r.matches_expected is True)
    suite_verdict_pass = (
        rows_total > 0
        and all(r.judge_used for r in rows)
        and all(r.matches_expected is True for r in rows)
    )
    return BaselineSuiteJudgeResponse(
        suite_verdict_pass=suite_verdict_pass,
        rows_passed=rows_passed,
        rows_total=rows_total,
        executed_at=executed_at,
        judge_model=judge_model,
        rows=rows,
    )


@router.post("/score-turn", response_model=ScoreTurnResponse, summary="Score one agent turn (proxy metrics for UI)")
async def score_turn(request: ScoreTurnRequest) -> ScoreTurnResponse:
    """Faithfulness, relevance, recall, precision, and optional citation correctness for a single run."""
    cite = request.citation_texts
    lexical = score_turn_for_ui(
        question=request.question,
        answer=request.answer,
        contexts=request.contexts,
        citation_texts=cite if cite else None,
    )
    scoring_notes = merge_lexical_notes()
    final, extra_notes = await enhance_turn_with_embeddings(
        question=request.question,
        answer=request.answer,
        contexts=request.contexts,
        citation_texts=cite if cite else None,
        lexical=lexical,
    )
    scoring_notes.extend(extra_notes)
    embedding_boost_applied = bool(final.pop("embedding_boost_applied", False))
    return ScoreTurnResponse(
        faithfulness_proxy=float(final["faithfulness_proxy"]),
        answer_relevancy_proxy=float(final["answer_relevancy_proxy"]),
        context_recall_proxy=float(final["context_recall_proxy"]),
        context_precision_proxy=float(final["context_precision_proxy"]),
        citation_correctness_proxy=final["citation_correctness_proxy"] if final["citation_correctness_proxy"] is not None else None,
        overall_pass=bool(final["overall_pass"]),
        metric_cards=final["metric_cards"] if isinstance(final["metric_cards"], list) else [],
        scoring_notes=scoring_notes,
        embedding_boost_applied=embedding_boost_applied,
    )


@router.post(
    "/ragas",
    response_model=RagasRunResponse,
    summary="Lexical proxy overlap harness (legacy path; not full Ragas metrics)",
)
async def run_ragas(request: RagasRunRequest) -> RagasRunResponse:
    """Deterministic token/n-gram proxy scores; optional ragas package import check only."""
    harness = RagasHarness()
    result = harness.run(
        questions=request.questions,
        answers=request.answers,
        contexts=request.contexts,
    )
    status = str(result.get("status", "unknown"))
    metrics = result.get("metrics", {})
    metrics_payload = metrics if isinstance(metrics, dict) else {}
    metric_rows = result.get("metric_rows", [])
    metric_rows_payload = metric_rows if isinstance(metric_rows, list) else []
    ragas_available = bool(result.get("ragas_available", status != "ragas_unavailable"))
    overall_pass = bool(result.get("overall_pass", False))

    notes: list[str] = []
    if status == "empty":
        notes.append("No questions were provided. Add at least one QA/context row.")
    if status == "ragas_unavailable":
        notes.append("Ragas package is not installed or not importable in this environment.")
    if status == "proxy_ready":
        notes.append("Using lexical proxy metrics (ragas package unavailable to import).")
    if status == "ready":
        notes.append("Ragas package imports, but scores are still lexical proxies — not full Ragas metrics.")

    return RagasRunResponse(
        status=status,
        ragas_available=ragas_available,
        overall_pass=overall_pass,
        evaluation_source="custom_input",
        question_count=len(request.questions),
        answer_count=len(request.answers),
        context_count=len(request.contexts),
        metrics=metrics_payload,
        metric_rows=metric_rows_payload,
        notes=notes,
        case_results=[],
        suite_version=None,
        aggregate_proxy_pass=overall_pass,
    )


@router.get("/ragas/suite", response_model=RagasSuiteCatalogResponse, summary="Predefined RAG evaluation suite catalog")
async def get_ragas_suite_catalog() -> RagasSuiteCatalogResponse:
    """Return the static test catalog (ids, intent, edge labels) without running metrics."""
    cases = [
        RagasSuiteCatalogItem(
            id=c.id,
            title=c.title,
            category=c.category,
            validates=c.validates,
            edge_kind=c.edge_kind,
            expect_row_pass=c.expect_row_pass,
            expect_judge_grounded=c.expect_judge_grounded,
        )
        for c in BASELINE_SUITE
    ]
    return RagasSuiteCatalogResponse(suite_version=SUITE_VERSION, cases=cases)


@router.get(
    "/ragas/baseline",
    response_model=RagasRunResponse,
    summary="Run fixed baseline suite (lexical proxy + optional LLM judge)",
)
async def run_ragas_baseline(include_llm_judge: bool = False) -> RagasRunResponse:
    """Per-case lexical proxy scores; optional OpenAI JSON judge per golden row (not live agent traffic).

    Set ``include_llm_judge=true`` to run an OpenAI JSON judge per row (qualitative findings; not live agent).
    """
    harness = RagasHarness()
    result = harness.run_suite(BASELINE_SUITE)

    status = str(result.get("status", "unknown"))
    metric_rows = result.get("metric_rows", [])
    metric_rows_payload = metric_rows if isinstance(metric_rows, list) else []
    metrics = result.get("metrics", {})
    metrics_payload = metrics if isinstance(metrics, dict) else {}
    ragas_available = bool(result.get("ragas_available", status != "ragas_unavailable"))
    suite_pass = bool(result.get("overall_pass", False))
    aggregate_proxy_pass = bool(result.get("aggregate_proxy_pass", False))

    raw_cases = result.get("case_results", [])
    case_results_list = raw_cases if isinstance(raw_cases, list) else []

    llm_judge_enabled = include_llm_judge
    judge_used_any = False
    judge_all_match: bool | None = None

    if include_llm_judge:
        merged: list[dict[str, object]] = []
        for row, case in zip(case_results_list, BASELINE_SUITE, strict=True):
            row_dict = dict(row) if isinstance(row, dict) else {}
            j = await judge_baseline_case(case)
            row_dict["llm_judge"] = j
            if bool(j.get("used")):
                judge_used_any = True
            merged.append(row_dict)
        case_results_list = merged
        if judge_used_any:
            judge_all_match = all(
                bool(r.get("llm_judge", {}).get("matches_expectation"))
                for r in case_results_list
                if isinstance(r, dict) and r.get("llm_judge") and r["llm_judge"].get("used")
            )
        else:
            judge_all_match = None

    enriched_cases: list[dict[str, object]] = []
    for row, case in zip(case_results_list, BASELINE_SUITE, strict=True):
        row_dict = dict(row) if isinstance(row, dict) else {}
        enrich_baseline_case_row(row_dict, case, judge_enabled=include_llm_judge)
        enriched_cases.append(row_dict)
    case_results_list = enriched_cases

    case_results_payload = [
        RagasCaseResult.model_validate(row) if isinstance(row, dict) else row for row in case_results_list
    ]

    overall_pass = suite_pass
    if include_llm_judge and judge_used_any and judge_all_match is not None:
        overall_pass = suite_pass and judge_all_match

    notes = [
        "Baseline suite: app/evaluation/baseline_suite.py — overall_pass is True when each row matches its expectation.",
        "Rows with expect_row_pass=false are edge cases: we expect low proxy scores (metric_pass false).",
    ]
    if status == "proxy_ready":
        notes.append("Ragas package is unavailable; proxy metrics are used.")
    if status == "ready":
        notes.append("Ragas import is available; proxy scores are unchanged for reproducibility.")
    if include_llm_judge:
        notes.append(
            "LLM judge: one model call per row on golden Q/A/context (qualitative; use EVAL_JUDGE_MODEL). "
            "overall_pass combines proxy suite pass with judge alignment when the judge actually ran.",
        )
        if not judge_used_any:
            notes.append("LLM judge did not run (e.g. OPENAI_API_KEY missing); overall_pass reflects proxy only.")
    notes.append(
        "Proxy Rel/Faith/Recall/Prec are deterministic token overlap on each golden row — they do not change when "
        "the LLM judge runs. Judge scores and findings are in metrics_judge, judge_verdict, and short_finding.",
    )

    return RagasRunResponse(
        status=status,
        ragas_available=ragas_available,
        overall_pass=overall_pass,
        evaluation_source="baseline_suite",
        question_count=len(BASELINE_SUITE),
        answer_count=len(BASELINE_SUITE),
        context_count=len(BASELINE_SUITE),
        metrics=metrics_payload,
        metric_rows=metric_rows_payload,
        notes=notes,
        case_results=case_results_payload,
        suite_version=SUITE_VERSION,
        aggregate_proxy_pass=aggregate_proxy_pass,
        llm_judge_enabled=llm_judge_enabled,
        llm_judge_overall_pass=judge_all_match,
    )
