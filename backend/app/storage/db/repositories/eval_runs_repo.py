"""Persistence for benchmark runs and online eval samples."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.storage.db.models import BenchmarkCaseResultRecord, BenchmarkRunRecord, OnlineEvalSampleRecord


def _empty_dict() -> dict[str, Any]:
    return {}


def _empty_list() -> list[Any]:
    return []


class BenchmarkRunsRepository:
    """Store and load benchmark suite executions."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_run(
        self,
        *,
        suite_version: str,
        retrieval_mode: str,
        suite_verdict_pass: bool,
        rows_passed: int,
        rows_total: int,
        judge_model: str,
        generation_model: str,
        summary_json: dict[str, Any] | None = None,
        status: str = "completed",
    ) -> BenchmarkRunRecord:
        run = BenchmarkRunRecord(
            suite_version=suite_version,
            retrieval_mode=retrieval_mode,
            status=status,
            suite_verdict_pass=suite_verdict_pass,
            rows_passed=rows_passed,
            rows_total=rows_total,
            judge_model=judge_model,
            generation_model=generation_model,
            summary_json=summary_json or _empty_dict(),
            completed_at=datetime.now(tz=UTC),
        )
        self._session.add(run)
        await self._session.flush()
        return run

    async def add_case_result(
        self,
        run_id: UUID,
        *,
        case_id: str,
        title: str,
        category: str,
        question: str,
        reference_answer: str | None,
        agent_answer: str,
        expected_behavior: str,
        execution_status: str,
        error_message: str | None,
        latency_ms: float,
        classified_operation: str | None,
        executed_operation: str | None,
        intent_matches_expected: bool | None,
        suite_row_pass: bool,
        retrieval_mode: str,
        retrieval_preview: str,
        retrieval_payload_json: dict[str, Any],
        result_payload_json: dict[str, Any],
        citations_json: list[Any],
        intent_reasoning: str,
        judge_payload_json: dict[str, Any],
        usage_json: dict[str, Any],
        cost_usd: float,
        failure_reasons: list[str],
    ) -> BenchmarkCaseResultRecord:
        row = BenchmarkCaseResultRecord(
            run_id=run_id,
            case_id=case_id,
            title=title,
            category=category,
            question=question,
            reference_answer=reference_answer,
            agent_answer=agent_answer,
            expected_behavior=expected_behavior,
            execution_status=execution_status,
            error_message=error_message,
            latency_ms=latency_ms,
            classified_operation=classified_operation,
            executed_operation=executed_operation,
            intent_matches_expected=intent_matches_expected,
            suite_row_pass=suite_row_pass,
            retrieval_mode=retrieval_mode,
            retrieval_preview=retrieval_preview,
            retrieval_payload_json=retrieval_payload_json,
            result_payload_json=result_payload_json,
            citations_json=citations_json,
            intent_reasoning=intent_reasoning,
            judge_payload_json=judge_payload_json,
            usage_json=usage_json,
            cost_usd=cost_usd,
            failure_reasons_json=list(failure_reasons),
        )
        self._session.add(row)
        return row

    async def list_recent(self, limit: int = 30) -> list[BenchmarkRunRecord]:
        q = await self._session.execute(
            select(BenchmarkRunRecord).order_by(BenchmarkRunRecord.started_at.desc()).limit(limit)
        )
        return list(q.scalars().all())

    async def get_by_id(self, run_id: UUID) -> BenchmarkRunRecord | None:
        q = await self._session.execute(
            select(BenchmarkRunRecord)
            .options(selectinload(BenchmarkRunRecord.case_results))
            .where(BenchmarkRunRecord.id == run_id)
        )
        return q.scalar_one_or_none()


class OnlineEvalRepository:
    """Persisted sampled chat turns for review."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_by_run_id(self, run_id: str) -> OnlineEvalSampleRecord | None:
        q = await self._session.execute(
            select(OnlineEvalSampleRecord).where(OnlineEvalSampleRecord.run_id == run_id)
        )
        return q.scalar_one_or_none()

    async def create_sample(
        self,
        *,
        run_id: str,
        query_text: str,
        answer_text: str,
        operation: str,
        source_route: str,
        execution_path_json: list[Any],
        contexts_json: list[str],
        retrieval_payload_json: dict[str, Any] | None,
        citations_count: int,
        latency_ms: float,
        cost_usd: float,
        usage_json: dict[str, Any],
    ) -> OnlineEvalSampleRecord:
        rec = OnlineEvalSampleRecord(
            run_id=run_id,
            query_text=query_text,
            answer_text=answer_text,
            operation=operation,
            source_route=source_route,
            execution_path_json=execution_path_json,
            contexts_json=contexts_json,
            retrieval_payload_json=retrieval_payload_json,
            citations_count=citations_count,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            usage_json=usage_json,
            review_status="pending",
        )
        self._session.add(rec)
        await self._session.flush()
        return rec

    async def list_recent(self, limit: int = 50) -> list[OnlineEvalSampleRecord]:
        q = await self._session.execute(
            select(OnlineEvalSampleRecord).order_by(OnlineEvalSampleRecord.created_at.desc()).limit(limit)
        )
        return list(q.scalars().all())

    async def get_by_id(self, sample_id: UUID) -> OnlineEvalSampleRecord | None:
        q = await self._session.execute(
            select(OnlineEvalSampleRecord).where(OnlineEvalSampleRecord.id == sample_id)
        )
        return q.scalar_one_or_none()

    async def update_review(
        self,
        sample_id: UUID,
        *,
        review_status: str,
        review_note: str | None = None,
    ) -> OnlineEvalSampleRecord | None:
        rec = await self.get_by_id(sample_id)
        if rec is None:
            return None
        rec.review_status = review_status
        rec.review_note = review_note
        return rec

    async def set_judge_payload(self, sample_id: UUID, payload: dict[str, Any]) -> None:
        rec = await self.get_by_id(sample_id)
        if rec is None:
            return
        rec.judge_payload_json = payload
