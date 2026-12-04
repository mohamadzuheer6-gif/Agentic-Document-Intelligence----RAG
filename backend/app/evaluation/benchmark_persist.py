"""Persist full benchmark suite results to Postgres."""

from __future__ import annotations

import json
import logging
from typing import Any
from uuid import UUID

from app.evaluation.baseline_suite import SUITE_VERSION
from app.storage.db.repositories.eval_runs_repo import BenchmarkRunsRepository
from app.storage.db.session import get_session_factory

logger = logging.getLogger(__name__)


def _json_safe(value: Any) -> Any:
    """Coerce nested structures to JSON-native types so Postgres JSON/JSONB accepts them."""
    try:
        return json.loads(json.dumps(value, default=str))
    except (TypeError, ValueError) as exc:
        logger.warning("benchmark persist: JSON coerce failed (%s); using empty fallback", exc)
        return {}


def _json_safe_dict(value: Any) -> dict[str, Any]:
    out = _json_safe(value)
    return out if isinstance(out, dict) else {}


def _json_safe_list(value: Any) -> list[Any]:
    out = _json_safe(value)
    return out if isinstance(out, list) else []


async def persist_full_benchmark(raw: dict[str, Any]) -> UUID:
    """Store aggregate run + per-case rows; returns new run id."""
    session_factory = get_session_factory()
    async with session_factory() as session:
        repo = BenchmarkRunsRepository(session)
        run = await repo.create_run(
            suite_version=SUITE_VERSION,
            retrieval_mode=str(raw.get("retrieval_mode", "isolated")),
            suite_verdict_pass=bool(raw.get("suite_verdict_pass")),
            rows_passed=int(raw.get("rows_passed", 0)),
            rows_total=int(raw.get("rows_total", 0)),
            judge_model=str(raw.get("judge_model", "")),
            generation_model=str(raw.get("generation_model", "")),
            summary_json=_json_safe_dict({"executed_at": raw.get("executed_at")}),
        )
        for row in raw.get("rows", []):
            r = row.get("retrieval")
            if hasattr(r, "model_dump"):
                retrieval_payload = _json_safe_dict(r.model_dump(mode="json"))
            else:
                retrieval_payload = _json_safe_dict(dict(r) if isinstance(r, dict) else {})
            usage = row.get("usage")
            usage_json: dict[str, Any] = {}
            if hasattr(usage, "model_dump"):
                usage_json = _json_safe_dict(usage.model_dump(mode="json"))
            elif isinstance(usage, dict):
                usage_json = _json_safe_dict(usage)
            rp = row.get("result_payload")
            result_payload_json = _json_safe_dict(dict(rp) if isinstance(rp, dict) else {})
            cit_raw = row.get("citations") or []
            citations_json = _json_safe_list([dict(x) for x in cit_raw if isinstance(x, dict)])
            await repo.add_case_result(
                run.id,
                case_id=str(row.get("test_id", "")),
                title=str(row.get("title", "")),
                category=str(row.get("category", "")),
                question=str(row.get("question", "")),
                reference_answer=row.get("reference_answer"),
                agent_answer=str(row.get("agent_answer", "")),
                expected_behavior=str(row.get("expected_behavior", "")),
                execution_status=str(row.get("execution_status", "")),
                error_message=row.get("error_message") or row.get("error"),
                latency_ms=float(row.get("latency_ms", 0.0)),
                classified_operation=row.get("classified_operation"),
                executed_operation=row.get("executed_operation"),
                intent_matches_expected=row.get("intent_matches_expected"),
                suite_row_pass=bool(row.get("suite_row_pass")),
                retrieval_mode=str(row.get("retrieval_source", raw.get("retrieval_mode", "isolated"))),
                retrieval_preview=str(row.get("retrieval_preview", "")),
                retrieval_payload_json=retrieval_payload,
                result_payload_json=result_payload_json,
                citations_json=citations_json,
                intent_reasoning=str(row.get("intent_reasoning", "")),
                judge_payload_json=_json_safe_dict(row.get("judge") or {}),
                usage_json=usage_json,
                cost_usd=float(row.get("cost_usd", 0.0)),
                failure_reasons=[str(x) for x in (row.get("failure_reasons") or [])],
            )
        await session.commit()
        return run.id
