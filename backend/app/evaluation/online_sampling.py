"""Deterministic sampling of chat/query turns into persisted online eval records."""

from __future__ import annotations

import hashlib
import logging
from typing import Any, cast

from app.api.schemas.query_requests import OperationType, TokenUsage
from app.core.config import Settings
from app.retrieval.schemas import RetrievalResult
from app.storage.db.repositories.eval_runs_repo import OnlineEvalRepository
from app.storage.db.session import get_session_factory

logger = logging.getLogger(__name__)


def should_sample_online_eval(run_id: str, rate: float) -> bool:
    """Stable pseudo-random sample decision from run_id (0..1 rate)."""
    if rate <= 0.0:
        return False
    if rate >= 1.0:
        return True
    digest = hashlib.sha256(run_id.encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "big") / 2**32
    return val < rate


def contexts_for_online_eval_judge(
    *,
    retrieval_payload_json: dict[str, object] | None,
    contexts_json: list[object],
    max_chunks: int = 16,
) -> list[str]:
    """Build judge context strings from stored full retrieval when possible."""
    if retrieval_payload_json:
        try:
            rr = RetrievalResult.model_validate(retrieval_payload_json)
            out: list[str] = []
            for ch in rr.top_chunks[:max_chunks]:
                t = (ch.content or "").strip()
                if t:
                    out.append(t)
            if out:
                return out
        except Exception:
            logger.warning("online_eval_judge_context: invalid retrieval_payload_json, falling back")
    raw = contexts_json if isinstance(contexts_json, list) else []
    return [str(c) for c in raw if str(c).strip()]


def _answer_from_result(operation: str, result: dict[str, object]) -> str:
    op = cast(OperationType, operation)
    if op == "ask":
        return str(result.get("answer", ""))
    if op == "summarize":
        return str(result.get("summary", ""))
    if op == "compare":
        return str(result.get("comparison", ""))
    if op == "action_items":
        raw = result.get("action_items", [])
        if isinstance(raw, list):
            return "\n".join(str(x) for x in raw)
        return str(raw)
    if op == "draft_external_action":
        draft = result.get("draft")
        if isinstance(draft, dict):
            title = str(draft.get("title", ""))
            body = str(draft.get("body", ""))
            ts = str(draft.get("target_system", ""))
            return f"[{ts}] {title}\n{body}".strip()
    return str(result)


def _contexts_preview(retrieval: RetrievalResult, max_chunks: int = 6, max_chars: int = 800) -> list[str]:
    """Short preview strings for quick human scan (full evidence lives in ``retrieval_payload_json``)."""
    out: list[str] = []
    for ch in retrieval.top_chunks[:max_chunks]:
        t = (ch.content or "").strip()
        if len(t) > max_chars:
            t = t[: max_chars - 1] + "…"
        if t:
            out.append(t)
    return out


def _retrieval_payload_for_storage(retrieval: RetrievalResult) -> dict[str, Any]:
    """Serialize the pipeline retrieval/evidence payload as stored JSON."""
    return cast(dict[str, Any], retrieval.model_dump(mode="json"))


async def maybe_record_online_eval_sample(
    *,
    settings: Settings,
    run_id: str,
    query_text: str,
    operation: str,
    result: dict[str, object],
    retrieval: RetrievalResult,
    execution_path: list[str],
    latency_ms: float,
    cost_usd: float,
    usage: TokenUsage | None,
    source_route: str = "chat",
) -> None:
    """Persist one online eval row when sampling hits (best-effort; logs failures)."""
    try:
        rate = settings.online_eval_sample_rate
        if not should_sample_online_eval(run_id, rate):
            logger.debug(
                "online_eval_sample_skipped rate=%s run_id=%s route=%s",
                rate,
                run_id,
                source_route,
            )
            return
        answer = _answer_from_result(operation, result)
        contexts = _contexts_preview(retrieval)
        retrieval_payload = _retrieval_payload_for_storage(retrieval)
        cit_count = len(retrieval.evidence.citations) if retrieval.evidence else 0
        usage_json: dict[str, Any] = {}
        if usage:
            usage_json = {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            }
        session_factory = get_session_factory()
        async with session_factory() as session:
            repo = OnlineEvalRepository(session)
            existing = await repo.get_by_run_id(run_id)
            if existing is not None:
                logger.info(
                    "online_eval_sample_duplicate_skipped run_id=%s route=%s",
                    run_id,
                    source_route,
                )
                return
            await repo.create_sample(
                run_id=run_id,
                query_text=query_text[:16000],
                answer_text=answer[:24000],
                operation=operation,
                source_route=source_route,
                execution_path_json=list(execution_path),
                contexts_json=contexts,
                retrieval_payload_json=retrieval_payload,
                citations_count=cit_count,
                latency_ms=latency_ms,
                cost_usd=cost_usd,
                usage_json=usage_json,
            )
            await session.commit()
        logger.info(
            "online_eval_sample_persisted run_id=%s route=%s operation=%s",
            run_id,
            source_route,
            operation,
        )
    except Exception:
        logger.exception(
            "online_eval_sample_persist_failed run_id=%s route=%s",
            run_id,
            source_route,
        )
