"""Persist Slack/Monday draft approvals from chat turns (HITL gate)."""

from __future__ import annotations

import hashlib
import json
from app.api.schemas.chat_requests import ChatRequest
from app.api.schemas.query_requests import QueryResponse


def draft_action_from_result(result: dict[str, object]) -> dict[str, object]:
    """Map chat draft result to dispatch-compatible draft_action_json."""
    d = result.get("draft")
    if isinstance(d, dict):
        return {
            "title": str(d.get("title", "Proposed external update")),
            "body": str(d.get("body", "")),
            "target_system": str(d.get("target_system", "pending_selection")).lower(),
        }
    return {"title": "Proposed external update", "body": "", "target_system": "pending_selection"}


def infer_target_from_message(message: str, draft_action: dict[str, object]) -> dict[str, object]:
    """If model left target pending, infer Slack/Monday from user wording."""
    ts = str(draft_action.get("target_system", "")).lower()
    if ts not in ("", "pending_selection"):
        return draft_action
    lower = message.lower()
    if "slack" in lower or "סלאק" in message:
        draft_action["target_system"] = "slack"
    elif "monday" in lower or "מאנדיי" in message:
        draft_action["target_system"] = "monday"
    return draft_action


def payload_hash(draft_action: dict[str, object]) -> str:
    """Stable hash over the dispatch payload."""
    canonical = {
        "title": draft_action.get("title"),
        "body": draft_action.get("body"),
        "target_system": draft_action.get("target_system"),
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def evidence_envelope(
    run_id: str,
    request: ChatRequest,
    qres: QueryResponse,
    payload_hash_hex: str,
) -> dict[str, object]:
    """Evidence + correlation for approval_requests.evidence_json."""
    return {
        "run_id": run_id,
        "payload_hash": payload_hash_hex,
        "user_message": request.message,
        "document_ids": list(request.document_ids),
        "retrieval": qres.retrieval.model_dump(mode="json"),
    }
