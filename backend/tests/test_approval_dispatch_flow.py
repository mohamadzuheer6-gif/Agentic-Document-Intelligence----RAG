"""Approval-required external dispatch behavior tests."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

import app.api.routers.approvals as approvals_router


class _FakeSessionContext:
    def __init__(self) -> None:
        self.session = object()

    async def __aenter__(self) -> object:
        return self.session

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> bool:
        return False


def _fake_session_factory() -> _FakeSessionContext:
    return _FakeSessionContext()


@dataclass
class _ApprovalStore:
    approval_id: UUID = field(default_factory=uuid4)
    status: str = "PENDING"
    reason: str | None = None
    draft_action: dict[str, object] = None  # type: ignore[assignment]
    evidence: dict[str, object] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.draft_action = {
            "target_system": "slack",
            "title": "Draft update",
            "body": "Proposed content",
        }
        self.evidence = {"citations": [{"source": "a.pdf", "page": 1, "score": 0.9}]}


def test_dispatch_blocked_until_approved(
    test_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """External action should be blocked when approval is not approved."""
    store = _ApprovalStore()

    class FakeApprovalsRepository:
        def __init__(self, _: object) -> None:
            pass

        async def create(self, draft_action_json: dict[str, object], evidence_json: dict[str, object]) -> SimpleNamespace:
            store.draft_action = draft_action_json
            store.evidence = evidence_json
            store.status = "PENDING"
            return self._record()

        async def set_status(self, approval_id: UUID, status: str, reason: str | None = None) -> None:
            if approval_id == store.approval_id:
                store.status = status
                store.reason = reason

        async def get_by_id(self, approval_id: UUID) -> SimpleNamespace | None:
            if approval_id != store.approval_id:
                return None
            return self._record()

        def _record(self) -> SimpleNamespace:
            return SimpleNamespace(
                id=store.approval_id,
                status=store.status,
                draft_action_json=store.draft_action,
                evidence_json=store.evidence,
                reason=store.reason,
                updated_at=datetime.now(tz=UTC),
            )

    class FakeDispatchAuditRepository:
        def __init__(self, _: object) -> None:
            pass

        async def create(self, **_: object) -> SimpleNamespace:
            return SimpleNamespace()

    class FakeIdempotencyService:
        async def acquire(self, key: str, ttl_seconds: int = 3600) -> bool:
            return True

    class FakeSlackService:
        async def dispatch(self, title: str, body: str) -> dict[str, object]:
            return {"status": "sent", "title": title, "body": body}

    class FakeMondayService:
        async def create_item(self, title: str, body: str) -> dict[str, object]:
            return {"status": "sent", "title": title, "body": body}

    monkeypatch.setattr(approvals_router, "ApprovalsRepository", FakeApprovalsRepository)
    monkeypatch.setattr(approvals_router, "DispatchAuditRepository", FakeDispatchAuditRepository)
    monkeypatch.setattr(approvals_router, "IdempotencyService", FakeIdempotencyService)
    monkeypatch.setattr(approvals_router, "SlackDispatchService", FakeSlackService)
    monkeypatch.setattr(approvals_router, "MondayDispatchService", FakeMondayService)
    monkeypatch.setattr(approvals_router, "get_session_factory", lambda: _fake_session_factory)

    create_response = test_client.post(
        "/approvals",
        json={"draft_action": store.draft_action, "evidence": store.evidence},
    )
    assert create_response.status_code == 201
    created_id = create_response.json()["approval_id"]

    blocked_response = test_client.post(
        f"/approvals/{created_id}/dispatch",
        json={"idempotency_key": "req-1"},
    )
    assert blocked_response.status_code == 409
    assert "approval required" in blocked_response.json()["detail"]

    approved_response = test_client.post(
        f"/approvals/{created_id}/approve",
        json={"reason": "verified"},
    )
    assert approved_response.status_code == 200
    assert approved_response.json()["status"] == "APPROVED"

    sent_response = test_client.post(
        f"/approvals/{created_id}/dispatch",
        json={"idempotency_key": "req-2"},
    )
    assert sent_response.status_code == 200
    assert sent_response.json()["status"] == "sent"


def test_reject_flow_and_evidence_preserved(
    test_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rejecting approval keeps evidence and blocks external action."""
    store = _ApprovalStore()

    class FakeApprovalsRepository:
        def __init__(self, _: object) -> None:
            pass

        async def create(self, draft_action_json: dict[str, object], evidence_json: dict[str, object]) -> SimpleNamespace:
            store.draft_action = draft_action_json
            store.evidence = evidence_json
            store.status = "PENDING"
            return self._record()

        async def set_status(self, approval_id: UUID, status: str, reason: str | None = None) -> None:
            if approval_id == store.approval_id:
                store.status = status
                store.reason = reason

        async def get_by_id(self, approval_id: UUID) -> SimpleNamespace | None:
            if approval_id != store.approval_id:
                return None
            return self._record()

        def _record(self) -> SimpleNamespace:
            return SimpleNamespace(
                id=store.approval_id,
                status=store.status,
                draft_action_json=store.draft_action,
                evidence_json=store.evidence,
                reason=store.reason,
                updated_at=datetime.now(tz=UTC),
            )

    class FakeDispatchAuditRepository:
        def __init__(self, _: object) -> None:
            pass

        async def create(self, **_: object) -> SimpleNamespace:
            return SimpleNamespace()

    class FakeIdempotencyService:
        async def acquire(self, key: str, ttl_seconds: int = 3600) -> bool:
            return True

    class FakeSlackService:
        async def dispatch(self, title: str, body: str) -> dict[str, object]:
            return {"status": "sent", "title": title, "body": body}

    class FakeMondayService:
        async def create_item(self, title: str, body: str) -> dict[str, object]:
            return {"status": "sent", "title": title, "body": body}

    monkeypatch.setattr(approvals_router, "ApprovalsRepository", FakeApprovalsRepository)
    monkeypatch.setattr(approvals_router, "DispatchAuditRepository", FakeDispatchAuditRepository)
    monkeypatch.setattr(approvals_router, "IdempotencyService", FakeIdempotencyService)
    monkeypatch.setattr(approvals_router, "SlackDispatchService", FakeSlackService)
    monkeypatch.setattr(approvals_router, "MondayDispatchService", FakeMondayService)
    monkeypatch.setattr(approvals_router, "get_session_factory", lambda: _fake_session_factory)

    create_response = test_client.post(
        "/approvals",
        json={"draft_action": store.draft_action, "evidence": store.evidence},
    )
    approval_id = create_response.json()["approval_id"]
    assert create_response.json()["evidence"]["citations"][0]["source"] == "a.pdf"

    reject_response = test_client.post(
        f"/approvals/{approval_id}/reject",
        json={"reason": "not acceptable"},
    )
    assert reject_response.status_code == 200
    assert reject_response.json()["status"] == "REJECTED"
    assert reject_response.json()["evidence"]["citations"][0]["source"] == "a.pdf"

    blocked_response = test_client.post(
        f"/approvals/{approval_id}/dispatch",
        json={"idempotency_key": "req-3"},
    )
    assert blocked_response.status_code == 409


def test_get_approval_by_id_returns_row(test_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """GET /approvals/{id} exposes current status for Observability sync."""
    store = _ApprovalStore()

    class FakeApprovalsRepository:
        def __init__(self, _: object) -> None:
            pass

        async def create(
            self, draft_action_json: dict[str, object], evidence_json: dict[str, object]
        ) -> SimpleNamespace:
            store.draft_action = draft_action_json
            store.evidence = evidence_json
            store.status = "PENDING"
            return self._record()

        async def get_by_id(self, approval_id: UUID) -> SimpleNamespace | None:
            if approval_id != store.approval_id:
                return None
            return self._record()

        def _record(self) -> SimpleNamespace:
            return SimpleNamespace(
                id=store.approval_id,
                status=store.status,
                draft_action_json=store.draft_action,
                evidence_json=store.evidence,
                reason=store.reason,
                updated_at=datetime.now(tz=UTC),
            )

    monkeypatch.setattr(approvals_router, "ApprovalsRepository", FakeApprovalsRepository)
    monkeypatch.setattr(approvals_router, "get_session_factory", lambda: _fake_session_factory)

    create_response = test_client.post(
        "/approvals",
        json={"draft_action": store.draft_action, "evidence": store.evidence},
    )
    assert create_response.status_code == 201
    approval_id = create_response.json()["approval_id"]

    get_response = test_client.get(f"/approvals/{approval_id}")
    assert get_response.status_code == 200
    body = get_response.json()
    assert body["approval_id"] == approval_id
    assert body["status"] == "PENDING"
