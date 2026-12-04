"""Tests for list endpoints used by validation console."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

import app.api.routers.approvals as approvals_router
import app.api.routers.documents as documents_router


class _FakeSessionContext:
    def __init__(self) -> None:
        self.session = object()

    async def __aenter__(self) -> object:
        return self.session

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> bool:
        return False


def _fake_session_factory() -> _FakeSessionContext:
    return _FakeSessionContext()


def test_list_documents_endpoint(test_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeDocumentsRepository:
        def __init__(self, _: object) -> None:
            pass

        async def list_recent(self, limit: int = 100) -> list[SimpleNamespace]:
            _ = limit
            return [
                SimpleNamespace(
                    id=uuid4(),
                    filename="sample.txt",
                    status="indexed",
                    parser_used="txt",
                    metadata_json={"page_count": 1},
                    error_message=None,
                    updated_at=datetime.now(tz=UTC),
                )
            ]

    monkeypatch.setattr(documents_router, "DocumentsRepository", FakeDocumentsRepository)
    monkeypatch.setattr(documents_router, "get_session_factory", lambda: _fake_session_factory)

    response = test_client.get("/documents")
    assert response.status_code == 200
    assert response.json()[0]["filename"] == "sample.txt"


def test_list_approvals_endpoint(test_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeApprovalsRepository:
        def __init__(self, _: object) -> None:
            pass

        async def list_recent(self, status: str | None = None, limit: int = 100) -> list[SimpleNamespace]:
            _ = (status, limit)
            return [
                SimpleNamespace(
                    id=uuid4(),
                    status="PENDING",
                    draft_action_json={"target_system": "slack"},
                    evidence_json={"citations": []},
                    reason=None,
                    updated_at=datetime.now(tz=UTC),
                )
            ]

    monkeypatch.setattr(approvals_router, "ApprovalsRepository", FakeApprovalsRepository)
    monkeypatch.setattr(approvals_router, "get_session_factory", lambda: _fake_session_factory)

    response = test_client.get("/approvals?status=PENDING")
    assert response.status_code == 200
    assert response.json()[0]["status"] == "PENDING"
