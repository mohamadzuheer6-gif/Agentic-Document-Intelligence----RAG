"""Document ingestion API tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

import app.api.routers.documents as documents_router
from app.ingestion.chunking.chunker import chunk_page_blocks
from app.ingestion.metadata.extractor import extract_metadata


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
class _StoredState:
    record_id: UUID = field(default_factory=uuid4)
    status: str = "queued"


def test_upload_document_queues_ingestion(
    test_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Upload endpoint returns accepted and queues ingestion."""
    state = _StoredState()

    class FakeDocumentsRepository:
        def __init__(self, _: object) -> None:
            pass

        async def create(
            self,
            filename: str,
            content_type: str,
            storage_path: Path,
            checksum: str,
        ) -> SimpleNamespace:
            assert filename == "sample.txt"
            assert content_type == "text/plain"
            assert storage_path.exists()
            assert len(checksum) == 64
            return SimpleNamespace(id=state.record_id, status=state.status)

    async def fake_job(_: UUID) -> None:
        return None

    monkeypatch.setattr(documents_router, "DocumentsRepository", FakeDocumentsRepository)
    monkeypatch.setattr(documents_router, "get_session_factory", lambda: _fake_session_factory)
    monkeypatch.setattr(documents_router, "run_ingestion_job", fake_job)
    monkeypatch.setattr(documents_router.get_settings(), "upload_dir", tmp_path)

    response = test_client.post(
        "/documents",
        files={"file": ("sample.txt", b"hello world", "text/plain")},
    )

    assert response.status_code == 202
    payload = response.json()
    assert payload["status"] == "queued"
    assert UUID(payload["document_id"]) == state.record_id


def test_document_status_endpoint_returns_record(
    test_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Status endpoint returns persisted document status."""
    record_id = uuid4()

    class FakeDocumentsRepository:
        def __init__(self, _: object) -> None:
            pass

        async def get_by_id(self, document_id: UUID) -> SimpleNamespace | None:
            if document_id != record_id:
                return None
            return SimpleNamespace(
                id=record_id,
                filename="sample.txt",
                status="indexed",
                parser_used="txt",
                metadata_json={"source_name": "sample.txt", "page_count": 1},
                error_message=None,
                updated_at=datetime.now(tz=UTC),
            )

    monkeypatch.setattr(documents_router, "DocumentsRepository", FakeDocumentsRepository)
    monkeypatch.setattr(documents_router, "get_session_factory", lambda: _fake_session_factory)

    response = test_client.get(f"/documents/{record_id}")

    assert response.status_code == 200
    assert response.json()["status"] == "indexed"


def test_chunker_and_metadata_preserve_evidence_fields() -> None:
    """Chunking + metadata includes citation-ready source/page/chunk fields."""
    blocks = [(1, "alpha beta gamma delta"), (2, "epsilon zeta")]
    metadata = extract_metadata(Path("report.pdf"), blocks)
    chunks = chunk_page_blocks(
        page_blocks=blocks,
        source_name="report.pdf",
        chunk_size=10,
        chunk_overlap=2,
    )

    assert metadata["source_name"] == "report.pdf"
    assert metadata["page_count"] == 2
    assert len(chunks) > 0
    assert chunks[0].metadata["source_name"] == "report.pdf"
    assert chunks[0].metadata["page_number"] == 1
    assert "chunk_index" in chunks[0].metadata
