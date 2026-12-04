"""Test configuration and fixtures."""

from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

import app.main as app_main


@pytest.fixture()
def test_client(monkeypatch: pytest.MonkeyPatch) -> Generator[TestClient, None, None]:
    """Build a sync TestClient for API tests without DB startup side effects."""

    async def _noop_init_database() -> None:
        return None

    monkeypatch.setattr(app_main, "init_database", _noop_init_database)
    with TestClient(app_main.app) as client:
        yield client
