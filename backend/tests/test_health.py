"""Health endpoint tests."""

from fastapi.testclient import TestClient

def test_health_endpoint_returns_ok(test_client: TestClient) -> None:
    """Health endpoint should report service status."""
    response = test_client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
