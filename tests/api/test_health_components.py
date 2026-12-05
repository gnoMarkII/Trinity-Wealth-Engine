from fastapi.testclient import TestClient
import pytest

from api.auth import require_session
from api.main import app


@pytest.fixture
def authed_client():
    app.dependency_overrides[require_session] = lambda: {"user": "test_admin"}
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(require_session, None)


def test_health_endpoints_require_authentication():
    unauth_client = TestClient(app)
    assert unauth_client.get("/api/health/components").status_code == 401
    assert unauth_client.get("/api/health/harness-telemetry").status_code == 401


def test_health_components_endpoint(authed_client):
    response = authed_client.get("/api/health/components")
    assert response.status_code == 200
    data = response.json()
    assert "api" in data
    assert "database" in data
    assert "job_worker" in data
    assert "market_provider" in data
    assert "llm" in data
    assert data["api"] == "ok"


def test_harness_telemetry_endpoint(authed_client):
    response = authed_client.get("/api/health/harness-telemetry")
    assert response.status_code == 200
    data = response.json()
    assert "total_events" in data
    assert "resolved_rate" in data
    assert "issue_counts" in data
    assert "top_recurring_issues" in data
