"""Tests for the catalyst and variant perception APIs (Chapters 2, 5, 7)."""
from contextlib import closing
import pytest
from fastapi.testclient import TestClient

from api.auth import require_session
from api.db import get_connection, init_schema
from api.db.adapters import SqliteInstitutionalLedgerRepositoryAdapter
from api.dependencies import (
    get_catalyst_service,
    get_estimate_ledger_service,
)
from api.main import app
from application.equity.estimate_service import EstimateLedgerApplicationService
from application.thesis.catalyst_service import CatalystApplicationService


@pytest.fixture
def auth_client(tmp_path):
    db_path = str(tmp_path / "institutional.sqlite")
    with closing(get_connection(db_path)) as conn:
        init_schema(conn)
    repo = SqliteInstitutionalLedgerRepositoryAdapter(
        db_path=db_path,
        artifact_root=tmp_path / "source-artifacts",
    )
    catalyst_svc = CatalystApplicationService(ledger_repository=repo)
    from application.equity.estimate_service import synthetic_demo_ledger

    estimate_svc = EstimateLedgerApplicationService(initial_ledger=synthetic_demo_ledger(), ledger_repository=repo)

    app.dependency_overrides[require_session] = lambda: {"user": "test_pm", "role": "PORTFOLIO_MANAGER_HERMES"}
    app.dependency_overrides[get_catalyst_service] = lambda: catalyst_svc
    app.dependency_overrides[get_estimate_ledger_service] = lambda: estimate_svc
    client = TestClient(app)
    yield client
    app.dependency_overrides.clear()


def test_catalyst_exceptions_flow(auth_client):
    """Test Gem 1: GET catalyst exceptions and POST human PM review."""
    # 1. GET catalyst exceptions
    resp = auth_client.get("/api/thesis/catalyst-exceptions")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list)
    assert len(data) >= 2
    assert any(item["catalyst_id"] == "CAT-001" for item in data)

    # 2. Review exception
    target_ex = next(item for item in data if item["catalyst_id"] == "CAT-001")
    target_id = target_ex["exception_id"]
    rev_resp = auth_client.post(
        f"/api/thesis/catalyst-exceptions/{target_id}/review",
        json={"human_assessment": "Assessed non-material 1-day earnings shift"},
    )
    assert rev_resp.status_code == 200
    rev_data = rev_resp.json()
    assert rev_data["status"] == "ACKNOWLEDGED"
    assert "Assessed non-material" in rev_data["human_assessment"]


def test_variant_perception(auth_client):
    """Test Gem 2: GET variant perception 3-way surprise."""
    # 1. GET variant perception
    resp = auth_client.get("/api/equity/GOOGL/variant-perception?period=2026Q2&metric_name=revenue&reported=88268.00")
    assert resp.status_code == 200
    data = resp.json()
    assert data["ticker"] == "GOOGL"
    assert data["street_surprise"] == "1868.00"
    assert data["variant_spread"] == "1100.00"
    assert data["variant_realization"] == "768.00"
    assert data["alpha_verdict"] == "ALPHA_CONFIRMED"

    # 2. Missing reported -> 422
    resp_missing = auth_client.get("/api/equity/GOOGL/variant-perception?period=2026Q2&metric_name=revenue")
    assert resp_missing.status_code == 422

    # 3. Invalid/NaN/Infinity reported -> 422
    resp_nan = auth_client.get("/api/equity/GOOGL/variant-perception?period=2026Q2&metric_name=revenue&reported=NaN")
    assert resp_nan.status_code == 422
    resp_bad = auth_client.get("/api/equity/GOOGL/variant-perception?period=2026Q2&metric_name=revenue&reported=not_a_number")
    assert resp_bad.status_code == 422

    # 4. Unknown ticker/period -> 404
    resp_404 = auth_client.get("/api/equity/UNKNOWN_TICKER/variant-perception?period=2026Q2&metric_name=revenue&reported=100.00")
    assert resp_404.status_code == 404
