"""API route tests for Keyless Thailand Hard Data Sync & Official Release Updater."""
from pathlib import Path
from fastapi.testclient import TestClient

from api.auth import require_session
from api.main import app
from api.dependencies import get_thai_hard_data_service
from application.macro.thai_hard_data_service import ThaiHardDataApplicationService
from tools.macro.adapters.thai_hard_data_adapter import ThaiHardDataStoreAdapter


def _build_isolated_service(tmp_path: Path) -> ThaiHardDataApplicationService:
    store_path = tmp_path / "official_hard_data.json"
    return ThaiHardDataApplicationService(store=ThaiHardDataStoreAdapter(store_path=store_path))


def test_thai_hard_data_requires_authentication():
    client = TestClient(app)
    assert client.get("/api/macro/thailand/hard-data").status_code == 401


def test_get_and_record_thai_hard_data_release(tmp_path: Path):
    svc = _build_isolated_service(tmp_path)
    app.dependency_overrides[require_session] = lambda: {"user": "test_pm"}
    app.dependency_overrides[get_thai_hard_data_service] = lambda: svc
    client = TestClient(app)

    try:
        # 1. Initial empty store reports data gaps cleanly
        r0 = client.get("/api/macro/thailand/hard-data")
        assert r0.status_code == 200
        d0 = r0.json()
        assert d0["is_hard_data_complete"] is False
        assert len(d0["data_gaps"]) == 2

        # 2. Record official NESDC quarterly Real GDP YoY
        r1 = client.post(
            "/api/macro/thailand/hard-data/record",
            json={
                "series_id": "TH_REAL_GDP",
                "value": 2.4,
                "prev": 2.3,
                "period": "2026-Q3",
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        gdp_rec = next(r for r in d1["records"] if r["series_id"] == "TH_REAL_GDP")
        assert gdp_rec["value"] == 2.4
        assert gdp_rec["observed_at"] == "2026-09-30"
        assert gdp_rec["is_verified"] is True
        assert gdp_rec["status"] == "verified"

        # 3. Record official CPI via CSV import (including Buddhist Era year)
        r2 = client.post(
            "/api/macro/thailand/hard-data/record",
            json={
                "series_id": "TH_CPI_YOY",
                "csv_text": "period,value,prev\n2569-10,1.25,0.95\n",
            },
        )
        assert r2.status_code == 200
        d2 = r2.json()
        cpi_rec = next(r for r in d2["records"] if r["series_id"] == "TH_CPI_YOY")
        assert cpi_rec["value"] == 1.25
        assert cpi_rec["observed_at"] == "2026-10-31"
        assert cpi_rec["is_verified"] is True
        assert d2["is_hard_data_complete"] is True
        assert d2["data_gaps"] == []
    finally:
        app.dependency_overrides.pop(require_session, None)
        app.dependency_overrides.pop(get_thai_hard_data_service, None)


def test_record_thai_hard_data_validation_returns_422(tmp_path: Path):
    svc = _build_isolated_service(tmp_path)
    app.dependency_overrides[require_session] = lambda: {"user": "test_pm"}
    app.dependency_overrides[get_thai_hard_data_service] = lambda: svc
    client = TestClient(app)

    try:
        # Invalid series_id
        r_bad_id = client.post(
            "/api/macro/thailand/hard-data/record",
            json={"series_id": "UNKNOWN_SERIES", "value": 1.0, "period": "2026-10"},
        )
        assert r_bad_id.status_code == 422

        # Future observation date rejected
        r_future = client.post(
            "/api/macro/thailand/hard-data/record",
            json={"series_id": "TH_REAL_GDP", "value": 2.0, "observed_at": "2099-12-31"},
        )
        assert r_future.status_code == 422

        # Out-of-bounds value rejected
        r_bounds = client.post(
            "/api/macro/thailand/hard-data/record",
            json={"series_id": "TH_REAL_GDP", "value": 999.0, "period": "2026-Q3"},
        )
        assert r_bounds.status_code == 422
    finally:
        app.dependency_overrides.pop(require_session, None)
        app.dependency_overrides.pop(get_thai_hard_data_service, None)


def test_sync_keyless_endpoint_delegates_to_service(tmp_path: Path, monkeypatch):
    svc = _build_isolated_service(tmp_path)
    called = {"count": 0}

    def fake_sync(store_path=None):
        called["count"] += 1
        return {}

    monkeypatch.setattr(
        "tools.macro.adapters.thai_hard_data_adapter.sync_thai_macro_data",
        fake_sync,
    )
    app.dependency_overrides[require_session] = lambda: {"user": "test_pm"}
    app.dependency_overrides[get_thai_hard_data_service] = lambda: svc
    client = TestClient(app)

    try:
        resp = client.post("/api/macro/thailand/hard-data/sync")
        assert resp.status_code == 200
        assert called["count"] == 1
    finally:
        app.dependency_overrides.pop(require_session, None)
        app.dependency_overrides.pop(get_thai_hard_data_service, None)


def test_figure_dated_today_is_accepted_early_in_the_morning(tmp_path: Path, monkeypatch):
    """At 06:30 in Bangkok the UTC day is still yesterday; today's figure is not in the future."""
    from datetime import datetime, timezone

    from application.macro import thai_hard_data_service as module

    class EarlyMorning(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 24, 23, 30, tzinfo=timezone.utc).astimezone(tz)

    monkeypatch.setattr(module, "datetime", EarlyMorning)
    service = _build_isolated_service(tmp_path)
    snapshot = service.record_official_release(
        series_id="TH_CPI_YOY", value=1.2, period="2026-12", observed_at="2026-12-25"
    )
    record = next(r for r in snapshot["records"] if r["series_id"] == "TH_CPI_YOY")
    assert (record["observed_at"], record["published_at"]) == ("2026-12-25", "2026-12-25")
