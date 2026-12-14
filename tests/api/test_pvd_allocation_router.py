"""API router tests for PVD Allocation Advisor endpoints."""
from unittest.mock import MagicMock

from schemas.pvd_allocation_schemas import (
    PvdBulkParseResponseDTO,
    PvdDataReadinessDTO,
    PvdExposureSnapshotDTO,
    PvdFundSearchItemDTO,
    PvdPlanConfigDTO,
    PvdRecommendationResponseDTO,
    PvdSelectableFundDTO,
)


def _sample_exposure():
    return PvdExposureSnapshotDTO(
        scope="total_wealth",
        total_evaluated_nav_thb=1000000.0,
        pvd_volatility_pct=12.5,
        hhi=0.35,
        effective_funds_count=2.86,
        equity_pct=75.0,
        fixed_income_pct=15.0,
        gold_pct=10.0,
    )


def _sample_rec_response(mode="quant"):
    return PvdRecommendationResponseDTO(
        portfolio_id="port_pvd",
        mode=mode,
        evaluated_at="2026-12-06T10:00:00Z",
        state_hash="abc123",
        is_valid=True,
        blocking_errors=[],
        warnings=[],
        data_readiness=PvdDataReadinessDTO(has_macro_strategy=True),
        available_external_portfolios=[],
        active_share_pct=12.0,
        switch_recommended=True,
        switch_reason="Active Share 12%",
        recommendations=[],
        existing_weights_pct={"PVD_SINSA_GLOB": 70.0, "PVD_SINSA_FI": 30.0},
        monthly_dca_weights_pct={"PVD_SINSA_GLOB": 70.0, "PVD_SINSA_FI": 30.0},
        before_exposure=_sample_exposure(),
        after_exposure=_sample_exposure(),
    )


def test_pvd_allocation_router_endpoints(authed_client):
    from api.dependencies import get_pvd_allocation_service
    from api.main import app

    mock_svc = MagicMock()
    mock_svc.search_funds.return_value = [
        PvdFundSearchItemDTO(
            symbol="SCBS&P500",
            name="SCB S&P 500",
            fund_id="F1",
            inferred_asset_class="EQUITY_US",
            inferred_region="USA",
            inferred_fx_hedged="unknown",
        )
    ]
    mock_svc.get_menu.return_value = PvdPlanConfigDTO(plan_name="My PVD")
    mock_svc.save_menu.return_value = PvdPlanConfigDTO(
        plan_name="My PVD",
        funds=[PvdSelectableFundDTO(fund_code="PVD_SP500", display_name="S&P 500", selection_mode="exclude")],
    )
    mock_svc.seed_menu.return_value = PvdPlanConfigDTO(plan_name="BBLAM SINSA PVD")
    mock_svc.bulk_parse_funds.return_value = PvdBulkParseResponseDTO(
        parsed_funds=[PvdSelectableFundDTO(fund_code="PVD_SP500", display_name="S&P 500")]
    )
    mock_svc.recommend_quant.return_value = _sample_rec_response("quant")
    mock_svc.recommend_ai_assisted.return_value = _sample_rec_response("ai_assisted")

    app.dependency_overrides[get_pvd_allocation_service] = lambda: mock_svc
    try:
        r_search = authed_client.get("/api/portfolio/pvd/funds/search?q=SP500&limit=5")
        assert r_search.status_code == 200
        assert r_search.json()[0]["symbol"] == "SCBS&P500"

        r_get = authed_client.get("/api/portfolio/port_pvd/pvd/menu")
        assert r_get.status_code == 200
        assert r_get.json()["plan_name"] == "My PVD"

        r_put = authed_client.put(
            "/api/portfolio/port_pvd/pvd/menu",
            json={
                "plan_name": "My PVD",
                "funds": [{"fund_code": "PVD_SP500", "display_name": "S&P 500", "selection_mode": "exclude"}],
            },
        )
        assert r_put.status_code == 200
        assert r_put.json()["funds"][0]["selection_mode"] == "exclude"

        r_seed = authed_client.post("/api/portfolio/port_pvd/pvd/menu/seed", json={"preset": "both"})
        assert r_seed.status_code == 200

        r_bulk = authed_client.post("/api/portfolio/port_pvd/pvd/menu/bulk-parse", json={"raw_text": "PVD_SP500 | S&P 500"})
        assert r_bulk.status_code == 200
        assert len(r_bulk.json()["parsed_funds"]) == 1

        r_rec = authed_client.post("/api/portfolio/port_pvd/pvd/recommend", json={"scope": "total_wealth"})
        assert r_rec.status_code == 200
        assert r_rec.json()["mode"] == "quant"

        r_ai = authed_client.post("/api/portfolio/port_pvd/pvd/recommend/ai-assisted", json={})
        assert r_ai.status_code == 200
        assert r_ai.json()["mode"] == "ai_assisted"
    finally:
        app.dependency_overrides.pop(get_pvd_allocation_service, None)


def test_pvd_notebooklm_router_endpoints(tmp_path, authed_client):
    from api.dependencies import get_pvd_notebooklm_export_service
    from api.main import app
    from application.portfolio.pvd_notebooklm_export_ports import PvdCorpusSnapshot
    from application.portfolio.pvd_notebooklm_export_service import PvdNotebookLMExportService
    from tools.portfolio.adapters.pvd_notebooklm_adapter import (
        JsonPvdExportRepositoryAdapter,
        PvdExportBundleBuilder,
    )

    export_root = tmp_path / "router_pvd_exports"
    reader = MagicMock()
    reader.capture_snapshot.return_value = PvdCorpusSnapshot(
        portfolio_id="port_b9daad",
        plan_name="BBLAM SINSA",
        snapshot_at="2026-12-13T11:45:00Z",
        active_quant={"state_hash": "abc", "after_exposure": {}, "before_exposure": {}, "recommendations": []},
        metadata={"counts": {"has_ai_overlay": True, "total_funds": 1}, "warnings": []},
    )
    builder = PvdExportBundleBuilder(export_root=export_root)
    repo = JsonPvdExportRepositoryAdapter(export_root=export_root)
    dispatcher = MagicMock()
    dispatcher.dispatch.return_value = "job_api_1"
    svc = PvdNotebookLMExportService(
        corpus_reader=reader,
        bundle_builder=builder,
        repo=repo,
        dispatcher=dispatcher,
    )

    app.dependency_overrides[get_pvd_notebooklm_export_service] = lambda: svc
    try:
        r_none = authed_client.get("/api/portfolio/port_b9daad/pvd/notebooklm/exports/latest")
        assert r_none.status_code == 200
        assert r_none.json() is None

        r_post = authed_client.post("/api/portfolio/port_b9daad/pvd/notebooklm/exports", json={"mode": "all_retained"})
        assert r_post.status_code == 202
        export_id = r_post.json()["export_id"]
        assert r_post.json()["job_id"] == "job_api_1"

        r_get = authed_client.get(f"/api/portfolio/pvd/notebooklm/exports/{export_id}")
        assert r_get.status_code == 200
        assert len(r_get.json()["source_results"]) == 5
        assert r_get.json()["coverage"]["has_ai_overlay"] is True

        r_latest = authed_client.get("/api/portfolio/port_b9daad/pvd/notebooklm/exports/latest")
        assert r_latest.status_code == 200
        assert r_latest.json()["export_id"] == export_id

        assert authed_client.get("/api/portfolio/pvd/notebooklm/exports/missing_id").status_code == 404

        repo.update_state(export_id, state="failed", stage="error")
        r_retry = authed_client.post(f"/api/portfolio/pvd/notebooklm/exports/{export_id}/retry")
        assert r_retry.status_code == 202
        assert r_retry.json()["state"] == "queued"
    finally:
        app.dependency_overrides.pop(get_pvd_notebooklm_export_service, None)
