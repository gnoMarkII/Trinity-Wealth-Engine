"""Unit tests for PvdPlanConfig persistence, Finnomena search/NAV series, and PvdAllocationService."""
import json
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest

from application.portfolio.pvd_allocation_service import PvdAllocationService
from core.portfolio.fund_performance_models import FundFacts, FundNavHistory
from core.portfolio_advisory.pvd_allocator import compute_nav_risk_metrics
from core.portfolio_advisory.pvd_models import AiFundSignal
from schemas.pvd_allocation_schemas import PvdPlanConfigDTO, PvdRecommendRequestDTO, PvdSelectableFundDTO
from tests.analyses import views
from tools.portfolio.adapters.markdown.repository_adapter import MarkdownVaultRepositoryAdapter
from tools.portfolio.adapters.pvd_sidecar_cache_adapter import PvdSidecarRuntimeCacheAdapter
from tools.portfolio.adapters.thai_fund.finnomena_adapter import FinnomenaFundAdapter
from tools.portfolio.domain.models import Holding, PortfolioMeta, PortfolioState, Summary, _now_iso
from tools.portfolio.domain.pvd_plan_models import PvdPlanConfig, PvdSelectableFundConfig
from tools.portfolio.ports.thai_fund_port import FundConstituentsData, FundHoldingItem, FundSectorItem
from tools.portfolio.services.pvd_plan_service import PvdPlanService


def test_pvd_plan_config_roundtrip_in_portfolio_state_yaml(tmp_path, monkeypatch):
    vault_dir = tmp_path / "vault"
    monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(vault_dir))
    monkeypatch.setattr("tools.portfolio.adapters.markdown.paths.VAULT_PATH", vault_dir)
    monkeypatch.setattr("tools.portfolio.adapters.markdown.paths.PORTFOLIOS_DIR", vault_dir / "portfolios")

    repo = MarkdownVaultRepositoryAdapter()
    repo.create_portfolio("My PVD", portfolio_id="port_pvd_test")

    svc = PvdPlanService(repo=repo)
    seeded = svc.seed_plan_config(portfolio_id="port_pvd_test", preset="bblam_sinsa")
    assert len(seeded.funds) == 8

    # Toggle one fund to exclude and one to lock
    updated_funds = []
    for f in seeded.funds:
        if f.fund_code == "PVD_SINSA_BTP":
            updated_funds.append(f.model_copy(update={"selection_mode": "exclude", "exclude_reason": "ไม่ถือหุ้นไทย"}))
        elif f.fund_code == "PVD_SINSA_GOLD":
            updated_funds.append(f.model_copy(update={"selection_mode": "lock", "locked_weight_pct": Decimal("10")}))
        else:
            updated_funds.append(f)

    saved = svc.save_plan_config(
        seeded.model_copy(update={"funds": updated_funds}),
        portfolio_id="port_pvd_test",
    )
    reloaded = svc.get_plan_config(portfolio_id="port_pvd_test")
    by_code = {f.fund_code: f for f in reloaded.funds}
    assert by_code["PVD_SINSA_BTP"].selection_mode == "exclude"
    assert by_code["PVD_SINSA_BTP"].exclude_reason == "ไม่ถือหุ้นไทย"
    assert by_code["PVD_SINSA_GOLD"].selection_mode == "lock"
    assert by_code["PVD_SINSA_GOLD"].locked_weight_pct == Decimal("10")
    assert saved.constraints.step_size_pct == Decimal("1")


def test_finnomena_search_funds_and_fetch_nav_series(tmp_path):
    adapter = FinnomenaFundAdapter(cache_dir=str(tmp_path))
    catalog_payload = [
        {"id": "F001", "short_code": "SCBS&P500", "name_th": "ไทยพาณิชย์ หุ้นยูเอส เอสแอนด์พี500"},
        {"id": "F002", "short_code": "SCBGVALUE", "name_th": "ไทยพาณิชย์ หุ้นโลก แวลู"},
        {"id": "F003", "short_code": "B-GLOBAL", "name_th": "บัวหลวง โกลบอล อิควิตี้"},
    ]
    nav_payload = {
        "status": True,
        "data": {
            "navs": [
                {"date": "2026-01-02T00:00:00Z", "value": 10.0},
                {"date": "2026-01-03T00:00:00Z", "value": 10.5},
                {"date": "2026-01-04T00:00:00Z", "value": 10.25},
            ]
        },
    }

    def fake_get(url, *args, **kwargs):
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = catalog_payload if "public/list" in url else nav_payload
        return resp

    with patch.object(adapter._session, "get", side_effect=fake_get):
        hits = adapter.search_funds("SCB", limit=10)
        assert [h["symbol"] for h in hits] == ["SCBGVALUE", "SCBS&P500"] or len(hits) == 2

        series = adapter.fetch_nav_series("PVD_SINSA_GLOB", lookback_days=30)
        assert len(series) == 3
        assert series[0] == ("2026-01-02", Decimal("10.0"))
        assert series[-1] == ("2026-01-04", Decimal("10.25"))

    # Second call should load cleanly from disk cache without hitting network
    adapter2 = FinnomenaFundAdapter(cache_dir=str(tmp_path))
    with patch.object(adapter2._session, "get", side_effect=AssertionError("Should not hit network")):
        series_cached = adapter2.fetch_nav_series("PVD_SINSA_GLOB", lookback_days=30)
        assert len(series_cached) == 3


def test_pvd_allocation_service_quant_ai_cache_and_fallback(tmp_path):
    pvd_state = PortfolioState(
        last_updated=_now_iso(),
        summary=Summary(total_value_thb=1000000.0),
        holdings=[
            Holding(symbol="PVD_SINSA_GLOB", asset_type="PVD", units=10000, market_value_thb=600000.0),
            Holding(symbol="PVD_SINSA_GTO", asset_type="PVD", units=5000, market_value_thb=400000.0),
        ],
    )
    ext_state = PortfolioState(
        last_updated=_now_iso(),
        summary=Summary(total_value_thb=2000000.0),
        holdings=[
            Holding(symbol="NVDA", asset_type="Stock", units=100, market_value_thb=1200000.0),
            Holding(symbol="CASH_THB", asset_type="Cash", units=800000, market_value_thb=800000.0),
        ],
    )

    stored_cfg = PvdPlanConfig(
        plan_name="Test PVD",
        funds=[
            PvdSelectableFundConfig(
                fund_code="PVD_SINSA_GLOB",
                display_name="Global",
                proxy_symbol="B-GLOBAL",
                asset_class="EQUITY_GLOBAL",
                region="Global",
                fx_hedged="hedged",
            ),
            PvdSelectableFundConfig(
                fund_code="PVD_SINSA_GTO",
                display_name="Innovation",
                proxy_symbol="B-GTO",
                asset_class="EQUITY_THEMATIC",
                region="USA",
                fx_hedged="hedged",
            ),
            PvdSelectableFundConfig(
                fund_code="PVD_SINSA_FI",
                display_name="Fixed Income",
                proxy_symbol="B-FIXED",
                asset_class="FIXED_INCOME",
                region="Thailand",
                fx_hedged="thb",
            ),
        ],
    )

    plan_port = MagicMock()
    plan_port.get_plan_config.return_value = stored_cfg

    portfolio_reader = MagicMock()
    portfolio_reader.list_portfolios.return_value = [
        PortfolioMeta(id="default", name="Main Stocks", is_default=True),
        PortfolioMeta(id="port_pvd", name="My PVD"),
    ]
    portfolio_reader.get_portfolio_state.side_effect = (
        lambda portfolio_id="default": pvd_state if portfolio_id == "port_pvd" else ext_state
    )

    fund_data_port = MagicMock()
    fund_data_port.fetch_constituents.side_effect = lambda sym: FundConstituentsData(
        fund_id="F1",
        symbol=sym,
        as_of_date="2026-10-01",
        top_holdings=[FundHoldingItem(name="NVIDIA", percent=Decimal("8.0"), ticker="NVDA")] if "GTO" in sym else [],
        sector_breakdown=[
            FundSectorItem(sector_name_th="เทคโนโลยี", sector_name_en="Information Technology", percent=Decimal("50"))
            if "GTO" in sym
            else FundSectorItem(sector_name_th="การเงิน", sector_name_en="Financials", percent=Decimal("40"))
        ],
    )
    fund_data_port.fetch_nav_series.return_value = []

    macro_reader = MagicMock()
    macro_reader.get_latest_macro_strategy.return_value = {"overall_regime": "Goldilocks", "fx_stance": "THB strengthening"}
    macro_reader.get_latest_sector_rotation.return_value = None

    intel_reader = MagicMock()
    intel_reader.get_equity_sidecars.return_value = views({"NVDA": {"quant_signals": {
        "deterministic_scorecard": {"core_conviction_score": 8.5, "action_stance": "HOLD_WAIT"},
        "tactical_setup": {"price_stage": "STAGE_2_MARKUP"},
        "reverse_dcf_result": {"upside_12m_pct": 12.5, "target_price_12m": 112.5},
    }}})
    intel_reader.get_theses_for_tickers.return_value = {"NVDA": ["AI capex strong"]}
    intel_reader.get_recent_news_digest.return_value = [{"title": "Fed holds steady"}]

    ai_analyst = MagicMock()
    ai_analyst.analyze_fund_signals.return_value = (
        {
            "PVD_SINSA_GLOB": AiFundSignal(
                fund_code="PVD_SINSA_GLOB",
                conviction_tilt_pct=Decimal("4.0"),
                fx_alignment="favorable",
                rationale="Broad global quality exposure",
                evidence_refs=["Macro_Strategy_Latest"],
            )
        },
        "สรุป: เพิ่มน้ำหนัก PVD_SINSA_GLOB",
    )

    sidecar_port = PvdSidecarRuntimeCacheAdapter(cache_dir=tmp_path / "runtime" / "advisory_cache" / "pvd")

    svc = PvdAllocationService(
        plan_config_port=plan_port,
        portfolio_reader=portfolio_reader,
        fund_data_port=fund_data_port,
        macro_reader=macro_reader,
        intel_reader=intel_reader,
        ai_analyst=ai_analyst,
        sidecar_port=sidecar_port,
    )

    # 1. Quant Baseline
    q_res = svc.recommend_quant("port_pvd")
    assert q_res.is_valid is True
    assert q_res.mode == "quant"
    assert round(sum(q_res.existing_weights_pct.values()), 2) == 100.0
    assert q_res.data_readiness.has_macro_strategy is True

    # 2. AI-Assisted (first call hits analyst & writes sidecar)
    ai_res1 = svc.recommend_ai_assisted("port_pvd")
    assert ai_res1.mode == "ai_assisted"
    assert ai_res1.ai_summary == "สรุป: เพิ่มน้ำหนัก PVD_SINSA_GLOB"
    assert ai_res1.quant_baseline_weights_pct is not None
    assert ai_analyst.analyze_fund_signals.call_count == 1
    sent = json.dumps(ai_analyst.analyze_fund_signals.call_args[0][0])
    assert '"conviction_score": 8.5, "price_stage": "STAGE_2_MARKUP", "upside_12m_pct": 12.5' in sent

    # 3. Second AI-Assisted call hits sidecar cache without calling LLM again
    ai_res2 = svc.recommend_ai_assisted("port_pvd")
    assert ai_res2.mode == "ai_assisted"
    assert ai_analyst.analyze_fund_signals.call_count == 1

    # 3b. Quant response stays pure Quant weights while exposing saved Vault AI summary
    q_after = svc.recommend_quant("port_pvd")
    assert q_after.mode == "quant"
    assert q_after.existing_weights_pct == q_res.existing_weights_pct
    assert q_after.ai_summary == "สรุป: เพิ่มน้ำหนัก PVD_SINSA_GLOB"

    # 4. Graceful degradation when force_refresh_ai=True and LLM fails
    ai_analyst.analyze_fund_signals.side_effect = RuntimeError("LLM timeout")
    fallback_res = svc.recommend_ai_assisted("port_pvd", PvdRecommendRequestDTO(force_refresh_ai=True))
    assert fallback_res.is_valid is True
    assert fallback_res.mode == "quant"
    assert any("Quant Baseline" in w for w in fallback_res.warnings)


def test_pvd_service_search_and_bulk_parse_resolve_internal_bank_codes(tmp_path):
    plan_port = MagicMock()
    portfolio_reader = MagicMock()
    fund_data_port = MagicMock()
    fund_data_port.search_funds.side_effect = lambda query="", limit=20: (
        [{"symbol": "B-ASEAN", "name": "กองทุนเปิดบัวหลวงหุ้นอาเซียน", "fund_id": "F_BASEAN"}]
        if "ASEAN" in query.upper()
        else []
    )
    macro_reader = MagicMock()

    svc = PvdAllocationService(
        plan_config_port=plan_port,
        portfolio_reader=portfolio_reader,
        fund_data_port=fund_data_port,
        macro_reader=macro_reader,
    )

    hits = svc.search_funds("SINSA_ASEN", limit=10)
    assert len(hits) >= 1
    assert hits[0].symbol == "B-ASEAN"
    assert hits[0].inferred_asset_class == "EQUITY_ASIA_EM"
    assert hits[0].inferred_region == "Asia"
    assert hits[0].inferred_fx_hedged == "hedged"

    bulk = svc.bulk_parse_funds("SINSA_ASEN\nPVD_SINSA_CHIN | หุ้นจีน")
    assert len(bulk.parsed_funds) == 2
    assert bulk.unmatched_lines == []
    assert bulk.parsed_funds[0].fund_code == "PVD_SINSA_ASEN"
    assert bulk.parsed_funds[0].proxy_symbol == "B-ASEAN"
    assert bulk.parsed_funds[1].fund_code == "PVD_SINSA_CHIN"
    assert bulk.parsed_funds[1].proxy_symbol == "B-CHINE-EQ"


def test_bblam_sinsa_full_20_and_official_pdf_inference():
    from core.portfolio_advisory.pvd_presets import BBLAM_SINSA_FULL_20, infer_asset_class_and_region
    from tools.portfolio.adapters.thai_fund.pvd_symbol_mapper import resolve_pvd_symbol

    assert len(BBLAM_SINSA_FULL_20) == 20
    by_code = {item.fund_code: item for item in BBLAM_SINSA_FULL_20}
    assert len(by_code) == 20

    assert by_code["PVD_SINSA_FI"].proxy_symbol == "BFPVD"
    assert by_code["PVD_SINSA_GOLD"].proxy_symbol == "BGOLD"
    assert by_code["PVD_SINSA_EQ"].proxy_symbol == "BEPVD"
    assert by_code["PVD_SINSA_USA"].proxy_symbol == "B-USALPHA"
    assert by_code["PVD_SINSA_TNTV"].asset_class == "FIXED_INCOME"

    assert resolve_pvd_symbol("PVD_SINSA_FI") == ("BFPVD", True)
    assert resolve_pvd_symbol("PVD_SINSA_GOLD") == ("BGOLD", True)
    assert resolve_pvd_symbol("PVD_SINSA_USA") == ("B-USALPHA", True)

    ac_tntv, reg_tntv, _ = infer_asset_class_and_region("B-TNTV กองทุนเปิดบัวหลวงธนทวี")
    assert ac_tntv == "FIXED_INCOME"
    assert reg_tntv == "Thailand"

    ac_asean, reg_asean, _ = infer_asset_class_and_region("B-ASEAN กองทุนเปิดบัวหลวงหุ้นอาเซียน")
    assert ac_asean == "EQUITY_ASIA_EM"
    assert reg_asean == "Asia"


def test_total_wealth_excludes_emergency_fund_by_default_and_allows_explicit_opt_in():
    pvd_state = PortfolioState(
        last_updated=_now_iso(),
        summary=Summary(total_value_thb=400000.0),
        holdings=[Holding(symbol="PVD_SINSA_GLOB", asset_type="PVD", units=40000, market_value_thb=400000.0)],
    )
    main_state = PortfolioState(
        last_updated=_now_iso(),
        summary=Summary(total_value_thb=600000.0),
        holdings=[Holding(symbol="AAPL", asset_type="Stock", units=100, market_value_thb=600000.0)],
    )
    emergency_state = PortfolioState(
        last_updated=_now_iso(),
        summary=Summary(total_value_thb=100000.0),
        holdings=[Holding(symbol="CASH_THB", asset_type="Cash", units=100000, market_value_thb=100000.0)],
    )

    stored_cfg = PvdPlanConfig(
        plan_name="Test PVD",
        funds=[
            PvdSelectableFundConfig(
                fund_code="PVD_SINSA_GLOB",
                display_name="Global",
                asset_class="EQUITY_GLOBAL",
                region="Global",
            ),
            PvdSelectableFundConfig(
                fund_code="PVD_SINSA_FI",
                display_name="Fixed Income",
                asset_class="FIXED_INCOME",
                region="Thailand",
            ),
        ],
    )
    plan_port = MagicMock()
    plan_port.get_plan_config.return_value = stored_cfg

    portfolio_reader = MagicMock()
    portfolio_reader.list_portfolios.return_value = [
        PortfolioMeta(id="default", name="พอร์ตลงทุนหลัก", is_default=True),
        PortfolioMeta(id="port_emg", name="เงินสํารองฉุกเฉิน"),
        PortfolioMeta(id="port_pvd", name="กองทุนสำรองเลี้ยงชีพ"),
    ]
    portfolio_reader.get_portfolio_state.side_effect = lambda portfolio_id="default": (
        pvd_state
        if portfolio_id == "port_pvd"
        else (emergency_state if portfolio_id == "port_emg" else main_state)
    )

    fund_data_port = MagicMock()
    fund_data_port.fetch_constituents.return_value = None
    fund_data_port.fetch_nav_series.return_value = []
    macro_reader = MagicMock()
    macro_reader.get_latest_macro_strategy.return_value = {
        "overall_regime": "Reflation",
        "regional_evaluations": {"US": {"growth_score": 0.45}},
    }
    macro_reader.get_latest_sector_rotation.return_value = None

    svc = PvdAllocationService(
        plan_config_port=plan_port,
        portfolio_reader=portfolio_reader,
        fund_data_port=fund_data_port,
        macro_reader=macro_reader,
    )

    res_default = svc.recommend_quant("port_pvd", PvdRecommendRequestDTO(scope="total_wealth"))
    ext_by_id = {p.portfolio_id: p for p in res_default.available_external_portfolios}
    assert ext_by_id["default"].included is True
    assert ext_by_id["port_emg"].included is False
    # 400k PVD + 600k main = 1,000,000 (emergency 100k is ring-fenced out)
    assert res_default.after_exposure.total_evaluated_nav_thb == 1000000.0
    assert res_default.data_readiness.external_portfolios_count == 1

    # Explicit opt-in includes emergency fund if requested
    res_opt_in = svc.recommend_quant(
        "port_pvd",
        PvdRecommendRequestDTO(scope="total_wealth", included_portfolio_ids=["default", "port_emg"]),
    )
    ext_opt_by_id = {p.portfolio_id: p for p in res_opt_in.available_external_portfolios}
    assert ext_opt_by_id["port_emg"].included is True
    assert res_opt_in.after_exposure.total_evaluated_nav_thb == 1100000.0


def test_extract_axis_asset_targets_prioritizes_category_over_description():
    from application.portfolio.pvd_allocation_service import _extract_axis_asset_targets

    axis_snap = {
        "allocation_rows": [
            {
                "category_name": "กองทุนรวมอสังหาริมทรัพย์ / REIT",
                "target_percent": "20",
                "role_description": "Alternative income asset for defensive cash flow",
            },
            {
                "category_name": "หุ้นปันผลไทย",
                "target_percent": "50",
                "role_description": "สร้างกระแสเงินสด (Income) และป้องกันความเสี่ยงเชิงรับ (Defensive)",
            },
            {
                "category_name": "ตราสารหนี้ระยะกลาง-ยาว",
                "target_percent": "20",
                "role_description": "ลดความผันผวนรวมของพอร์ต",
            },
            {
                "category_name": "ทองคำ",
                "target_percent": "10",
                "role_description": "ป้องกันเงินเฟ้อ",
            },
        ]
    }
    targets = _extract_axis_asset_targets(axis_snap)
    assert targets == {"equity": Decimal("70"), "fixed": Decimal("20"), "gold": Decimal("10")}


def test_ai_assisted_preserves_external_asset_class_weights_and_enriches_fund_metrics(tmp_path):
    from datetime import date, timedelta

    pvd_state = PortfolioState(
        last_updated=_now_iso(),
        summary=Summary(total_value_thb=400000.0),
        holdings=[Holding(symbol="PVD_SINSA_GLOB", asset_type="PVD", units=40000, market_value_thb=400000.0)],
    )
    ext_state = PortfolioState(
        last_updated=_now_iso(),
        summary=Summary(total_value_thb=600000.0),
        holdings=[Holding(symbol="AAPL", asset_type="Stock", units=100, market_value_thb=600000.0)],
    )
    stored_cfg = PvdPlanConfig(
        plan_name="Test PVD",
        funds=[
            PvdSelectableFundConfig(
                fund_code="PVD_SINSA_GLOB",
                display_name="Global",
                asset_class="EQUITY_GLOBAL",
                region="Global",
            ),
            PvdSelectableFundConfig(
                fund_code="PVD_SINSA_FI",
                display_name="Fixed",
                asset_class="FIXED_INCOME",
                region="Thailand",
            ),
        ],
    )
    plan_port = MagicMock()
    plan_port.get_plan_config.return_value = stored_cfg

    portfolio_reader = MagicMock()
    portfolio_reader.list_portfolios.return_value = [
        PortfolioMeta(id="default", name="Main", is_default=True),
        PortfolioMeta(id="port_pvd", name="PVD"),
    ]
    portfolio_reader.get_portfolio_state.side_effect = (
        lambda portfolio_id="default": pvd_state if portfolio_id == "port_pvd" else ext_state
    )

    start = date(2024, 12, 1)
    series_2y = [
        ((start + timedelta(days=i)).isoformat(), (Decimal("10") * (Decimal("1.08") ** (Decimal(i) / Decimal("365.25")))).quantize(Decimal("0.0001")))
        for i in range(0, 731, 7)
    ]
    fund_data_port = MagicMock()
    fund_data_port.fetch_constituents.return_value = None
    fund_data_port.fetch_nav_series.return_value = series_2y

    macro_reader = MagicMock()
    macro_reader.get_latest_macro_strategy.return_value = {
        "overall_regime": "Reflation",
        "regional_evaluations": {"US": {"growth_score": 0.45}},
    }
    macro_reader.get_latest_sector_rotation.return_value = None

    axis_reader = MagicMock()
    axis_reader.get_confirmed_investment_axis.return_value = {
        "allocation_rows": [
            {"category_name": "Equity", "target_percent": "60"},
            {"category_name": "Fixed Income", "target_percent": "40"},
        ]
    }

    ai_analyst = MagicMock()
    ai_analyst.analyze_fund_signals.return_value = (
        {
            "PVD_SINSA_GLOB": AiFundSignal(
                fund_code="PVD_SINSA_GLOB",
                conviction_tilt_pct=Decimal("0.0"),
                fx_alignment="neutral",
                rationale="Neutral",
            )
        },
        "Neutral summary",
    )

    svc = PvdAllocationService(
        plan_config_port=plan_port,
        portfolio_reader=portfolio_reader,
        fund_data_port=fund_data_port,
        macro_reader=macro_reader,
        axis_reader=axis_reader,
        ai_analyst=ai_analyst,
        sidecar_port=PvdSidecarRuntimeCacheAdapter(cache_dir=tmp_path / "runtime" / "advisory_cache" / "pvd"),
    )

    req = PvdRecommendRequestDTO(scope="total_wealth", risk_profile="axis")
    q_res = svc.recommend_quant("port_pvd", req)
    ai_res = svc.recommend_ai_assisted("port_pvd", req)

    payload = ai_analyst.analyze_fund_signals.call_args[0][0]
    assert payload["risk_profile"] == "axis"
    assert payload["axis_asset_targets"] == {"equity": 60.0, "fixed": 40.0, "gold": 0.0}
    assert payload["macro_region_scores"] == {"US": 0.45}
    assert payload["pvd_total_nav_thb"] == 400000.0
    assert payload["external_nav_thb"] == 600000.0
    assert payload["external_asset_class_weights_pct"]["equity"] == 100.0
    funds_by_code = {f["fund_code"]: f for f in payload["funds"]}
    assert funds_by_code["PVD_SINSA_GLOB"]["return_multi_year_pct"] is not None
    assert funds_by_code["PVD_SINSA_GLOB"]["return_1y_pct"] is not None
    assert funds_by_code["PVD_SINSA_GLOB"]["max_drawdown_pct"] is not None
    assert funds_by_code["PVD_SINSA_GLOB"]["expense_ratio_pct"] == 1.38
    assert funds_by_code["PVD_SINSA_FI"]["expense_ratio_pct"] == 0.42
    # Zero AI tilt in total_wealth must match Quant baseline identically (proves external_asset_class_weights_pct preserved)
    assert ai_res.existing_weights_pct == q_res.existing_weights_pct


def test_pvd_research_intel_adapter_reads_claim_statement_thai_aliases_and_news_funnel(tmp_path):
    import json
    from tools.portfolio.adapters.pvd_allocation_adapters import (
        PvdAiSignalAnalystAdapter,
        PvdResearchIntelAdapter,
    )

    thesis_dir = tmp_path / "theses"
    thesis_dir.mkdir(parents=True)
    (thesis_dir / "NVDA_theses.json").write_text(
        json.dumps([{"claim_statement": "NVDA AI accelerator moat", "status": "ACTIVE"}]),
        encoding="utf-8",
    )
    (thesis_dir / "CPALL.BK_theses.json").write_text(
        json.dumps([
            {"claim_statement": "Old broken thesis", "status": "INVALIDATED"},
            {"claim_statement": "CPALL SSSG recovery in 2H", "status": "ACTIVE"},
        ]),
        encoding="utf-8",
    )

    digest_path = tmp_path / "digest_store.json"
    digest_path.write_text(
        json.dumps({"schema_version": 1, "latest_daily": None, "cached_news_candidates": []}),
        encoding="utf-8",
    )
    funnel_path = tmp_path / "news_funnel_state.json"
    funnel_path.write_text(
        json.dumps({
            "pending_events": [],
            "raw_candidates": [
                {"title": "Fed signals steady path", "summary": "Rates unchanged", "published_at": "2026-12-12T08:00:00Z"},
                {
                    "title": "Thai GDP beats forecast",
                    "summary": 'Exports rebound <a href="https://example.com" target="_blank">Read more',
                    "published": "2026-12-13",
                },
            ],
        }),
        encoding="utf-8",
    )

    adapter = PvdResearchIntelAdapter(
        vault_path=tmp_path / "vault",
        thesis_dir=thesis_dir,
        digest_path=digest_path,
        news_funnel_path=funnel_path,
    )

    theses = adapter.get_theses_for_tickers(["NVDA/US", "CPALL", "CPALL/TH"])
    assert theses["NVDA/US"] == ["NVDA AI accelerator moat"]
    assert theses["CPALL"] == ["CPALL SSSG recovery in 2H"]
    assert theses["CPALL/TH"] == ["CPALL SSSG recovery in 2H"]

    news = adapter.get_recent_news_digest(limit=5)
    assert len(news) == 2
    assert news[0]["title"] == "Thai GDP beats forecast"
    assert "<a " not in news[0]["summary"]
    assert news[0]["summary"] == "Exports rebound Read more"
    assert news[1]["title"] == "Fed signals steady path"

    with patch("tools.portfolio.adapters.pvd_allocation_adapters.invoke_structured_llm") as mock_llm:
        mock_llm.return_value = MagicMock(signals=[], ai_summary="ok")
        analyst = PvdAiSignalAnalystAdapter()
        analyst.analyze_fund_signals({"funds": []})
        assert mock_llm.call_args.kwargs["max_output_tokens"] >= 6000


def test_extract_macro_context_supports_regional_assessments_and_skips_none_scores():
    from application.portfolio.pvd_allocation_service import _extract_macro_context

    macro_strat = {
        "overall_regime": "Reflation",
        "regional_assessments": {
            "United States": {"growth_score": 0.3333, "economic_state": "Reflation"},
            "Japan": {"growth_score": 1.0, "economic_state": "Reflation"},
            "Thailand": {"growth_score": 0.0, "economic_state": "Stagflation"},
            "India": {"growth_score": -1.0, "economic_state": "Unknown"},
            "China": {"growth_score": None, "economic_state": "Unknown"},
        },
    }
    regime, _, _, region_scores, _ = _extract_macro_context(macro_strat, None)
    assert regime == "Reflation"
    assert region_scores == {
        "United States": Decimal("0.3333"),
        "Japan": Decimal("1.0"),
        "Thailand": Decimal("0.0"),
        "India": Decimal("-1.0"),
    }
    assert "China" not in region_scores

    # Legacy regional_evaluations key remains supported
    _, _, _, legacy_scores, _ = _extract_macro_context(
        {"overall_regime": "Goldilocks", "regional_evaluations": {"US": {"growth_score": 0.75}}},
        None,
    )
    assert legacy_scores == {"US": Decimal("0.75")}


def _dividend_service(tmp_path, *, histories, facts, legacy=None, ai_analyst=None):
    """PVD service over in-memory fund data; ``facts`` values may be exceptions."""
    pvd_state = PortfolioState(
        last_updated=_now_iso(),
        summary=Summary(total_value_thb=400000.0),
        holdings=[Holding(symbol="PVD_A", asset_type="PVD", units=1, market_value_thb=400000.0)],
    )
    plan_port = MagicMock()
    plan_port.get_plan_config.return_value = PvdPlanConfig(
        plan_name="Test PVD",
        funds=[
            PvdSelectableFundConfig(
                fund_code=code, display_name=code, proxy_symbol=proxy, asset_class="EQUITY_GLOBAL", region="Global"
            )
            for code, proxy in (("PVD_A", "FUND-A"), ("PVD_B", "FUND-B"))
        ],
    )
    reader = MagicMock()
    reader.list_portfolios.return_value = []
    reader.get_portfolio_state.return_value = pvd_state

    def fetch_facts(fund_id):
        value = facts[fund_id]
        if isinstance(value, Exception):
            raise value
        return value

    fund_port = MagicMock()
    fund_port.fetch_constituents.return_value = None
    fund_port.fetch_nav_history.side_effect = lambda sym: (
        FundNavHistory(status="OK", requested_symbol=sym, fund_id=sym, series=tuple(histories[sym]))
        if sym in histories
        else FundNavHistory(status="NOT_FOUND", requested_symbol=sym)
    )
    fund_port.fetch_nav_series.side_effect = lambda sym, lookback_days=756: (legacy or {}).get(sym, [])
    fund_port.fetch_fund_facts.side_effect = fetch_facts
    macro_reader = MagicMock()
    macro_reader.get_latest_macro_strategy.return_value = None
    macro_reader.get_latest_sector_rotation.return_value = None
    return PvdAllocationService(
        plan_config_port=plan_port,
        portfolio_reader=reader,
        fund_data_port=fund_port,
        macro_reader=macro_reader,
        ai_analyst=ai_analyst,
        sidecar_port=PvdSidecarRuntimeCacheAdapter(cache_dir=tmp_path / "pvd"),
    )


def _weekly_nav(ex_dividend_index=None, cash="0"):
    """Three years of slowly rising weekly NAV that drops by ``cash`` from the ex-date onward."""
    from datetime import date, timedelta

    out = []
    for i in range(157):
        nav = Decimal("10") + Decimal(i) * Decimal("0.01")
        if ex_dividend_index is not None and i >= ex_dividend_index:
            nav -= Decimal(cash)
        out.append(((date(2023, 12, 18) + timedelta(days=7 * i)).isoformat(), nav))
    return out


def test_pvd_metrics_include_dividends_and_leave_non_payers_unchanged(tmp_path):
    payer, plain = _weekly_nav(130, "1"), _weekly_nav()
    svc = _dividend_service(
        tmp_path,
        histories={"FUND-A": payer, "FUND-B": plain},
        facts={"FUND-A": FundFacts(dividends=((payer[130][0], Decimal("1")),)), "FUND-B": FundFacts(dividends=())},
    )
    opt_input, _, _, meta = svc._build_optimization_context("p")
    a, b = opt_input.metrics_by_code["PVD_A"], opt_input.metrics_by_code["PVD_B"]
    window = lambda s: [p for p in s if p[0] >= "2024-11-22"]  # noqa: E731 - 756 days before the last NAV
    nav_only, _ = compute_nav_risk_metrics({"A": window(payer), "B": window(plain)})

    assert nav_only["A"]["return_1y_pct"] < 0 < a.return_1y_pct
    assert a.max_drawdown_pct > nav_only["A"]["max_drawdown_pct"]
    assert (a.return_basis, a.dividend_data_quality, a.dividend_note) == ("TOTAL_RETURN", "COMPLETE", None)
    assert (b.return_1y_pct, b.return_multi_year_pct, b.annualized_vol_pct, b.max_drawdown_pct) == tuple(
        nav_only["B"][k] for k in ("return_1y_pct", "return_multi_year_pct", "annualized_vol_pct", "max_drawdown_pct")
    )
    assert meta["dividend_warnings"] == []


def test_pvd_labels_partial_unavailable_and_suffix_fallback(tmp_path):
    nav = _weekly_nav()
    # The provider's 2024 return disagrees, and 2024 lies partly inside the lookback window.
    partial = FundFacts(dividends=(), annual_returns_pct=((2024, Decimal("20")),))
    svc = _dividend_service(
        tmp_path, histories={"FUND-A": nav, "FUND-B": nav}, facts={"FUND-A": partial, "FUND-B": RuntimeError("down")}
    )
    res = svc.recommend_quant("p")
    recs = {r.fund_code: r for r in res.recommendations}
    assert (recs["PVD_A"].return_basis, recs["PVD_A"].dividend_data_quality) == ("TOTAL_RETURN", "PARTIAL")
    assert "2024" in recs["PVD_A"].dividend_note
    assert (recs["PVD_B"].return_basis, recs["PVD_B"].dividend_data_quality) == ("NAV_PRICE_ONLY", "UNAVAILABLE")
    assert any(w.startswith("PVD_A:") and "2024" in w for w in res.warnings)
    assert any("ดึงประวัติปันผลไม่ได้ 1 กอง (PVD_B)" in w for w in res.warnings)

    # A symbol only the suffix-tolerant lookup can resolve keeps its metrics; a known non-payer needs no warning.
    svc = _dividend_service(
        tmp_path,
        histories={"FUND-B": nav},
        facts={"FUND-B": FundFacts(dividend_policy="NON_PAYING")},
        legacy={"FUND-A": nav[-100:]},
    )
    opt_input, readiness, _, meta = svc._build_optimization_context("p")
    assert readiness.funds_with_nav_history_count == 2
    assert opt_input.metrics_by_code["PVD_A"].return_basis == "NAV_PRICE_ONLY"
    assert opt_input.metrics_by_code["PVD_A"].return_1y_pct is not None
    assert opt_input.metrics_by_code["PVD_B"].dividend_note is None
    assert len(meta["dividend_warnings"]) == 1 and "PVD_A" in meta["dividend_warnings"][0]


def test_pvd_ai_cache_is_not_reused_when_return_basis_changes(tmp_path):
    nav = _weekly_nav()
    analyst = MagicMock()
    analyst.analyze_fund_signals.return_value = (
        {"PVD_A": AiFundSignal(fund_code="PVD_A", conviction_tilt_pct=Decimal("1"))},
        "summary",
    )
    histories = {"FUND-A": nav, "FUND-B": nav}
    complete = FundFacts(dividends=())
    before = _dividend_service(
        tmp_path, histories=histories, facts={"FUND-A": RuntimeError("down"), "FUND-B": complete}, ai_analyst=analyst
    )
    before.recommend_ai_assisted("p")
    payload = {f["fund_code"]: f for f in analyst.analyze_fund_signals.call_args[0][0]["funds"]}
    assert (payload["PVD_A"]["return_basis"], payload["PVD_A"]["dividend_data_quality"]) == (
        "NAV_PRICE_ONLY",
        "UNAVAILABLE",
    )
    assert payload["PVD_B"]["return_basis"] == "TOTAL_RETURN"

    after = _dividend_service(
        tmp_path, histories=histories, facts={"FUND-A": complete, "FUND-B": complete}, ai_analyst=analyst
    )
    after.recommend_ai_assisted("p")
    assert analyst.analyze_fund_signals.call_count == 2
    after.recommend_ai_assisted("p")
    assert analyst.analyze_fund_signals.call_count == 2
