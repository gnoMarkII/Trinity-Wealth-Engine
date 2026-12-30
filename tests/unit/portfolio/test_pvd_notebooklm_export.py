"""Unit and router contract tests for PVD Allocation NotebookLM Research Export."""
from __future__ import annotations

from decimal import Decimal
import asyncio
import json
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from application.portfolio.pvd_notebooklm_export_ports import PvdCorpusSnapshot
from application.portfolio.pvd_notebooklm_export_service import PvdNotebookLMExportService
from core.portfolio_advisory.pvd_models import (
    PvdFundMetrics,
    PvdFundSpec,
    PvdOptimizationInput,
)
from schemas.pvd_allocation_schemas import (
    AiFundSignalDTO,
    PvdAiSidecarRecord,
    PvdDataReadinessDTO,
    PvdExposureSnapshotDTO,
    PvdPlanConfigDTO,
    PvdPlanConstraintsDTO,
    PvdRecommendationResponseDTO,
)
from tests.analyses import views
from tools.portfolio.adapters.pvd_notebooklm_adapter import (
    JsonPvdExportRepositoryAdapter,
    PvdCorpusReaderAdapter,
    PvdExportBundleBuilder,
)


def _sample_snapshot(portfolio_id: str = "port_b9daad") -> PvdCorpusSnapshot:
    return PvdCorpusSnapshot(
        portfolio_id=portfolio_id,
        plan_name="BBLAM SINSA",
        snapshot_at="2026-12-13T11:45:00Z",
        menu={
            "plan_name": "BBLAM SINSA",
            "constraints": {
                "default_scope": "total_wealth",
                "default_strategy": "macro_tilted",
                "risk_profile": "axis",
            },
        },
        active_quant={
            "state_hash": "abc12345",
            "active_share_pct": 46.5,
            "switch_recommended": True,
            "switch_reason": "Active Share >= 5%",
            "existing_weights_pct": {"PVD_SINSA_GLOB": 52.0, "PVD_SINSA_FI": 48.0},
            "monthly_dca_weights_pct": {"PVD_SINSA_GLOB": 52.0, "PVD_SINSA_FI": 48.0},
            "before_exposure": {"pvd_volatility_pct": 10.5, "sector_weights_pct": {"Information Technology": 25.0}},
            "after_exposure": {
                "pvd_volatility_pct": 8.9,
                "equity_pct": 52.0,
                "fixed_income_pct": 48.0,
                "gold_pct": 0.0,
                "effective_funds_count": 2.0,
                "hhi": 0.5008,
                "sector_weights_pct": {"Information Technology": 13.0},
                "top_stock_weights_pct": {"MSFT": 2.5},
                "crowded_sectors": [],
            },
            "recommendations": [
                {
                    "fund_code": "PVD_SINSA_GLOB",
                    "display_name": "ตราสารทุนทั่วโลก",
                    "asset_class": "EQUITY_GLOBAL",
                    "current_weight_pct": 30.0,
                    "recommended_weight_pct": 52.0,
                    "monthly_dca_weight_pct": 52.0,
                    "monthly_dca_amount_thb": 5200.0,
                    "risk_contribution_pct": 94.5,
                    "delta_value_thb": 85000.0,
                    "action_code": "INCREASE",
                    "attribution": {
                        "saa_base_pct": 51.27,
                        "macro_tilt_pct": 0.73,
                        "overlap_adjustment_pct": 0.0,
                        "summary_reason": "ฐาน (Core หลัก) 51.27% · Macro +0.73%",
                    },
                },
                {
                    "fund_code": "PVD_SINSA_USA",
                    "display_name": "หุ้นสหรัฐฯ (B-USALPHA)",
                    "asset_class": "EQUITY_US",
                    "current_weight_pct": 0.0,
                    "recommended_weight_pct": 0.0,
                    "monthly_dca_weight_pct": 0.0,
                    "monthly_dca_amount_thb": 0.0,
                    "risk_contribution_pct": 0.0,
                    "delta_value_thb": 0.0,
                    "action_code": "REDUCE",
                    "attribution": {
                        "saa_base_pct": 6.0,
                        "macro_tilt_pct": -1.5,
                        "overlap_adjustment_pct": -4.5,
                        "summary_reason": "ตัดออกเพื่อคุมจำนวนกองและขั้นต่ำ (5.0% / สูงสุด 5 กอง)",
                    },
                },
            ],
        },
        active_ai={
            "evaluated_at": "2026-12-13T11:40:00Z",
            "cached_generated_at": "2026-12-13T11:40:00Z",
            "cache_matches_current_plan": True,
            "ai_summary": "ลด Tech ลงเล็กน้อยและเน้นคุณภาพ",
            "after_exposure": {"pvd_volatility_pct": 8.7, "equity_pct": 50.0, "fixed_income_pct": 50.0, "gold_pct": 0.0},
            "ai_signals": {"PVD_SINSA_GLOB": {"conviction_tilt_pct": -1.5, "risk_flags": ["ความเสี่ยงกระจุกตัวกลุ่ม Tech"]}},
            "recommendations": [
                {
                    "fund_code": "PVD_SINSA_GLOB",
                    "recommended_weight_pct": 50.0,
                    "ai_signal": {
                        "conviction_tilt_pct": -1.5,
                        "fx_alignment": "neutral",
                        "rationale": "Tech ค่อนข้างแพง",
                        "risk_flags": ["ความเสี่ยงกระจุกตัวกลุ่ม Tech"],
                        "evidence_refs": ["MSFT", "NVDA"],
                    },
                }
            ],
        },
        strategy_matrix=[
            {
                "scope": "total_wealth",
                "strategy": "macro_tilted",
                "equity_pct": 76.5,
                "fixed_income_pct": 10.1,
                "gold_pct": 13.4,
                "pvd_volatility_pct": 8.29,
                "active_share_pct": 58.9,
                "picks": [{"fund_code": "PVD_SINSA_GLOB", "weight_pct": 52.0}],
            }
        ],
        readiness={"has_investor_axis": True, "has_macro_strategy": True},
        external_portfolios=[
            {"portfolio_id": "default", "name": "พอร์ตลงทุนหลัก", "nav_thb": 571447.0, "included": True},
            {"portfolio_id": "emg", "name": "เงินสำรองฉุกเฉิน", "nav_thb": 100000.0, "included": False},
        ],
        axis_targets={"equity": 75.0, "fixed": 15.0, "gold": 10.0},
        axis_snapshot={
            "basic_policy": "ลงทุนแบบ Core-Satellite เพื่อการเกษียณ",
            "risk_limits": {
                "max_drawdown": {
                    "field_id": "max_drawdown",
                    "value": 20.0,
                    "unit": "%",
                    "calculation_basis": "คำนวณจากพอร์ตเป้าหมาย 10 ล้านบาท",
                    "is_confirmed": True,
                },
            },
            "invest_targets": ["กองทุนดัชนีหุ้นโลก", "ทองคำ"],
            "exclude_targets": ["คริปโตเคอร์เรนซี"],
            "primary_methods": ["DCA + Rebalance"],
            "secondary_methods": ["Macro Regime Tilting"],
            "investment_horizon": "22 ปี (จนถึงเกษียณ)",
            "allocation_basis": "แบ่งตามบทบาท Core-Satellite",
            "rebalance_frequency": "ทุก 6 เดือน หรือเบี่ยงเบนเกิน ±5%",
            "allocation_rows": [
                {"category_name": "Global Equity Index", "target_percent": 75.0, "role_description": "เครื่องยนต์หลักเติบโตระยะยาว"},
            ],
            "role_models": ["Ray Dalio All Weather"],
            "non_actions": ["ไม่กู้เงินลงทุน (No Leverage)"],
            "principles": ["ยึดวินัย Rebalance ไม่ไล่ราคา"],
        },
        macro_context={
            "macro_regime": "Reflation",
            "macro_fx_view": None,
            "macro_evaluated_at": "2026-12-13T10:00:00Z",
            "macro_conviction_level": "medium",
            "macro_conviction_rationale": "เงินเฟ้อเหนียวแน่นและตลาดไทยเปราะบาง",
            "macro_regime_probabilities": {"Reflation": 0.55, "Stagflation": 0.2, "Goldilocks": 0.15, "Recession": 0.1},
            "macro_focus_themes": ["การบริหารความเสี่ยงจากเงินเฟ้อที่ยังคงอยู่ในระดับสูง"],
            "macro_regional_states": {
                "United States": {"economic_state": "Reflation", "growth_score": 0.33, "inflation_score": -1.0, "monetary_score": 0.5},
                "Thailand": {"economic_state": "Stagflation", "growth_score": 0.0, "inflation_score": -1.0, "monetary_score": 1.0},
            },
            "thailand_market_stance": {
                "rationale": "แรงขายต่างชาติและ Market Breadth เป็นลบ",
                "policy_spread_bps": 287.5,
                "yield_curve_spread_10y_2y_bps": 71.3,
                "investor_flow": {"foreign_net_mb": -2387.89, "institution_net_mb": -515.34, "retail_net_mb": 4100.41},
                "market_breadth": {"advance_decline_ratio": 0.51, "sentiment": "bearish"},
                "valuation": {"pe_ratio": 13.34, "pbv_ratio": 1.31, "dividend_yield": 4.44},
                "physical_gold": {"bar_sell_thb": 60000.0, "unit": "THB/Baht-weight"},
            },
            "macro_risk_scenarios": [
                {
                    "tail_risk": "ภาวะตลาดหมีในตลาดหุ้นสหรัฐฯ",
                    "probability": "medium",
                    "impact": "severe",
                    "trigger_to_activate": "VIX Index > 25.0",
                    "mitigation_strategy": "Put Option Protection",
                    "early_warning_indicators": ["VIX Index > 25.0"],
                }
            ],
            "macro_leading_sectors": ["XLRE", "XLU"],
            "macro_lagging_sectors": ["XLK"],
            "macro_region_scores": {"US": 0.4},
            "pvd_total_nav_thb": 388873.0,
            "external_nav_thb": 571447.0,
            "monthly_contribution_thb": 10000.0,
            "external_asset_class_weights_pct": {"equity": 91.0, "gold": 9.0},
            "external_sector_weights_pct": {"Technology": 34.5},
            "external_stock_weights_pct": {"NVDA": 8.2},
        },
        fund_metrics=[
            {
                "fund_code": "PVD_SINSA_GLOB",
                "display_name": "ตราสารทุนทั่วโลก",
                "proxy_symbol": "B-GLOBAL",
                "asset_class": "EQUITY_GLOBAL",
                "region": "Global",
                "fx_hedged": "hedged",
                "selection_mode": "include",
                "risk_level": 6,
                "expense_ratio_pct": 1.38,
                "current_weight_pct": 30.84,
                "annualized_vol_pct": 13.24,
                "return_multi_year_pct": 5.03,
                "return_1y_pct": 2.58,
                "max_drawdown_pct": -13.12,
                "return_basis": "TOTAL_RETURN",
                "dividend_data_quality": "PARTIAL",
                "dividend_note": "ผลตอบแทนปี 2024 ไม่ตรงกับแหล่งอ้างอิง",
                "master_fund_name": "Wellington Global Quality Growth Fund",
                "master_fund_ticker": "WELLINGTON-GQG",
                "look_through_as_of": "2026-10-31",
                "top_sectors": {"Information Technology": 25.0},
                "top_stocks": {"MSFT": 5.2},
                "top_holdings": [{"name": "Microsoft Corp", "ticker": "MSFT", "percent": 5.2, "asset_type": "EQUITY"}],
            },
            {
                "fund_code": "PVD_SINSA_USA",
                "display_name": "หุ้นสหรัฐฯ (B-USALPHA)",
                "proxy_symbol": "B-USALPHA",
                "asset_class": "EQUITY_US",
                "region": "US",
                "fx_hedged": "hedged",
                "selection_mode": "include",
                "risk_level": 6,
                "expense_ratio_pct": 1.61,
                "current_weight_pct": 0.0,
                "annualized_vol_pct": 19.02,
                "return_multi_year_pct": -7.72,
                "return_1y_pct": -13.14,
                "max_drawdown_pct": -22.45,
                "look_through_as_of": "2026-10-31",
                "top_sectors": {"Information Technology": 38.0},
                "top_stocks": {},
                "top_holdings": [{"name": "JPMorgan Funds - US Growth Fund", "ticker": None, "percent": 99.26, "asset_type": "EQUITY"}],
            },
            {
                "fund_code": "PVD_SINSA_FI",
                "display_name": "ตราสารหนี้ (BFPVD)",
                "proxy_symbol": "BFPVD",
                "asset_class": "FIXED_INCOME",
                "region": "Thailand",
                "fx_hedged": "thb",
                "selection_mode": "include",
                "risk_level": 4,
                "expense_ratio_pct": 0.42,
                "current_weight_pct": 10.0,
                "annualized_vol_pct": 0.68,
                "return_multi_year_pct": 2.58,
                "return_1y_pct": 1.67,
                "max_drawdown_pct": -0.83,
                "look_through_as_of": "2026-10-31",
                "top_sectors": {},
                "top_stocks": {},
                "top_holdings": [{"name": "พันธบัตรรัฐบาล พ.ศ. 2567", "ticker": None, "percent": 6.05, "asset_type": "BOND"}],
            },
        ],
        risk_analytics={
            "quant_risk_contributions_pct": {"PVD_SINSA_GLOB": 94.5, "PVD_SINSA_FI": 5.5},
            "ai_risk_contributions_pct": {"PVD_SINSA_GLOB": 93.0, "PVD_SINSA_FI": 7.0},
            "pairwise_correlations": {"PVD_SINSA_GLOB | PVD_SINSA_IRFO": 0.09},
        },
        research_intel={
            "matched_sidecars": {
                "NVDA": {
                    "core_conviction_score": 8.8,
                    "price_stage": "Markup",
                    "upside_12m_pct": 24.5,
                    "verdict": "BUY",
                }
            },
            "matched_theses": {"MSFT": ["Azure AI cloud ARR continues compounding >= 25%"]},
            "recent_news": [
                {"date": "2026-12-13", "title": "Fed signals steady path", "summary": "Rates held unchanged"},
                {
                    "date": "2026-12-13",
                    "title": "ECB <b>rate</b> update",
                    "summary": 'Inflation cooling <a href="https://example.com" target="_blank"',
                },
            ],
        },
        metadata={
            "counts": {
                "total_funds": 1,
                "active_quant_funds": 1,
                "has_ai_overlay": True,
                "external_portfolios_included": 1,
                "look_through_funds": 1,
                "nav_history_funds": 1,
                "strategy_modes_simulated": 1,
            },
            "warnings": [],
        },
    )


def test_pvd_export_bundle_repo_service_and_worker_lifecycle(tmp_path):
    export_root = tmp_path / "pvd_exports"
    reader = MagicMock()
    reader.capture_snapshot.return_value = _sample_snapshot("port_b9daad")

    builder = PvdExportBundleBuilder(export_root=export_root)
    repo = JsonPvdExportRepositoryAdapter(export_root=export_root)
    dispatcher = MagicMock()
    dispatcher.dispatch.side_effect = ["job_pvd_1", "job_pvd_2"]

    pipeline = MagicMock()
    pipeline.execute_export = AsyncMock(
        return_value={
            "notebook_id": "nb_pvd_123",
            "notebook_url": "https://notebooklm.google.com/notebook/nb_pvd_123",
            "status": "ready",
            "total_sources": 5,
            "uploaded_count": 5,
            "failed_count": 0,
        }
    )

    svc = PvdNotebookLMExportService(
        corpus_reader=reader,
        bundle_builder=builder,
        repo=repo,
        dispatcher=dispatcher,
        pipeline=pipeline,
    )

    # 1. Request export creates 5 markdown files + inventory + durable record
    rec1 = svc.request_export(portfolio_id="port_b9daad")
    assert rec1.state == "queued"
    assert rec1.job_id == "job_pvd_1"
    assert dispatcher.dispatch.call_args.kwargs["flow"] == "pvd_notebooklm"

    bundle_dir = Path(rec1.manifest_path).parent
    source_files = sorted(p.name for p in (bundle_dir / "sources").glob("*.md"))
    assert len(source_files) == 5
    assert source_files == [
        "00-research-guide.md",
        "01-allocation-plan.md",
        "02-fund-menu-and-metrics.md",
        "03-total-wealth-and-context.md",
        "04-structured-appendix.md",
    ]
    sources_dir = bundle_dir / "sources"
    md_01 = (sources_dir / "01-allocation-plan.md").read_text(encoding="utf-8")
    assert "฿10,000.00/เดือน" in md_01
    assert "฿5,200" in md_01
    assert "94.50%" in md_01
    assert "PVD_SINSA_USA" in md_01
    assert "ตัดออกเพื่อคุมจำนวนกองและขั้นต่ำ (5.0% / สูงสุด 5 กอง)" in md_01
    assert "ความเสี่ยงกระจุกตัวกลุ่ม Tech" in md_01

    md_02 = (sources_dir / "02-fund-menu-and-metrics.md").read_text(encoding="utf-8")
    assert "Euler Risk Contribution TRC%" in md_02
    assert "| 1.38% | รวมปันผล (ข้อมูลอาจไม่ครบ) |" in md_02
    assert "- `PVD_SINSA_GLOB`: ผลตอบแทนปี 2024 ไม่ตรงกับแหล่งอ้างอิง" in md_02
    assert "| `PVD_SINSA_GLOB` | `PVD_SINSA_IRFO` | 0.0900 |" in md_02
    corr_section = md_02.split("## Correlation Matrix", 1)[1]
    for corr_line in corr_section.splitlines():
        if corr_line.startswith("| `"):
            assert corr_line.count("|") == 4
    assert "Wellington Global Quality Growth Fund" in md_02
    assert "2026-10-31" in md_02
    assert "JPMorgan Funds - US Growth Fund" in md_02
    assert "พันธบัตรรัฐบาล พ.ศ. 2567" in md_02

    md_03 = (sources_dir / "03-total-wealth-and-context.md").read_text(encoding="utf-8")
    assert "ลงทุนแบบ Core-Satellite เพื่อการเกษียณ" in md_03
    assert "max_drawdown" in md_03
    assert "คำนวณจากพอร์ตเป้าหมาย 10 ล้านบาท" in md_03
    assert "คริปโตเคอร์เรนซี" in md_03
    assert "DCA + Rebalance" in md_03
    assert "Macro Regime Tilting" in md_03
    assert "22 ปี (จนถึงเกษียณ)" in md_03
    assert "แบ่งตามบทบาท Core-Satellite" in md_03
    assert "ทุก 6 เดือน หรือเบี่ยงเบนเกิน ±5%" in md_03
    assert "เครื่องยนต์หลักเติบโตระยะยาว" in md_03
    assert "Ray Dalio All Weather" in md_03
    assert "ไม่กู้เงินลงทุน (No Leverage)" in md_03
    assert "ยึดวินัย Rebalance ไม่ไล่ราคา" in md_03
    assert "34.50%" in md_03
    assert "Reflation 55%" in md_03
    assert "เงินเฟ้อเหนียวแน่นและตลาดไทยเปราะบาง" in md_03
    assert "การบริหารความเสี่ยงจากเงินเฟ้อที่ยังคงอยู่ในระดับสูง" in md_03
    assert "แรงขายต่างชาติและ Market Breadth เป็นลบ" in md_03
    assert "287.5 bps" in md_03
    assert "ภาวะตลาดหมีในตลาดหุ้นสหรัฐฯ" in md_03
    assert "Azure AI cloud ARR continues compounding" in md_03
    assert "Fed signals steady path" in md_03
    assert "ECB rate update" in md_03
    assert "Inflation cooling" in md_03
    assert "<a " not in md_03 and "<b>" not in md_03
    assert not re.search(r"^- \*\*\d+\.", md_03, re.M)

    md_04 = (sources_dir / "04-structured-appendix.md").read_text(encoding="utf-8")
    assert "axis_snapshot" in md_04
    assert "risk_analytics" in md_04
    assert "research_intel" in md_04
    assert "active_quant_recommendations" in md_04
    assert "JPMorgan Funds - US Growth Fund" in md_04

    # 2. Idempotent call with unchanged content hash cleans duplicate dir and reuses record
    rec2 = svc.request_export(portfolio_id="port_b9daad")
    assert rec2.export_id == rec1.export_id
    export_dirs = [p for p in export_root.iterdir() if p.is_dir() and p.name.startswith("pvd_export_")]
    assert len(export_dirs) == 1

    # 3. Worker claims CAS fence and transitions to ready with notebook URL
    asyncio.run(svc.execute_worker_job(job_id="job_pvd_1", instruction=rec1.export_id))
    finished = svc.get_latest_export("port_b9daad")
    assert finished is not None
    assert finished.state == "ready"
    assert finished.notebook_url == "https://notebooklm.google.com/notebook/nb_pvd_123"

    # CAS fence rejects duplicate claim on already terminal export
    assert repo.claim_for_execution(rec1.export_id, "job_dup") is None

    # 4. Simulate failed export & retry + manifest source status reconciliation
    repo.update_state(rec1.export_id, state="failed", stage="error", error_code="net", error_message="timeout")
    retried = svc.retry_export(rec1.export_id)
    assert retried.state == "queued"
    assert retried.job_id == "job_pvd_2"

    Path(rec1.manifest_path).write_text(
        json.dumps({
            "export_id": rec1.export_id,
            "bundle_hash": rec1.content_hash,
            "status": "ready",
            "notebook_id": "nb_pvd_123",
            "notebook_url": "https://notebooklm.google.com/notebook/nb_pvd_123",
            "sources": {
                "00-research-guide.md": {"status": "success", "source_id": "src_00"},
            },
        }),
        encoding="utf-8",
    )
    repo.update_state(rec1.export_id, state="uploading", stage="verifying")
    reconciled = svc.get_export(rec1.export_id)
    assert reconciled is not None
    assert reconciled.state == "ready"
    assert reconciled.inventory["manifest_sources"]["00-research-guide.md"]["source_id"] == "src_00"


def test_pvd_corpus_reader_captures_tickerless_holdings_and_master_fund():
    from application.portfolio.pvd_allocation_service import PvdAllocationService

    mock_svc = MagicMock()
    mock_svc._result_to_response_dto.side_effect = lambda **kw: PvdAllocationService._result_to_response_dto(
        mock_svc, **kw
    )
    mock_svc.get_menu.return_value = PvdPlanConfigDTO(
        plan_name="Test PVD",
        constraints=PvdPlanConstraintsDTO(),
    )

    funds = [
        PvdFundSpec(
            fund_code="PVD_SINSA_USA",
            display_name="หุ้นสหรัฐฯ (B-USALPHA)",
            proxy_symbol="B-USALPHA",
            asset_class="EQUITY_US",
            region="US",
            risk_level=6,
        ),
        PvdFundSpec(
            fund_code="PVD_SINSA_GLOB",
            display_name="ตราสารทุนทั่วโลก",
            proxy_symbol="B-GLOBAL",
            asset_class="EQUITY_GLOBAL",
            region="Global",
            risk_level=6,
        ),
    ]
    opt_input = PvdOptimizationInput(
        portfolio_id="port_b9daad",
        pvd_total_nav_thb=Decimal("100000"),
        monthly_contribution_thb=Decimal("10000"),
        funds=funds,
        metrics_by_code={
            "PVD_SINSA_USA": PvdFundMetrics(
                fund_code="PVD_SINSA_USA",
                has_look_through=True,
                nav_observations=500,
                return_basis="NAV_PRICE_ONLY",
                dividend_note="ไม่รวมปันผล",
            ),
            "PVD_SINSA_GLOB": PvdFundMetrics(fund_code="PVD_SINSA_GLOB", has_look_through=True, nav_observations=500),
        },
    )
    readiness = PvdDataReadinessDTO(has_investor_axis=True, has_macro_strategy=True)
    constituents_by_code = {
        "PVD_SINSA_USA": SimpleNamespace(
            master_fund_name=None,
            master_fund_ticker=None,
            as_of_date="2026-10-31",
            top_holdings=[
                SimpleNamespace(name="JPMorgan Funds - US Growth Fund", ticker=None, percent=Decimal("99.26"), asset_type="EQUITY"),
            ],
        ),
        "PVD_SINSA_GLOB": SimpleNamespace(
            master_fund_name="Wellington Global Quality Growth Fund",
            master_fund_ticker="WELLINGTON-GQG",
            as_of_date="2026-10-31",
            top_holdings=[
                SimpleNamespace(name="Microsoft Corp", ticker="MSFT", percent=Decimal("5.20"), asset_type="EQUITY"),
            ],
        ),
    }
    raw_meta = {
        "axis_snap": {"basic_policy": "Core-Satellite"},
        "all_top_tickers": ["MSFT"],
        "constituents_by_code": constituents_by_code,
        "dividend_warnings": ["PVD_SINSA_USA: ไม่รวมปันผล"],
    }
    mock_svc._build_optimization_context.return_value = (opt_input, readiness, [], raw_meta)

    exp_snap = PvdExposureSnapshotDTO(
        scope="total_wealth",
        total_evaluated_nav_thb=100000.0,
        pvd_volatility_pct=10.0,
        hhi=1.0,
        effective_funds_count=1.0,
        equity_pct=100.0,
        fixed_income_pct=0.0,
        gold_pct=0.0,
    )
    mock_svc.recommend_quant.return_value = PvdRecommendationResponseDTO(
        portfolio_id="port_b9daad",
        mode="quant",
        evaluated_at="2026-12-13T12:00:00Z",
        state_hash="hash123",
        is_valid=True,
        data_readiness=readiness,
        active_share_pct=10.0,
        switch_recommended=True,
        switch_reason="test",
        existing_weights_pct={"PVD_SINSA_GLOB": 100.0},
        before_exposure=exp_snap,
        after_exposure=exp_snap,
    )

    reader = PvdCorpusReaderAdapter(pvd_service=mock_svc)
    snap = reader.capture_snapshot("port_b9daad")

    by_code = {row["fund_code"]: row for row in snap.fund_metrics}
    assert by_code["PVD_SINSA_USA"]["risk_level"] == 6
    assert by_code["PVD_SINSA_USA"]["return_basis"] == "NAV_PRICE_ONLY"
    assert by_code["PVD_SINSA_USA"]["dividend_note"] == "ไม่รวมปันผล"
    assert "PVD_SINSA_USA: ไม่รวมปันผล" in snap.metadata["warnings"]
    assert by_code["PVD_SINSA_USA"]["look_through_as_of"] == "2026-10-31"
    assert by_code["PVD_SINSA_USA"]["top_holdings"] == [
        {
            "name": "JPMorgan Funds - US Growth Fund",
            "ticker": None,
            "percent": 99.26,
            "asset_type": "EQUITY",
        }
    ]
    assert by_code["PVD_SINSA_GLOB"]["master_fund_name"] == "Wellington Global Quality Growth Fund"
    assert by_code["PVD_SINSA_GLOB"]["master_fund_ticker"] == "WELLINGTON-GQG"


def test_pvd_corpus_reader_ai_cache_match_and_macro_details():
    import hashlib

    from application.portfolio.pvd_allocation_service import PvdAllocationService

    mock_svc = MagicMock()
    mock_svc._result_to_response_dto.side_effect = lambda **kw: PvdAllocationService._result_to_response_dto(
        mock_svc, **kw
    )
    mock_svc.get_menu.return_value = PvdPlanConfigDTO(
        plan_name="Test PVD",
        constraints=PvdPlanConstraintsDTO(),
    )
    funds = [
        PvdFundSpec(
            fund_code="PVD_SINSA_GLOB",
            display_name="ตราสารทุนทั่วโลก",
            proxy_symbol="B-GLOBAL",
            asset_class="EQUITY_GLOBAL",
            region="Global",
            risk_level=6,
        ),
    ]
    opt_input = PvdOptimizationInput(
        portfolio_id="port_b9daad",
        pvd_total_nav_thb=Decimal("100000"),
        monthly_contribution_thb=Decimal("10000"),
        funds=funds,
        metrics_by_code={"PVD_SINSA_GLOB": PvdFundMetrics(fund_code="PVD_SINSA_GLOB", nav_observations=500)},
        macro_regime="Reflation",
        macro_region_scores={"United States": Decimal("0.33")},
    )
    readiness = PvdDataReadinessDTO(has_investor_axis=True, has_macro_strategy=True)
    raw_meta = {
        "axis_snap": {"basic_policy": "Core-Satellite"},
        "all_top_tickers": ["MSFT"],
        "constituents_by_code": {},
        "macro_strategy": {
            "evaluated_at": "2026-12-13T10:00:00Z",
            "conviction_level": "medium",
            "conviction_rationale": "Reflation regime rationale",
            "regime_probabilities": {"Reflation": 0.55, "Stagflation": 0.2},
            "focus_themes": ["Inflation hedging"],
            "regional_assessments": {
                "United States": {"economic_state": "Reflation", "growth_score": 0.33, "inflation_score": -1.0, "monetary_score": 0.5},
                "China": {"economic_state": "Unknown", "growth_score": None},
            },
            "thailand_market_stance": {"rationale": "SET fragile", "policy_spread_bps": 287.5},
            "risk_scenarios": [{"tail_risk": "US Bear", "probability": "medium", "impact": "severe", "trigger_to_activate": "VIX > 25", "mitigation_strategy": "Put"}],
        },
    }
    mock_svc._build_optimization_context.return_value = (opt_input, readiness, [], raw_meta)
    exp_snap = PvdExposureSnapshotDTO(
        scope="total_wealth",
        total_evaluated_nav_thb=100000.0,
        pvd_volatility_pct=10.0,
        hhi=1.0,
        effective_funds_count=1.0,
        equity_pct=100.0,
        fixed_income_pct=0.0,
        gold_pct=0.0,
    )
    mock_svc.recommend_quant.return_value = PvdRecommendationResponseDTO(
        portfolio_id="port_b9daad",
        mode="quant",
        evaluated_at="2026-12-13T12:00:00Z",
        state_hash="quant_hash_abc",
        is_valid=True,
        data_readiness=readiness,
        active_share_pct=10.0,
        switch_recommended=True,
        switch_reason="test",
        existing_weights_pct={"PVD_SINSA_GLOB": 100.0},
        before_exposure=exp_snap,
        after_exposure=exp_snap,
    )
    mock_intel = MagicMock()
    mock_intel.get_equity_sidecars.return_value = views({"MSFT": {"quant_signals": {
        "deterministic_scorecard": {"core_conviction_score": 8.5, "action_stance": "HOLD_WAIT"},
        "tactical_setup": {"price_stage": "STAGE_2_MARKUP"},
        "reverse_dcf_result": {"upside_12m_pct": 12.5, "target_price_12m": 112.5},
    }}})
    mock_intel.get_theses_for_tickers.return_value = {"MSFT": ["Strong moat"]}
    mock_intel.get_recent_news_digest.return_value = [{"date": "2026-12-13", "title": "Fed steady"}]

    expected_ai_hash = hashlib.sha256(
        json.dumps(
            {
                "quant_state_hash": "quant_hash_abc",
                "matched_sidecars": ["MSFT"],
                "theses": ["MSFT"],
                "news_titles": ["Fed steady"],
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()[:16]

    mock_sidecar = MagicMock()
    mock_sidecar.load_latest_ai_cache.return_value = PvdAiSidecarRecord(
        portfolio_id="port_b9daad",
        state_hash=expected_ai_hash,
        generated_at="2026-12-13T12:05:00Z",
        ai_summary="Tilt test",
        signals={
            "PVD_SINSA_GLOB": AiFundSignalDTO(
                fund_code="PVD_SINSA_GLOB",
                conviction_tilt_pct=2.0,
                fx_alignment="neutral",
                rationale="Good core",
            )
        },
    )

    reader = PvdCorpusReaderAdapter(pvd_service=mock_svc, sidecar_port=mock_sidecar, intel_reader=mock_intel)
    snap_match = reader.capture_snapshot("port_b9daad")
    assert snap_match.active_ai is not None
    assert snap_match.active_ai["cache_matches_current_plan"] is True
    assert snap_match.research_intel["matched_sidecars"] == {"MSFT": {
        "core_conviction_score": 8.5, "price_stage": "STAGE_2_MARKUP", "upside_12m_pct": 12.5, "verdict": "HOLD_WAIT"}}
    assert snap_match.macro_context["macro_conviction_level"] == "medium"
    assert snap_match.macro_context["macro_regime_probabilities"] == {"Reflation": 0.55, "Stagflation": 0.2}
    assert "United States" in snap_match.macro_context["macro_regional_states"]
    assert "China" not in snap_match.macro_context["macro_regional_states"]

    mock_sidecar.load_latest_ai_cache.return_value = PvdAiSidecarRecord(
        portfolio_id="port_b9daad",
        state_hash="stale_hash_9999",
        generated_at="2026-12-13T12:05:00Z",
        ai_summary="Old tilt",
        signals=mock_sidecar.load_latest_ai_cache.return_value.signals,
    )
    snap_stale = reader.capture_snapshot("port_b9daad")
    assert snap_stale.active_ai is not None
    assert snap_stale.active_ai["cache_matches_current_plan"] is False
