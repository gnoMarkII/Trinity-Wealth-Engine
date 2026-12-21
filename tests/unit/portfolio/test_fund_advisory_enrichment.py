"""Unit tests for Phase 3.2 Portfolio Advisory held-fund enrichment & rule-based flags."""
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

from application.portfolio.advisory_service import PortfolioAdvisoryService
from core.portfolio_advisory.fund_advisory_enrichment import (
    FUND_HIGH_CORRELATION_THRESHOLD,
    FUND_HIGH_DRAWDOWN_THRESHOLD_PCT,
    FUND_HIGH_OVERLAP_THRESHOLD_PCT,
    evaluate_held_fund_advisory_flags,
)
from core.portfolio_advisory.llm_payload_builder import build_advisory_llm_payload
from core.portfolio_advisory.models import (
    AdvisoryDataMode,
    DualCurrencyCashPlan,
    PortfolioAdvisoryQuantReport,
    PortfolioRiskRadar,
)


def test_evaluate_held_fund_advisory_flags_thresholds():
    items = [
        {
            "symbol": "FUND-HIGH-DD",
            "name_th": "กองผันผวนสูง",
            "currency": "THB",
            "weight_pct": 20.0,
            "return_1y_pct": 5.0,
            "cagr_3y_pct": 3.0,
            "annualized_vol_pct": 22.0,
            "max_drawdown_pct": float(FUND_HIGH_DRAWDOWN_THRESHOLD_PCT) - 3.5,
            "sharpe_proxy": 0.05,
            "dividend_policy": "NON_PAYING",
            "data_quality": "FULL",
            "is_stale": False,
        },
        {
            "symbol": "FUND-OK",
            "name_th": "กองปกติ",
            "currency": "THB",
            "weight_pct": 15.0,
            "return_1y_pct": 8.0,
            "cagr_3y_pct": 6.0,
            "annualized_vol_pct": 10.0,
            "max_drawdown_pct": -12.0,
            "sharpe_proxy": 0.4,
            "dividend_policy": "NON_PAYING",
            "data_quality": "FULL",
            "is_stale": False,
        },
    ]
    corrs = [
        {"symbol_a": "FUND-HIGH-DD", "symbol_b": "FUND-OK", "correlation": FUND_HIGH_CORRELATION_THRESHOLD},
    ]
    overlaps = [
        {"symbol_a": "FUND-HIGH-DD", "symbol_b": "FUND-OK", "overlap_total_pct": FUND_HIGH_OVERLAP_THRESHOLD_PCT + Decimal("2.5")},
    ]

    summary, warnings = evaluate_held_fund_advisory_flags(items, corrs, overlaps)
    assert len(summary) == 2
    codes = {(w.guardrail_code, w.ticker) for w in warnings}
    assert ("FUND_HIGH_DRAWDOWN", "FUND-HIGH-DD") in codes
    assert ("FUND_HIGH_CORRELATION", "FUND-HIGH-DD / FUND-OK") in codes
    assert ("FUND_HIGH_OVERLAP", "FUND-HIGH-DD / FUND-OK") in codes


def test_llm_payload_includes_held_funds_performance():
    report = PortfolioAdvisoryQuantReport(
        evaluated_at="2026-12-20T12:00:00Z",
        data_mode=AdvisoryDataMode.PORTFOLIO_BUCKET_ONLY,
        portfolio_state_hash="hash1",
        total_nav_thb=Decimal("100000"),
        cash_plan=DualCurrencyCashPlan(
            cash_thb_available=Decimal("10000"),
            cash_usd_available=Decimal("0"),
            usd_thb_fx_rate=None,
        ),
        risk_radar=PortfolioRiskRadar(),
        fund_performance_summary=[{"symbol": "B-GLOBAL", "max_drawdown_pct": -18.5}],
    )
    payload = build_advisory_llm_payload(report)
    assert "held_funds_performance" in payload
    assert payload["held_funds_performance"][0]["symbol"] == "B-GLOBAL"


def test_advisory_service_enrichment_is_fail_open():
    portfolio_reader = MagicMock()
    portfolio_reader.get_current_portfolio_state.return_value = SimpleNamespace(
        holdings=[
            SimpleNamespace(symbol="B-GLOBAL", asset_type="Fund", market_value_thb=50000, status="active"),
            SimpleNamespace(symbol="MSFT", asset_type="Stock", market_value_thb=50000, status="active"),
        ],
        cash_thb=0,
        cash_usd=0,
        usd_thb_rate=35.0,
        allocation_targets=[],
    )
    macro_reader = MagicMock()
    macro_reader.get_latest_macro_strategy.return_value = None
    macro_reader.get_latest_sector_rotation.return_value = None
    sidecar_reader = MagicMock()
    sidecar_reader.get_all_equity_sidecars.return_value = {}
    sidecar_reader.get_watchlist_sidecars.return_value = {}
    fund_perf_svc = MagicMock()
    fund_perf_svc.evaluate_held_funds_for_advisory.side_effect = RuntimeError("upstream boom")

    svc = PortfolioAdvisoryService(
        portfolio_reader=portfolio_reader,
        macro_reader=macro_reader,
        sidecar_reader=sidecar_reader,
        vault_port=MagicMock(),
        synthesizer_port=MagicMock(),
        fund_performance_service=fund_perf_svc,
    )

    with MagicMock() as _:
        from unittest.mock import patch
        dummy_report = PortfolioAdvisoryQuantReport(
            evaluated_at="2026-12-20T12:00:00Z",
            data_mode=AdvisoryDataMode.PORTFOLIO_BUCKET_ONLY,
            portfolio_state_hash="h",
            total_nav_thb=Decimal("100000"),
            cash_plan=DualCurrencyCashPlan(
                cash_thb_available=Decimal("0"),
                cash_usd_available=Decimal("0"),
                usd_thb_fx_rate=None,
            ),
            risk_radar=PortfolioRiskRadar(),
        )
        with patch("application.portfolio.advisory_service.evaluate_portfolio_advisory", return_value=dummy_report):
            report = svc.get_advisory_quant_report(portfolio_id="default")
            assert report.fund_performance_summary == []
            fund_perf_svc.evaluate_held_funds_for_advisory.assert_called_once()
