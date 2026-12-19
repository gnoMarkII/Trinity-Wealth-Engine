"""Round 6 equity audit regressions (2026-12-19).

1. Reverse DCF reinvestment: ROIC ex-goodwill input and a cap at the company's actual
   historical reinvestment (serial acquirers such as ROP were valued at ~17 % of price).
2. Asset-light financials (V/MA/PYPL, exchanges, rating agencies) get the industrial models;
   lenders filed under the same Yahoo industry (COF/SYF/AXP) stay excluded.
3. A deeply overvalued name no longer earns ACCUMULATE_ON_DIP from Stage 2 alone.
"""
from typing import List

import pytest

from core.equity_analytics.sector_policy import (
    is_asset_light_financial,
    is_balance_sheet_business,
    is_balance_sheet_sector,
)
from schemas.macro_schemas import MarketObservable
from schemas.micro_quant_schemas import (
    HistoricalFinancialItem,
    PiotroskiFScoreBreakdown,
    QuantSignals,
    ReverseDCFResult,
    TacticalSetup,
)
from tools.market.dcf_valuation import (
    _calculate_per_share_value,
    compute_institutional_reverse_dcf,
    historical_reinvestment_rate,
    is_dcf_excluded_sector,
)
from tools.market.equity_rules_engine import compute_deterministic_scorecard
from tools.market.financial_autopsy import FinancialAutopsyPeriod, calculate_piotroski_f_score


def _hist(rows: List[tuple]) -> List[HistoricalFinancialItem]:
    return [
        HistoricalFinancialItem(
            fiscal_year=year, revenue=rev, ebit=ebit, ebit_margin_pct=round(ebit / rev * 100, 2),
            depreciation=da, capex=capex, fcf=fcf,
        )
        for year, rev, ebit, da, capex, fcf in rows
    ]


# ROP-like: amortisation-heavy acquirer whose FCF exceeds EBIT every year.
ROP_HISTORY = _hist([
    ("2023A", 6_177.8e6, 1_745.2e6, 755.2e6, 108.0e6, 1_927.1e6),
    ("2024A", 7_039.2e6, 1_996.8e6, 812.8e6, 111.0e6, 2_282.2e6),
    ("2025A", 7_902.5e6, 2_235.4e6, 898.2e6, 104.7e6, 2_435.6e6),
])


def _obs(oid: str, indicator: str, value: str, bucket: str) -> MarketObservable:
    return MarketObservable(
        observable_id=oid, asset_bucket=bucket, region="US", indicator=indicator, value=value,
        unit="%", observed_at="2026-12-18", source_file="test", provider="test", is_valid=True,
    )


MACRO = {
    "obs_dgs10": _obs("obs_dgs10", "DGS10", "4.50", "fixed_income"),
    "obs_capm_erp": _obs("obs_capm_erp", "ERP_GSPC", "5.00", "equities"),
}


# ---------------------------------------------------------------------------
# 1. Historical reinvestment cap
# ---------------------------------------------------------------------------

def test_historical_reinvestment_rate_floors_at_zero_when_fcf_exceeds_nopat():
    assert historical_reinvestment_rate(ROP_HISTORY, 0.21) == 0.0


def test_historical_reinvestment_rate_is_one_minus_fcf_over_nopat():
    hist = _hist([
        ("2024A", 1000.0, 200.0, 50.0, 80.0, 79.0),
        ("2025A", 1100.0, 220.0, 55.0, 90.0, 87.0),
    ])
    # NOPAT = 420 x 0.79 = 331.8; FCF = 166 -> 1 - 166 / 331.8 = 0.4997
    assert historical_reinvestment_rate(hist, 0.21) == pytest.approx(0.4997, abs=1e-4)


@pytest.mark.parametrize("hist", [None, [], _hist([("2025A", 1000.0, 200.0, 50.0, 80.0, 90.0)])])
def test_historical_reinvestment_rate_needs_two_years(hist):
    assert historical_reinvestment_rate(hist, 0.21) is None


def test_historical_reinvestment_rate_none_when_nopat_not_positive():
    hist = _hist([
        ("2024A", 1000.0, -50.0, 50.0, 80.0, 10.0),
        ("2025A", 1000.0, -20.0, 50.0, 80.0, 10.0),
    ])
    assert historical_reinvestment_rate(hist, 0.21) is None


def test_projection_reinvestment_never_exceeds_cap_in_explicit_years():
    common = dict(
        revenue_growth=0.10, ebit_margin=0.28, base_revenue=8e9, tax_rate=0.21, reinvestment_rate=0.10,
        wacc_dec=0.10, g_terminal=0.025, net_cash_debt=-8e9, shares_out=1e8, staged_fade=True, base_roic=0.06,
    )
    _, uncapped, _, _, _ = _calculate_per_share_value(**common)
    value_capped, capped, _, _, _ = _calculate_per_share_value(**common, max_reinvestment_rate=0.05)
    value_uncapped = _calculate_per_share_value(**common)[0]
    for p in capped:
        assert p.projected_reinvestment_currency <= p.projected_nopat * 0.05 + 1.0
    assert uncapped[0].projected_reinvestment_currency > capped[0].projected_reinvestment_currency
    assert value_capped > value_uncapped


def test_reverse_dcf_history_cap_lowers_implied_growth_for_acquirer():
    kwargs = dict(
        ticker="ROPX", market="US", current_price=455.0, shares_outstanding=99_036_429.0,
        base_revenue=7_902.5e6, base_ebit_margin_pct=28.3, beta=0.8, total_debt=9_000e6,
        cash_and_equivalents=300e6, macro_registry=MACRO, sector="Technology",
        forecast_revenue_growth_pct=9.0, base_roic_pct=6.1,
    )
    without, flags_without = compute_institutional_reverse_dcf(**kwargs)
    with_hist, flags_with = compute_institutional_reverse_dcf(**kwargs, historical_financials=ROP_HISTORY)

    assert with_hist.intrinsic_value_today > without.intrinsic_value_today
    assert with_hist.market_implied_growth_pct < without.market_implied_growth_pct
    assert "reinvestment_capped_by_history:dcf" in flags_with
    assert "reinvestment_capped_by_history:dcf" not in flags_without
    year1 = with_hist.explicit_forecast_5y[0]
    assert year1.projected_fcf >= year1.projected_nopat * 0.99


# ---------------------------------------------------------------------------
# 2. Asset-light financials
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ticker", ["V", "MA", "PYPL", "SPGI", "MCO", "ICE", "CME", "v"])
def test_asset_light_financials_get_industrial_models(ticker):
    assert is_asset_light_financial(ticker)
    assert is_balance_sheet_business("Financial Services", ticker) is False
    assert is_dcf_excluded_sector("Financial Services", ticker) is False


@pytest.mark.parametrize("ticker", ["COF", "SYF", "AXP", "JPM", None])
def test_lenders_stay_excluded(ticker):
    assert is_balance_sheet_business("Financial Services", ticker) is True
    assert is_dcf_excluded_sector("Financial Services", ticker) is True


def test_sector_only_predicate_unchanged():
    assert is_balance_sheet_sector("Financial Services") is True
    assert is_balance_sheet_business("Technology", "V") is False
    assert is_balance_sheet_business("Real Estate", "PLD") is True


def test_piotroski_follows_the_same_predicate():
    periods = [
        FinancialAutopsyPeriod(fiscal_period_end="2025-09-30", net_income=20e9, operating_cash_flow=23e9, total_assets=95e9),
        FinancialAutopsyPeriod(fiscal_period_end="2024-09-30", net_income=19e9, operating_cash_flow=20e9, total_assets=94e9),
    ]
    assert calculate_piotroski_f_score(periods, sector="Financial Services", ticker="V").status != "not_applicable"
    assert calculate_piotroski_f_score(periods, sector="Financial Services", ticker="COF").status == "not_applicable"


def test_reverse_dcf_values_card_network_but_not_lender():
    kwargs = dict(
        market="US", current_price=430.0, shares_outstanding=1.95e9, base_revenue=40e9,
        base_ebit_margin_pct=60.0, beta=0.9, macro_registry=MACRO, sector="Financial Services",
    )
    visa, _ = compute_institutional_reverse_dcf(ticker="V", **kwargs)
    lender, lender_flags = compute_institutional_reverse_dcf(ticker="COF", **kwargs)
    assert visa.status == "available" and visa.intrinsic_value_today is not None
    assert lender.status == "not_applicable"
    assert "sector_excluded_from_dcf:reverse_dcf" in lender_flags or lender.is_eligible is False


# ---------------------------------------------------------------------------
# 3. Stance gate
# ---------------------------------------------------------------------------

def _scorecard_with_upside(upside: float):
    signals = QuantSignals(
        ticker="TST", market="US", currency="USD", company_name="Test Co", as_of_date="2026-12-19",
        evaluated_at="2026-12-19T10:00:00Z", quality_score=76.0, roic_pct=15.0, ocf_to_net_income=0.85,
        eps_revision_net_30d=40,
    )
    dcf = ReverseDCFResult(
        status="available", is_eligible=True, is_actionable=True, target_price_12m=100.0,
        upside_12m_pct=upside, market_implied_growth_pct=12.0,
    )
    tactical = TacticalSetup(
        status="available", price_stage="STAGE_2_MARKUP", current_price=172.78, atr_14=6.14,
        key_support_level=154.46, key_resistance_level=169.91, buy_zone_min=154.46, buy_zone_max=157.53,
        invalidation_stop_loss=149.855, tactical_target_price=169.91, current_rr_ratio=None,
        pullback_entry_status="at_or_above_target", is_in_buy_zone=False, breakout_trigger_price=170.524,
        breakout_target_price=184.032, breakout_stop_loss=163.770, breakout_planned_rr=2.00,
        breakout_current_rr=1.25, max_breakout_chase_price=173.594, breakout_entry_status="chased",
        breakout_entry_eligible=False,
    )
    scorecard, _, _ = compute_deterministic_scorecard(
        ticker="TST", market="US", quant_signals=signals,
        piotroski=PiotroskiFScoreBreakdown(status="available", f_score=8), dcf=dcf, tactical=tactical,
    )
    return scorecard


def test_deeply_overvalued_stage2_name_waits_instead_of_dip_buy():
    scorecard = _scorecard_with_upside(-35.0)
    assert scorecard.business_conviction_score >= 6.5
    assert scorecard.action_stance == "HOLD_WAIT"
    assert "-35.0%" in scorecard.action_stance_reason


def test_fairly_valued_stage2_name_keeps_dip_buy_plan():
    assert _scorecard_with_upside(-5.0).action_stance == "ACCUMULATE_ON_DIP"
