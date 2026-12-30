"""Regression tests for the second equity audit (scores, technicals, consensus, sector KPIs)."""
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from schemas.macro_schemas import MarketObservable
from schemas.micro_quant_schemas import QuantSignals
from tools.market.consensus_engine import probe_consensus_runtime
from tools.market.dcf_valuation import compute_dcf_valuation, compute_sector_alternative_valuation
from tools.market.equity_rules_engine import compute_deterministic_scorecard
from tools.market.equity_quant_tool import _newest_quarter_growth
from tools.market.financial_autopsy import FinancialAutopsyPeriod, PiotroskiFScoreBreakdown
from tools.market.quant_engine import compute_technical_indicators
from tools.market.quant_scoring import compute_momentum_score, compute_value_score
from tools.market.sector_kpi_engine import compute_sector_kpis
from tools.market.technical import compute_tactical_setup

_TODAY = datetime.now(timezone.utc).date().isoformat()  # the DCF freshness check runs in UTC


def _obs(obs_id, value, indicator="x"):
    return MarketObservable(
        observable_id=obs_id, asset_bucket="equities", region="US", indicator=indicator, value=str(value),
        unit="%", observed_at=_TODAY, source_file="t", is_valid=True, metadata={}, calculation_method="",
    )


def _prices(n=260, seed=7, drift=0.0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.015, n)))
    idx = pd.bdate_range("2025-01-01", periods=n)
    return pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
                         "Adj Close": close, "Volume": 1e6}, index=idx)


# ---------------------------------------------------------------- consensus coverage
def test_analyst_count_is_coverage_not_revision_activity():
    revisions = pd.DataFrame({"upLast30days": [3], "downLast30days": [2]}, index=["0y"])
    trend = pd.DataFrame({"current": [10.0], "30daysAgo": [10.0]}, index=["0y"])
    earnings = pd.DataFrame({"numberOfAnalysts": [54]}, index=["0y"])
    tk = SimpleNamespace(eps_revisions=revisions, eps_trend=trend, growth_estimates=None,
                         revenue_estimate=None, earnings_estimate=earnings)
    data, _ = probe_consensus_runtime("MSFT", ticker_obj=tk, revisions=revisions, trend=trend)
    assert data["analyst_count"] == 54 and data["coverage_level"] == "high"
    assert data["revisions_0y"]["net_30d"] == 1


def test_missing_revision_counts_stay_unknown():
    revisions = pd.DataFrame({"upLast30days": [np.nan], "downLast30days": [np.nan]}, index=["0y"])
    tk = SimpleNamespace(eps_revisions=revisions, eps_trend=None, growth_estimates=None,
                         revenue_estimate=None, earnings_estimate=None)
    data, _ = probe_consensus_runtime("X", ticker_obj=tk, revisions=revisions, trend=pd.DataFrame())
    assert data["revisions_0y"] is None


# ---------------------------------------------------------------- scorecard analyst sub-score
def _signals(**over):
    base = dict(ticker="X", market="US", quality_score=80.0, value_score=60.0,
                evaluated_at="2026-12-19T00:00:00Z", data_quality_flags=[])
    base.update(over)
    return QuantSignals(**base)


@pytest.mark.parametrize("over, expected", [
    ({"eps_estimate_change_30d_pct": 2.0, "eps_revision_net_30d": -3}, 70.0),  # drift wins over counts
    ({"eps_estimate_change_30d_pct": -8.0}, 0.0),
    ({"eps_revision_net_30d": 0}, 50.0),  # no revisions is neutral, not positive
    ({"eps_revision_net_30d": 1}, 65.0),
])
def test_analyst_expectation_score(over, expected):
    sc, _, _ = compute_deterministic_scorecard(ticker="X", market="US", quant_signals=_signals(**over))
    assert sc.analyst_expectations_score == expected


def test_partial_piotroski_is_scaled_by_available_criteria():
    pio = PiotroskiFScoreBreakdown(
        status="partial", is_eligible=True, f_score=6,
        roa_positive=True, cfo_positive=True, delta_roa_positive=True,
        accrual_quality=True, delta_leverage_improved=True, delta_liquidity_improved=True,
        no_share_dilution=None, delta_gross_margin_improved=None, delta_asset_turnover_improved=None,
    )
    sc, _, _ = compute_deterministic_scorecard(
        ticker="X", market="US", quant_signals=_signals(quality_score=None), piotroski=pio,
    )
    assert sc.fundamental_quality_score == 100.0  # 6 of 6, not 6 of 9 = 66.7


# ---------------------------------------------------------------- Wilder RSI / ATR
def test_rsi_uses_wilder_smoothing():
    df = _prices()
    with patch("tools.market.quant_engine._get_price_history", return_value=df):
        tech, _ = compute_technical_indicators("X")
    d = df["Close"].diff()
    ag = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    al = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    assert tech["rsi_14"] == pytest.approx(float((100 - 100 / (1 + ag / al)).iloc[-1]), abs=0.01)


def test_tactical_atr_uses_wilder_smoothing():
    df = _prices()
    tac, _ = compute_tactical_setup("X", price_history_df=df)
    prev = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(), (df["Low"] - prev).abs()], axis=1).max(axis=1)
    assert tac.atr_14 == pytest.approx(float(tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().iloc[-1]), abs=0.01)


def test_ma_state_label_scores_like_legacy_cross_names():
    assert compute_momentum_score(50.0, "bullish", "ma50_above_ma200") == compute_momentum_score(50.0, "bullish", "golden_cross")
    assert compute_momentum_score(50.0, "bullish", "ma50_below_ma200") == compute_momentum_score(50.0, "bullish", "death_cross")


# ---------------------------------------------------------------- Thai valuation
def test_thai_value_bands_are_scaled_to_the_local_market():
    us, _ = compute_value_score(13.0)
    th, _ = compute_value_score(13.0, market="TH")
    assert us == 90.0  # (40-13)/(40-10)
    assert th == pytest.approx(66.7, abs=0.1)  # (26-13)/(26-6.5)
    # Bank and energy bands are already value-sector bands: not scaled again for Thailand.
    assert compute_value_score(12.0, 1.05, sector="Financial Services", market="TH") == compute_value_score(
        12.0, 1.05, sector="Financial Services"
    )


def test_thai_alternative_valuation_is_switched_off():
    out = compute_sector_alternative_valuation(
        sector="Financial Services", current_price=150.0, market="TH", roe_pct=9.5, book_value_per_share=330.0, beta=0.5,
    )
    assert out[:5] == (None, None, None, None, None)
    assert out[5] == ["th_alt_valuation_disabled:dcf"]


# ---------------------------------------------------------------- generic DCF exit multiple
def _generic(**over):
    reg = {"obs_us_dgs10": _obs("obs_us_dgs10", 4.25, "10-Year Treasury Yield"), "obs_capm_erp": _obs("obs_capm_erp", 4.62)}
    kw = dict(ticker="X", market="US", current_price=100.0, beta=1.0, fcf_per_share=5.0, market_cap=1e10,
              total_debt=0.0, interest_expense=None, tax_rate=0.21, fcf_cagr_3y=None, macro_registry=reg,
              ebit=8e8, consensus_revenue_growth_pct=5.0)
    kw.update(over)
    return compute_dcf_valuation(**kw)


def test_exit_multiple_needs_statement_ebitda():
    res, flags = _generic()
    assert "exit_multiple_unavailable:dcf" in flags
    assert res.implied_exit_ebitda_multiple is None and res.terminal_ebitda is None
    res2, flags2 = _generic(depreciation=2e8)
    assert "exit_multiple_unavailable:dcf" not in flags2
    assert res2.terminal_ebitda > 1000  # (8e8 + 2e8) grown 5 years, in millions
    assert res2.implied_exit_ebitda_multiple is not None


# ---------------------------------------------------------------- sector KPI: retail DIO
def test_retail_days_inventory_uses_balance_sheet_inventory():
    p = FinancialAutopsyPeriod(fiscal_period_end="2025-12-31", total_revenue=1000.0, gross_profit=400.0,
                               inventory=60.0, period_type="annual")
    summary = compute_sector_kpis("Consumer Cyclical", [p], industry="Specialty Retail")
    dio = next(k for k in summary.kpis if k.name.startswith("Days Inventory"))
    assert dio.value == pytest.approx(36.5)  # 60 / 600 * 365


# ================================================================ round 3: small fixes
from datetime import datetime as _dt
from zoneinfo import ZoneInfo

from core.equity_analytics.sector_policy import is_balance_sheet_sector
from tools.market.dcf_valuation import TV_DISCOUNT_YEARS, is_dcf_excluded_sector
from core.company_data.four_quarters import growth_of_the_newest
from tools.market.company_data.accounts_tables import INCOME, table_of
from tools.market.financial_autopsy import calculate_piotroski_f_score
from tools.market.quant_scoring import _rsi_momentum_score
from tools.market.technical import _last_bar_is_unclosed


def test_gordon_terminal_value_is_discounted_mid_year():
    assert TV_DISCOUNT_YEARS == 4.5
    res, _ = _generic(depreciation=2e8)
    base = res.scenarios["base"]
    assert base.target_price > 0


@pytest.mark.parametrize("rsi, expected", [(25, 0.0), (42.5, 50.0), (60, 100.0), (72.5, 75.0), (90, 50.0)])
def test_rsi_momentum_peaks_before_overbought(rsi, expected):
    assert _rsi_momentum_score(rsi) == pytest.approx(expected)


def _quarters(values, ni=None):
    cols = pd.to_datetime(["2026-09-30", "2026-06-30", "2026-03-31", "2025-12-31",
                           "2025-09-30", "2025-06-30", "2025-03-31"])
    data = {c: [v, (ni or values)[i]] for i, (c, v) in enumerate(zip(cols, values))}
    return pd.DataFrame(data, index=["Total Revenue", "Net Income"])


def test_trailing_quarters_growth_matches_same_quarters_a_year_earlier():
    q = _quarters([130, 120, 110, 100, 100, 100, 100])  # 3 matched pairs
    g = growth_of_the_newest(table_of(q, INCOME))
    assert g["quarters"] == 3
    assert g["revenue_growth_yoy_pct"] == pytest.approx(20.0)  # 360 vs 300


def test_trailing_quarters_growth_skips_blank_older_quarters():
    q = _quarters([110, 100, 100, 100, 100, np.nan, np.nan])  # Yahoo-style blanks -> 1 pair
    g = growth_of_the_newest(table_of(q, INCOME))
    assert g["quarters"] == 1 and g["revenue_growth_yoy_pct"] == pytest.approx(10.0)


def test_growth_of_the_newest_quarter_when_the_accounts_are_behind():
    accounts = {"revenue_growth_yoy_pct": 5.0, "net_income_growth_yoy_pct": 190.0, "quarters": 1, "period_end": "2026-06-30"}
    summary = {"mostRecentQuarter": 1790726400, "revenueGrowth": -0.044, "earningsQuarterlyGrowth": -0.137}  # 2026-09-30
    newest = _newest_quarter_growth(summary, accounts)
    assert (newest["revenue_growth_yoy_pct"], newest["net_income_growth_yoy_pct"], newest["period_end"]) == (-4.4, -13.7, "2026-09-30")
    assert _newest_quarter_growth(summary, None) == newest
    up_to_date = {**accounts, "period_end": "2026-09-30"}
    assert _newest_quarter_growth(summary, up_to_date) == up_to_date
    assert _newest_quarter_growth({}, accounts) == accounts


def test_piotroski_leverage_compares_like_for_like_debt():
    t0 = FinancialAutopsyPeriod(fiscal_period_end="2025-12-31", long_term_debt=None, total_debt=500.0, total_assets=1000.0)
    t1 = FinancialAutopsyPeriod(fiscal_period_end="2024-12-31", long_term_debt=300.0, total_debt=600.0, total_assets=1000.0)
    p = calculate_piotroski_f_score([t0, t1], sector="Industrials")
    # Total debt in both years: 0.50 vs 0.60 -> improved (mixing LTD 0.30 with total 0.50 said worse).
    assert p.delta_leverage_improved is True


@pytest.mark.parametrize("sector, excluded", [
    ("Banks - Regional", True), ("Financial Services", True), ("Real Estate", True),
    ("Insurance - Life", True), ("Industrials", False), (None, False),
])
def test_one_sector_predicate_for_dcf_and_piotroski(sector, excluded):
    assert is_balance_sheet_sector(sector) is excluded
    assert is_dcf_excluded_sector(sector) is excluded
    p = calculate_piotroski_f_score([FinancialAutopsyPeriod(fiscal_period_end="2025-12-31")] * 2, sector=sector)
    assert (p.status == "not_applicable") is excluded


def test_unclosed_session_bar_detection():
    ny = ZoneInfo("America/New_York")
    midday = _dt(2026, 12, 18, 12, 0, tzinfo=ny)
    after_close = _dt(2026, 12, 18, 17, 0, tzinfo=ny)
    assert _last_bar_is_unclosed(pd.Timestamp("2026-12-18"), "US", now=midday) is True
    assert _last_bar_is_unclosed(pd.Timestamp("2026-12-18"), "US", now=after_close) is False
    assert _last_bar_is_unclosed(pd.Timestamp("2026-12-17"), "US", now=midday) is False
