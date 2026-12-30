"""Regression tests for the 2026-12 equity data audit (independent recomputation vs tool output)."""
from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from core.opportunity_finder.evaluator import _own_valuation
from schemas.macro_schemas import MarketObservable
from schemas.micro_quant_schemas import QuantSignals
from tools.market.dcf_valuation import _th_risk_free_observable, compute_dcf_valuation
from tools.market.equity_rules_engine import compute_deterministic_scorecard
from tools.market.financial_autopsy import _as_period, _build_rolling_ttm_period
from tools.market.peer_valuation import compute_peer_relative_score
from tools.market.quant_engine import compute_mdd
from tools.market.sec_form4_pipeline import parse_form4_xml

_TODAY = datetime.now(timezone.utc).date().isoformat()  # the DCF freshness check runs in UTC


def _obs(obs_id, value, indicator="x"):
    return MarketObservable(
        observable_id=obs_id, asset_bucket="equities", region="US", indicator=indicator, value=str(value),
        unit="%", observed_at=_TODAY, source_file="t", is_valid=True, metadata={}, calculation_method="",
    )


# ---------------------------------------------------------------- Opportunity Finder upside source
def test_finder_keeps_a_genuine_zero_upside():
    quant = {
        "reverse_dcf_result": {"upside_12m_pct": 0.0, "target_price_12m": 100.0},
        "dcf_result": {"scenarios": {"base": {"upside_pct": 25.0, "target_price": 125.0}}},
    }
    assert _own_valuation(quant)[:2] == (0, 100)


# ---------------------------------------------------------------- MDD on adjusted prices
def test_mdd_ignores_dividend_drops_in_raw_close():
    idx = pd.bdate_range("2024-01-01", periods=300)
    raw = np.full(300, 100.0)
    raw[150:] = 90.0  # ex-dividend gap in the raw close
    adj = np.full(300, 90.0)  # total-return series: flat
    df = pd.DataFrame({"Close": raw, "Adj Close": adj, "Volume": 1e6}, index=idx)
    with patch("tools.market.quant_engine._get_price_history", return_value=df):
        mdd, _ = compute_mdd("XYZ")
    assert mdd == 0.0


# ---------------------------------------------------------------- TTM needs four quarters
def _quarters(values_by_row):
    cols = pd.to_datetime(["2026-09-30", "2026-06-30", "2026-03-31", "2025-12-31"])
    return pd.DataFrame({c: {k: v[i] for k, v in values_by_row.items()} for i, c in enumerate(cols)})


def test_ttm_metric_missing_a_quarter_is_none_and_payout_is_trailing():
    fin = _quarters({"Total Revenue": [100.0] * 4, "Net Income": [10.0] * 4,
                     "Operating Income": [15.0, 15.0, 15.0, np.nan]})
    cf = _quarters({"Operating Cash Flow": [12.0] * 4, "Free Cash Flow": [8.0] * 4,
                    "Cash Dividends Paid": [-5.0] * 4})
    ttm = _as_period(_build_rolling_ttm_period(fin, cf))
    assert ttm.operating_income is None  # 3 of 4 quarters would understate TTM by 25 %
    assert ttm.net_income == 40.0
    assert ttm.payout_ratio_pct == 50.0  # 20 / 40
    assert ttm.dividends_paid == -20.0


# ---------------------------------------------------------------- Peer P/E median
def test_peer_comparison_uses_median_not_mean():
    peers = [{"pe": 10}, {"pe": 12}, {"pe": 200}]  # one depressed-earnings outlier
    _, gap, count, _ = compute_peer_relative_score(12.0, peers)
    assert count == 3 and gap == 0.0  # median 12, mean would be 74


# ---------------------------------------------------------------- Form 4 missing code
_FORM4 = """<ownershipDocument><issuer><issuerCik>1</issuerCik><issuerTradingSymbol>XYZ</issuerTradingSymbol></issuer>
<reportingOwner><reportingOwnerId><rptOwnerName>A</rptOwnerName></reportingOwnerId></reportingOwner>
<nonDerivativeTable><nonDerivativeTransaction><securityTitle><value>Common</value></securityTitle>
<transactionDate><value>2026-12-01</value></transactionDate>
<transactionAmounts><transactionShares><value>100</value></transactionShares>
<transactionPricePerShare><value>10</value></transactionPricePerShare>
<transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode></transactionAmounts>
</nonDerivativeTransaction></nonDerivativeTable></ownershipDocument>"""


def test_form4_without_transaction_code_is_not_a_purchase():
    tx = parse_form4_xml(_FORM4, "0001")["transactions"][0]
    assert tx["transaction_code"] == ""
    assert tx["transaction_type"] == "UNKNOWN"
    assert tx["normalized_weight"] == 0.0


# ---------------------------------------------------------------- Generic DCF verdict band
def test_generic_dcf_verdict_uses_15pct_upside_band():
    reg = {"obs_us_dgs10": _obs("obs_us_dgs10", 4.25, "10-Year Treasury Yield"), "obs_capm_erp": _obs("obs_capm_erp", 4.62)}
    res, _ = compute_dcf_valuation(
        ticker="X", market="US", current_price=100.0, beta=1.0, fcf_per_share=5.0, market_cap=1e10,
        total_debt=0.0, interest_expense=None, tax_rate=0.21, fcf_cagr_3y=None, macro_registry=reg,
        ebit=8e8, consensus_revenue_growth_pct=5.0,
    )
    up = res.scenarios["base"].upside_pct
    expected = "undervalued" if up > 15 else ("overvalued" if up < -15 else "fairly_valued")
    assert res.valuation_verdict == expected


# ---------------------------------------------------------------- Thai risk-free key
def test_thai_risk_free_reads_published_key_first():
    new, old = _obs("obs_th_gov_yield_10y", 2.1), _obs("obs_th_10y_yield", 9.9)
    assert _th_risk_free_observable({"obs_th_gov_yield_10y": new, "obs_th_10y_yield": old}) is new
    assert _th_risk_free_observable({"obs_th_10y_yield": old}) is old
    assert _th_risk_free_observable({}) is None


# ---------------------------------------------------------------- Scorecard: no neutral 50 for missing data
def _signals(**over):
    base = dict(ticker="X", market="US", value_score=60.0, evaluated_at="2026-12-19T00:00:00Z", data_quality_flags=[])
    base.update(over)
    return QuantSignals(**base)


def test_missing_expectations_pillar_is_excluded_not_scored_50():
    sc, _, _ = compute_deterministic_scorecard(
        ticker="X", market="US", quant_signals=_signals(quality_score=90.0, roic_pct=25.0),
    )
    assert sc.guidance_expectation_score is None
    assert sc.fundamental_quality_score == pytest.approx(92.5)
    # fundamental only: 92.5 / 10, not (92.5*0.55 + 50*0.45) / 10 = 7.3
    assert sc.business_conviction_score == 9.2
    assert "expectations_pillar_unavailable:scorecard" in sc.data_quality_flags
    assert sc.reweighting_metadata["excluded_pillars"] == ["expectations"]


def test_no_fundamental_and_no_expectations_is_insufficient_data():
    sc, _, _ = compute_deterministic_scorecard(ticker="X", market="US", quant_signals=_signals())
    assert sc.business_conviction_score is None
    assert sc.action_stance == "INSUFFICIENT_DATA"


# ---------------------------------------------------------------- Minority interest & sector exclusion
def _generic(**over):
    reg = {"obs_us_dgs10": _obs("obs_us_dgs10", 4.25, "10-Year Treasury Yield"), "obs_capm_erp": _obs("obs_capm_erp", 4.62)}
    kw = dict(ticker="X", market="US", current_price=100.0, beta=1.0, fcf_per_share=5.0, market_cap=1e10,
              total_debt=0.0, interest_expense=None, tax_rate=0.21, fcf_cagr_3y=None, macro_registry=reg,
              ebit=8e8, consensus_revenue_growth_pct=5.0)
    kw.update(over)
    return compute_dcf_valuation(**kw)


def test_minority_interest_is_deducted_per_share():
    base, _ = _generic()
    with_mi, flags = _generic(minority_interest=2e9)  # 100m shares -> 20 per share
    assert "minority_interest_deducted:dcf" in flags
    assert base.scenarios["base"].target_price - with_mi.scenarios["base"].target_price == pytest.approx(20.0, abs=0.02)


@pytest.mark.parametrize("sector", ["Financial Services", "Real Estate"])
def test_generic_dcf_skips_lenders_and_reits(sector):
    res, flags = _generic(sector=sector)
    assert res is None and "sector_excluded_from_dcf:dcf" in flags
