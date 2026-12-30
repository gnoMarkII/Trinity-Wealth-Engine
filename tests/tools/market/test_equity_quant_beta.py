"""compute_equity_quant_signals picks a bottom-up beta only when the regression beta is noise."""
import json

import pytest

from tools.market.equity_quant_tool import compute_equity_quant_signals
from tools.market.quant_engine import PriceSeriesQuality
from tests.tools.market.test_equity_quant_currency import _INFO, patched  # noqa: F401  (fixture)

_M = "tools.market.equity_analysis.inputs."


def _usd_telecom_info():
    info = dict(_INFO)
    info.update({"shortName": "Telco", "sector": "Communication Services", "industry": "Telecom Services",
                 "currency": "USD", "financialCurrency": "USD"})
    return info


def _run(patched, beta, corr):
    patched.setattr("tools.market.company_data.yahoo_source.read_info", lambda *a, **k: _usd_telecom_info())
    patched.setattr(_M + "compute_beta",
                    lambda *a, **k: (beta, PriceSeriesQuality(trading_days=500, is_valid=True, correlation=corr)))
    patched.setattr("tools.market.fundamentals_currency.fetch_fx_close", lambda a, b: None)
    return json.loads(compute_equity_quant_signals.invoke({"ticker": "TSM", "market": "US"}))


def test_near_zero_correlation_switches_to_bottom_up(patched):
    d = _run(patched, beta=-0.02, corr=-0.01)
    flags = d["data_quality_flags"]
    assert "beta_low_correlation:beta" in flags and "bottom_up_beta:dcf" in flags
    assert "blume_adjusted_beta:dcf" not in flags
    mb = d["metric_basis"]
    assert mb["beta_source"] == "bottom_up_industry"
    assert mb["beta_industry"] == "Telecom. Services"
    bu = float(mb["cost_of_equity_beta"])
    rf = d["dcf_result"]["risk_free_rate_pct"]
    assert d["dcf_result"]["cost_of_equity_pct"] == pytest.approx(rf + bu * d["dcf_result"]["erp_pct"], abs=0.01)
    assert d["beta"] == -0.02  # the reported raw beta is untouched


def test_informative_regression_beta_keeps_blume(patched):
    d = _run(patched, beta=1.1, corr=0.62)
    flags = d["data_quality_flags"]
    assert "bottom_up_beta:dcf" not in flags and "blume_adjusted_beta:dcf" in flags
    assert d["metric_basis"]["beta_source"] == "blume_regression"


def test_bank_drops_fcf_ocf_and_roic_metrics(patched):
    info = _usd_telecom_info()
    info.update({"sector": "Financial Services", "industry": "Banks - Diversified"})
    patched.setattr("tools.market.company_data.yahoo_source.read_info", lambda *a, **k: info)
    patched.setattr(_M + "compute_beta",
                    lambda *a, **k: (1.1, PriceSeriesQuality(trading_days=500, is_valid=True, correlation=0.6)))
    patched.setattr("tools.market.fundamentals_currency.fetch_fx_close", lambda a, b: None)
    d = json.loads(compute_equity_quant_signals.invoke({"ticker": "TSM", "market": "US"}))
    assert "fcf_metrics_not_applicable:financials" in d["data_quality_flags"]
    for key in ("fcf_yield_pct", "fcf_margin_pct", "ocf_to_net_income", "roic_pct", "fcf_quality_score"):
        assert d[key] is None, key


def test_thai_non_financial_dcf_is_switched_off(patched):
    info = _usd_telecom_info()
    info.update({"currency": "THB", "financialCurrency": "THB", "sector": "Consumer Defensive"})
    patched.setattr("tools.market.company_data.yahoo_source.read_info", lambda *a, **k: info)
    patched.setattr(_M + "compute_beta",
                    lambda *a, **k: (0.8, PriceSeriesQuality(trading_days=500, is_valid=True, correlation=0.5)))
    patched.setattr("tools.market.fundamentals_currency.fetch_fx_close", lambda a, b: None)
    d = json.loads(compute_equity_quant_signals.invoke({"ticker": "CPALL", "market": "TH"}))
    assert "th_dcf_disabled:dcf" in d["data_quality_flags"]
    assert d["dcf_result"] is None
    assert d["reverse_dcf_result"]["exclusion_reason"] == "th_dcf_disabled"
    assert d["deterministic_scorecard"]["valuation_margin_score"] == d["value_score"]
