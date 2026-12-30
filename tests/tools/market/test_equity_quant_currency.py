"""compute_equity_quant_signals must value ADR-style names in one currency or not at all."""
import json
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import MagicMock

import pandas as pd
import pytest

from schemas.macro_schemas import MarketObservable
from schemas.micro_quant_schemas import SmartMoneyFlags
from tools.market.asset_resolver import AssetClass, ResolvedAsset
from tools.market.equity_quant_tool import compute_equity_quant_signals
from tools.market.financial_autopsy import (
    FinancialAutopsyFetchResult,
    FinancialAutopsyPeriod,
    FinancialAutopsySnapshot,
    OneOffGainItem,
)
from tools.market.fx_quote import FxQuote
from tools.market.quant_engine import PriceSeriesQuality

_PRICE = 355.06
_SHARES = 5_186_472_994
_FX_TWD_USD = Decimal("0.0302")

# TSM-like inputs as Yahoo returned them on 2026-12-19: price in USD, money in TWD.
_INFO = {
    "shortName": "Taiwan Semi ADR",
    "sector": "Technology",
    "currency": "USD",
    "financialCurrency": "TWD",
    "currentPrice": _PRICE,
    "marketCap": _PRICE * _SHARES,
    "sharesOutstanding": _SHARES,
    "trailingPE": 23.0,
    "trailingEps": 15.43,
    "forwardEps": 23.42,
    "priceToBook": 68.2,
    "bookValue": 5.2,
    "enterpriseToEbitda": 3.29,
    "returnOnEquity": 0.33,
    "profitMargins": 0.45,
    "totalRevenue": 4_944_817_553_408,
    "freeCashflow": 1_042_594_725_888,
    "operatingCashflow": 3_127_625_383_936,
    "ebitda": 3_600_238_510_080,
    "totalDebt": 1_069_741_834_240,
    "totalCash": 4_016_968_302_592,
    "operatingMargins": 0.58,
    "trailingAnnualDividendYield": 0.01,
}


def _autopsy():
    ttm = FinancialAutopsyPeriod(
        fiscal_period_end="2026-09-30 (TTM)", total_revenue=4_944_817_423_000, free_cash_flow=1_457_584_283_000,
        operating_cash_flow=2_900_000_000_000, net_income=2_300_000_000_000,
        operating_income=2_866_829_715_000, period_type="ttm", source_tier="filing_authoritative",
    )
    annual = FinancialAutopsyPeriod(
        fiscal_period_end="2025-12-31", total_revenue=3_809_054_300_000, free_cash_flow=992_378_400_000,
        total_debt=1_000_000_000_000, net_income=1_700_000_000_000, operating_income=1_900_000_000_000,
        interest_expense=10_000_000_000, tax_expense=300_000_000_000, income_before_tax=2_000_000_000_000,
        stockholders_equity=4_400_000_000_000, period_type="annual", source_tier="primary_best_effort",
    )
    snap = FinancialAutopsySnapshot(
        ticker="TSM", provider_symbol="TSM", market="US", currency="USD", unit="raw",
        retrieval_timestamp="2026-12-19T00:00:00+00:00", periods=[annual], ttm_period=ttm, current_pe=23.0,
    )
    asset = ResolvedAsset(raw_symbol="TSM", provider_symbol="TSM", asset_class=AssetClass.STOCK_US, market="US",
                          confidence="high", eligible_for_financial_autopsy=True)
    return asset, FinancialAutopsyFetchResult(asset=asset, status="success", snapshot=snap)


def _registry():
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    common = dict(asset_bucket="fixed_income", region="US", unit="%", observed_at=today, source_file="t",
                  provider="FRED", confidence="high", is_valid=True, observable_type="economic_indicator")
    return {
        "obs_dgs10": MarketObservable(observable_id="obs_dgs10", indicator="10-Year Treasury Constant Maturity Rate",
                                      value="4.20", **common),
        "obs_us_damodaran_erp": MarketObservable(observable_id="obs_us_damodaran_erp",
                                                 indicator="Equity Risk Premium", value="4.60", **common),
    }


@pytest.fixture
def patched(monkeypatch):
    asset, autopsy = _autopsy()
    good_q = PriceSeriesQuality(trading_days=250, is_valid=True)
    dates = pd.date_range(end=pd.Timestamp.now(tz="UTC"), periods=250, freq="B")
    n = len(dates)
    history = pd.DataFrame({"Close": [_PRICE] * n, "High": [_PRICE + 2] * n, "Low": [_PRICE - 2] * n,
                            "Open": [_PRICE] * n, "Volume": [5_000_000] * n}, index=dates)
    m = "tools.market.equity_analysis.inputs."
    monkeypatch.setattr(m + "resolve_asset", lambda *a, **k: asset)
    monkeypatch.setattr(m + "get_financial_autopsy", lambda *a, **k: autopsy)
    monkeypatch.setattr("tools.market.company_data.yahoo_source.read_info", lambda *a, **k: dict(_INFO))
    monkeypatch.setattr(m + "_get_price_history", lambda *a, **k: history)
    monkeypatch.setattr(m + "compute_beta", lambda *a, **k: (1.2, good_q))
    monkeypatch.setattr(m + "compute_volatility", lambda *a, **k: (30.0, good_q))
    monkeypatch.setattr(m + "compute_mdd", lambda *a, **k: (-35.0, good_q))
    monkeypatch.setattr(m + "compute_technical_indicators",
                        lambda *a, **k: ({"rsi_14": 55.0, "macd_signal": "bullish"}, good_q))
    monkeypatch.setattr(m + "fetch_peer_metrics", lambda *a, **k: [])
    monkeypatch.setattr(m + "compute_price_percentile", lambda *a, **k: (None, None, good_q))
    monkeypatch.setattr(m + "fetch_earnings_revision_data", lambda *a, **k: (None, None))
    monkeypatch.setattr(m + "load_latest_macro_observables", _registry)
    monkeypatch.setattr(m + "compute_smart_money_flags", lambda *a, **k: (SmartMoneyFlags(), []))
    monkeypatch.setattr(m + "compute_canonical_insider_conviction", lambda *a, **k: (None, []))
    monkeypatch.setattr(m + "compute_tactical_setup", lambda *a, **k: (None, []))
    monkeypatch.setattr(m + "compute_pit_multiple_bands", MagicMock(side_effect=RuntimeError("skip")))
    monkeypatch.setattr(m + "load_latest_macro_regime_context", lambda: None)
    monkeypatch.setattr("tools.market.equity_analysis.inputs.extract_verified_earnings_guidance", lambda *a, **k: (None, []))
    term = MagicMock()
    term.get_nasdaq_consensus.return_value = None
    monkeypatch.setattr("tools.market.terminal_v2.bootstrap.get_terminal_data_service", lambda *a, **k: term)
    monkeypatch.setattr(
        "tools.market.evidence_manifest_builder.build_analysis_evidence_snapshot", lambda *a, **k: None
    )
    return monkeypatch


def _run():
    return json.loads(compute_equity_quant_signals.invoke({"ticker": "TSM", "market": "US"}))


def test_adr_fundamentals_are_converted_before_valuation(patched):
    patched.setattr(
        "tools.market.fundamentals_currency.fetch_fx_close",
        lambda a, b: FxQuote(a, b, _FX_TWD_USD, "2026-12-18", f"{a}{b}=X"),
    )
    d = _run()
    assert "error_code" not in d, d
    # TTM FCF 1.4576T TWD * 0.0302 / 1.8415T USD market cap ≈ 2.39 %, not 79 %.
    assert d["fcf_yield_pct"] == pytest.approx(2.39, abs=0.02)
    assert "currency_converted:fundamentals" in d["data_quality_flags"]
    assert d["metric_basis"]["currency_basis"] == "converted"
    assert d["metric_basis"]["statement_currency"] == "TWD"
    base = d["dcf_result"]["scenarios"]["base"]
    assert base["target_price"] < 1000.0
    rdcf = d["reverse_dcf_result"]
    assert rdcf["target_price_12m"] is None or rdcf["target_price_12m"] < 1000.0


def test_missing_fx_blocks_price_based_valuation_but_keeps_pe(patched):
    patched.setattr("tools.market.fundamentals_currency.fetch_fx_close", lambda a, b: None)
    d = _run()
    assert "error_code" not in d, d
    flags = d["data_quality_flags"]
    assert "currency_mismatch_fx_unavailable:fundamentals" in flags
    assert "currency_basis_unusable:dcf" in flags
    assert d["fcf_yield_pct"] is None
    assert d["roic_pct"] is None
    assert d["dcf_result"] is None
    assert d["reverse_dcf_result"]["status"] == "unavailable"
    assert d["reverse_dcf_result"]["target_price_12m"] is None
    assert d["value_score"] is not None  # P/E is currency-consistent


def test_a_company_without_accounts_still_gets_its_newest_quarter(patched):
    asset, _ = _autopsy()
    m = "tools.market.equity_analysis.inputs."
    patched.setattr(m + "get_financial_autopsy", lambda *a, **k: FinancialAutopsyFetchResult(asset=asset, status="unavailable", snapshot=None))
    patched.setattr("tools.market.company_data.yahoo_source.read_info", lambda *a, **k: {**_INFO, "mostRecentQuarter": 1790726400, "revenueGrowth": 0.68})
    signals = json.loads(compute_equity_quant_signals.invoke({"ticker": "TSM", "market": "US"}))
    assert signals["recent_revenue_growth_yoy_pct"] == 68.0
    assert signals["revenue_growth_yoy_pct"] is None


def _with_accounts(patched, year, trailing):
    asset, answer = _autopsy()
    snapshot = answer.snapshot
    changed = snapshot.model_copy(update={
        "statement_currency": "TWD",
        "periods": [snapshot.periods[0].model_copy(update=year)], "ttm_period": snapshot.ttm_period.model_copy(update=trailing),
    })
    patched.setattr("tools.market.equity_analysis.inputs.get_financial_autopsy", lambda *a, **k: answer.model_copy(update={"snapshot": changed}))
    patched.setattr(
        "tools.market.fundamentals_currency.fetch_fx_close", lambda a, b: FxQuote(a, b, _FX_TWD_USD, "2026-12-18", f"{a}{b}=X"),
    )
    return _run()


def test_every_lease_counts_as_invested_capital(patched):
    cash = {"cash_and_equivalents": 400_000_000_000}
    without = _with_accounts(patched, cash, {})["roic_pct"]
    # Capital: 1.0 + 4.4 - 0.4 = 5 trillion, and 6 trillion with the leases
    assert _with_accounts(patched, {**cash, "total_debt_with_leases": 2_000_000_000_000}, {})["roic_pct"] == pytest.approx(without * 5 / 6, abs=0.01)


def test_the_margin_without_special_items_stands_next_to_the_filed_one(patched):
    assert _with_accounts(patched, {}, {})["operating_margin_before_special_items"] is None
    d = _with_accounts(patched, {}, {"operating_income_is_filed": True, "operating_income_before_special_items": 3_000_000_000_000})
    assert d["gaap_operating_margin"]["value_pct"] == 57.98
    assert d["gaap_operating_margin"]["source_provenance"] == "Yahoo Finance, as filed"
    assert d["operating_margin_before_special_items"]["value_pct"] == 60.67


def test_a_dividend_in_the_currency_of_the_accounts_does_not_eat_the_target(patched):
    # 30 a year in the accounts' currency is under 1 in the currency of the price
    paid = {**_INFO, "trailingAnnualDividendRate": 30.0, "trailingAnnualDividendYield": 30.0 / _PRICE}
    patched.setattr("tools.market.company_data.yahoo_source.read_info", lambda *a, **k: dict(paid))
    signals = _with_accounts(patched, {}, {})
    target, value = (signals["reverse_dcf_result"][key] for key in ("target_price_12m", "intrinsic_value_today"))
    assert target > value and (signals["dividend_yield_pct"] or 0) < 1


def test_a_lender_filed_as_technology_is_not_valued_on_its_cash_flow(patched):
    lender = {"interest_expense": 900_000_000_000, "current_assets": 9_000_000_000_000}
    signals = _with_accounts(patched, lender, {"interest_expense": 1_200_000_000_000})
    value = signals["reverse_dcf_result"]
    assert value["status"] == "not_applicable"
    assert value["intrinsic_value_today"] is None and signals["dcf_result"] is None and signals["ev_ebitda"] is None
    assert signals["peer_sector"] == "Financial Services" and signals["piotroski_breakdown"]["status"] == "not_applicable"
    assert "lends_like_a_bank:36240:32306" in signals["data_quality_flags"]


def test_a_one_off_gain_does_not_carry_on_in_the_value(patched):
    whole = _with_accounts(patched, {}, {})
    asset, answer = _autopsy()
    half = OneOffGainItem(
        reported=1_433_414_857_500, taken_out=1_433_414_857_500, period_end="2026-09-30", filed_on="2026-11-01", report="a report",
    )
    snapshot = answer.snapshot.model_copy(update={"statement_currency": "TWD", "one_off_gain": half})
    patched.setattr("tools.market.equity_analysis.inputs.get_financial_autopsy", lambda *a, **k: answer.model_copy(update={"snapshot": snapshot}))
    signals = _run()
    assert signals["gaap_operating_margin"] == whole["gaap_operating_margin"]
    assert signals["operating_margin_without_one_off_gain"]["value_pct"] == pytest.approx(whole["gaap_operating_margin"]["value_pct"] / 2, abs=0.01)
    assert signals["reverse_dcf_result"]["intrinsic_value_today"] < whole["reverse_dcf_result"]["intrinsic_value_today"]
    assert any(flag.startswith("one_off_gain_left_out:2026-09-30:") for flag in signals["data_quality_flags"])
    assert whole["operating_margin_without_one_off_gain"] is None


def test_a_peak_margin_goes_back_to_the_middle_and_the_other_value_stays_beside(patched):
    before = _with_accounts(patched, {}, {})["reverse_dcf_result"]
    patched.setattr("tools.market.equity_quant_tool.cycle_margin", lambda *a, **k: Decimal(20))
    signals = _with_accounts(patched, {}, {})
    after = signals["reverse_dcf_result"]
    assert after["intrinsic_value_today"] < before["intrinsic_value_today"] == after["intrinsic_value_at_peak_margin"]
    assert (after["company_archetype"], after["normalized_mid_cycle_ebit_margin_pct"]) == ("cyclical", 20)
    assert "cyclical_peak_margin_normalized:dcf" in signals["data_quality_flags"]
    assert [f["threshold_value"] for f in signals["thesis_falsifiers"] if "MARGIN" in f["falsifier_id"]] == [17.5]
