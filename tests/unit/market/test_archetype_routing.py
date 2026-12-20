"""Stage C: archetype classification and archetype-specific reinvestment (2026-12-19).

Inputs below are the real reported margins / growth from the 27-name valuation harness.
"""
import json
from pathlib import Path
from typing import List, Optional

import pytest

from core.equity_analytics.sector_policy import is_managed_care
from schemas.macro_schemas import MarketObservable
from schemas.micro_quant_schemas import HistoricalFinancialItem
from tools.market.dcf_valuation import (
    classify_company_archetype_and_normalization,
    compute_institutional_reverse_dcf,
)
from tools.market.valuation_harness import replay_capture


def _hist(margins: List[float], growths: List[Optional[float]]) -> List[HistoricalFinancialItem]:
    return [
        HistoricalFinancialItem(
            fiscal_year=f"{2023 + i}A", revenue=1000.0, ebit=m * 10.0, ebit_margin_pct=m, revenue_growth_pct=g,
        )
        for i, (m, g) in enumerate(zip(margins, growths))
    ]


CASES = {
    # ticker: (sector, current margin, forecast growth, history margins, history growth)
    "NFLX": ("Communication Services", 31.3, 13.21, [20.62, 26.71, 29.49], [None, 15.7, 15.8]),
    "LLY": ("Healthcare", 51.25, 30.73, [30.26, 37.83, 45.56], [None, 32.0, 44.7]),
    "XOM": ("Energy", 12.44, -2.67, [13.28, 11.69, 10.48], [None, 1.4, -4.5]),
    "ROP": ("Technology", 28.05, 9.28, [28.25, 28.37, 28.29], [None, 13.9, 12.3]),
    "AAPL": ("Technology", 33.01, 11.57, [31.51, 31.97, 33.01], [None, 6.4, 15.1]),
    "MSFT": ("Technology", 47.1, 19.28, [44.64, 45.62, 46.78], [None, 14.9, 17.8]),
    "NVDA": ("Technology", 65.21, 45.0, [54.12, 62.42, 60.38], [None, 114.2, 65.5]),
    "KO": ("Consumer Defensive", 32.11, -0.71, [28.63, 29.8, 31.1], [None, 2.9, 1.9]),
    "INTC": ("Technology", 10.06, 5.77, [0.06, -8.87, -0.04], [None, -2.1, -0.5]),
}

EXPECTED = {
    "NFLX": "high_growth_tech",   # steady margin expansion is not a cycle
    "LLY": "high_growth_tech",
    "XOM": "cyclical",            # sector rule unchanged
    "ROP": "general",             # tech sector alone is not growth (9 % forecast)
    "AAPL": "general",
    "MSFT": "high_growth_tech",
    "NVDA": "high_growth_tech",
    "KO": "mature_cash_cow",      # slightly negative consensus growth is still mature
    "INTC": "turnaround",
}


@pytest.mark.parametrize("ticker", sorted(CASES))
def test_archetype_classification(ticker):
    sector, margin, growth, hm, hg = CASES[ticker]
    archetype, _, normalized, _ = classify_company_archetype_and_normalization(
        sector=sector, base_ebit_margin_pct=margin, forecast_revenue_growth_pct=growth,
        historical_financials=_hist(hm, hg),
    )
    assert archetype == EXPECTED[ticker]
    if ticker in ("NFLX", "LLY"):
        assert normalized is False  # margin is not pulled back to the historical median


def test_margin_reversal_still_marks_volatile_business_cyclical():
    archetype, mid, normalized, _ = classify_company_archetype_and_normalization(
        sector="Industrials", base_ebit_margin_pct=22.0, forecast_revenue_growth_pct=4.0,
        historical_financials=_hist([12.0, 21.0, 13.0], [None, 3.0, 2.0]),
    )
    assert archetype == "cyclical"
    assert mid == 13.0 and normalized is True


def _obs(oid, indicator, value, bucket):
    return MarketObservable(
        observable_id=oid, asset_bucket=bucket, region="US", indicator=indicator, value=value,
        unit="%", observed_at="2026-12-18", source_file="test", provider="test", is_valid=True,
    )


MACRO = {
    "obs_dgs10": _obs("obs_dgs10", "DGS10", "4.50", "fixed_income"),
    "obs_capm_erp": _obs("obs_capm_erp", "ERP_GSPC", "5.00", "equities"),
}

TURNAROUND = dict(
    ticker="INTX", market="US", current_price=58.8, shares_outstanding=5.32e9, base_revenue=59.9e9,
    base_ebit_margin_pct=10.06, beta=1.0, total_debt=50.1e9, cash_and_equivalents=54.0e9,
    macro_registry=MACRO, sector="Technology", forecast_revenue_growth_pct=5.77,
    historical_financials=_hist([0.06, -8.87, -0.04], [None, -2.1, -0.5]),
)


def test_turnaround_roic_floored_at_wacc():
    floored, flags = compute_institutional_reverse_dcf(**TURNAROUND, base_roic_pct=0.76)
    assert floored.company_archetype == "turnaround"
    assert "turnaround_roic_floored_at_wacc:dcf" in flags
    healthy, flags_healthy = compute_institutional_reverse_dcf(**TURNAROUND, base_roic_pct=40.0)
    assert "turnaround_roic_floored_at_wacc:dcf" not in flags_healthy
    year1 = floored.explicit_forecast_5y[0]
    assert year1.projected_reinvestment_currency < year1.projected_nopat * 0.9


def test_floor_only_for_turnarounds():
    mature = {**TURNAROUND, "historical_financials": _hist([9.0, 10.0, 10.0], [None, 3.0, 4.0])}
    result, flags = compute_institutional_reverse_dcf(**mature, base_roic_pct=0.76)
    assert result.company_archetype != "turnaround"
    assert "turnaround_roic_floored_at_wacc:dcf" not in flags


@pytest.mark.parametrize("industry, expected", [
    ("Healthcare Plans", True), ("healthcare plans ", True), ("Medical Care Facilities", False),
    ("Insurance - Diversified", False), (None, False), ("", False),
])
def test_is_managed_care(industry, expected):
    assert is_managed_care(industry) is expected


# ---------------------------------------------------------------------------
# Replay of real captures (tests/fixtures/valuation_harness/inputs)
# ---------------------------------------------------------------------------

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "valuation_harness" / "inputs"


def _replay(ticker: str):
    record = json.loads((FIXTURES / f"{ticker}.json").read_text(encoding="utf-8"))
    result = replay_capture(record)["reverse_dcf_result"]
    return record, (result if isinstance(result, dict) else result.model_dump())


@pytest.mark.parametrize("ticker", ["NFLX", "LLY"])
def test_replay_growth_names_keep_current_margin(ticker):
    _, result = _replay(ticker)
    assert result["company_archetype"] == "high_growth_tech"
    assert result["is_mid_cycle_normalized"] is False


@pytest.mark.parametrize("ticker", ["ELV"])
def test_replay_managed_care_reinvests_on_roe(ticker):
    record, _ = _replay(ticker)
    kwargs = record["reverse_dcf_kwargs"]
    assert kwargs["base_roic_pct"] == pytest.approx(kwargs["roe_pct"], abs=0.01)
    assert kwargs["base_roic_pct"] < 30.0  # not the ~680 % operating-capital ROIC


def test_replay_turnaround_floor_lifts_intc():
    _, result = _replay("INTC")
    assert result["company_archetype"] == "turnaround"
    assert result["intrinsic_value_today"] > 6.0  # was 4.68 with the trough-year ROIC
