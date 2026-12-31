"""What the analysis says about its own figures: how fresh they are, which margin was used, and what the call lacked."""
import re
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from tools.market.equity_analysis.earning_power import find_earning_power
from tools.market.equity_analysis.evidence_payloads import _price_history
from tools.market.equity_analysis.outlook import _maturity
from tools.market.equity_flag_registry import EQUITY_FLAG_CATEGORIES, EquityFlagCategory, categorize_equity_flag
from tools.market.equity_report_formatter import build_data_quality_flag_labels
from tools.market.financial_autopsy import FinancialAutopsyPeriod


def _accounts(end="2026-09-30", filed_on=None):
    latest = SimpleNamespace(fiscal_period_end=end) if end else None
    return SimpleNamespace(latest=latest, autopsy=SimpleNamespace(filed_on=filed_on))


@pytest.mark.parametrize("accounts, basis, passed, flagged", [
    (_accounts(filed_on="2026-11-10"), "mature", True, False),
    (_accounts(filed_on="2026-12-17"), "immature_disclosure", False, True),  # the period ended long ago, the report is new
    (_accounts(), "filing_date_unknown", None, False),
    (_accounts(end="2026-12-17"), "immature_disclosure", False, True),
    (_accounts(end=None), "not_evaluated", None, False),
])
def test_freshness_counts_from_the_day_of_the_report(accounts, basis, passed, flagged):
    maturity = _maturity(accounts, "2026-12-18")
    assert (maturity.basis, maturity.passed, bool(maturity.flags)) == (basis, passed, flagged)


def _year(**other):
    amounts = {"total_revenue": 1000.0, "operating_income": 200.0, "ebit": 210.0, **other}
    return FinancialAutopsyPeriod(fiscal_period_end="2025-12-31", period_type="annual", source_tier="primary_best_effort", **amounts)


@pytest.mark.parametrize("info, latest, trailing, name", [
    ({}, _year(), None, "Standardized Annual GAAP Operating Margin"),
    ({}, _year(operating_income=None), None, "Annual EBIT Margin"),
    ({"totalRevenue": 1100.0, "operatingMargins": 0.2}, _year(), None, "Vendor EBIT Proxy"),
    ({}, _year(), _year(), "Standardized TTM GAAP Operating Margin"),
    ({}, None, None, ""),
])
def test_the_margin_is_named_after_the_one_that_was_used(info, latest, trailing, name):
    accounts = SimpleNamespace(ttm_period=trailing, one_off_gain=None, source_tier="primary_best_effort")
    basis = SimpleNamespace(info=info, latest=latest, trailing=trailing, autopsy=accounts, periods=[latest] if latest else [], roe_pct=None)
    scores = SimpleNamespace(growth=SimpleNamespace(rates={}))
    power = find_earning_power(basis, scores, SimpleNamespace(roic_pct=None, tax_rate=0.21), SimpleNamespace(revisions=None))
    assert power.margin.name == name


def test_a_thai_price_history_keeps_thai_time():
    company = SimpleNamespace(ticker="AAA", market="TH", provider_symbol="AAA.BK")
    year = pd.DataFrame({"Close": [1.0, 2.0]}, index=pd.date_range("2026-12-17", periods=2, tz="Asia/Bangkok"))
    kept = _price_history(company, SimpleNamespace(year=year), SimpleNamespace(as_of_date="2026-12-18", worked_out_at="2026-12-18T12:00:00"))
    assert (kept["timezone"], kept["count"], len(kept["bars"])) == ("Asia/Bangkok", 2, 2)


CALL_NOTES = {
    "missing_earnings_call_transcript": EquityFlagCategory.INFO,
    "transcript_lags_reported_period:2026-09-30": EquityFlagCategory.DATA_GAP,
    "stale_earnings_transcript:240d": EquityFlagCategory.DATA_GAP,
    "unverified_candidate_quote_dropped": EquityFlagCategory.INFO,
    "unverified_guidance_metric_dropped:revenue_growth_guidance_pct": EquityFlagCategory.INFO,
    "unverified_guidance_metric_dropped:something_new": EquityFlagCategory.INFO,
    "prompt_injection_quote_dropped:earnings_guidance": EquityFlagCategory.INFO,
    "prompt_injection_detected:earnings_guidance": EquityFlagCategory.ISSUE,
}


def test_every_note_in_the_code_has_thai_words():
    about = {flag.split(":")[1] for flag in EQUITY_FLAG_CATEGORIES if ":" in flag}
    written = {
        found for file in Path("tools/market").rglob("*.py")
        for found in re.findall(r'"([a-z0-9_]+:[a-z0-9_]+)"', file.read_text(encoding="utf-8")) if found.split(":")[1] in about
    } | set(EQUITY_FLAG_CATEGORIES)
    assert len(written) > 100
    assert written - set(build_data_quality_flag_labels(sorted(written))) == set()


def test_every_note_about_the_call_has_thai_words_and_a_place():
    labels = build_data_quality_flag_labels(list(CALL_NOTES))
    assert set(labels) == set(CALL_NOTES)
    assert labels["transcript_lags_reported_period:2026-09-30"]["label"].endswith("30 ก.ย. 2026")
    assert {flag: categorize_equity_flag(flag) for flag in CALL_NOTES} == CALL_NOTES
