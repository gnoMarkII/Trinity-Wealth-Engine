"""Ten made-up companies and everything the stock analysis says about them.

The kept results are no proof that a figure is right, only that it did not change by accident. After a change that is
meant to move figures, run this file once with KEEP_EQUITY_RESULTS=1 and read the difference in git.
"""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import math
import os
import pickle
from pathlib import Path

import pandas as pd
import pytest

from core.company_data.models import CompanyAnswer, Part
from schemas.macro_schemas import MarketObservable
from schemas.micro_quant_schemas import InsiderConviction, SmartMoneyFlags
from tools.market.asset_resolver import AssetClass, ResolvedAsset
from scripts.equity_replay import (
    NotRecorded, Recording, calculate, differences, outside_swapped, player, recorder, replay,
)
from tools.market.equity_analysis import assemble
from tools.market.financial_autopsy import (
    FinancialAutopsyFetchResult, FinancialAutopsyPeriod, FinancialAutopsySnapshot, OneOffGainItem,
)
from tools.market.fx_quote import FxQuote
from tools.market.valuation_harness import redirect_evidence_store

NOW = datetime(2026, 12, 18, 22, 0, tzinfo=timezone.utc)
KEPT = Path(__file__).resolve().parents[2] / "fixtures" / "equity_calculation"
PRICE, SHARES, M = 50.0, 200_000_000, 1_000_000

# In millions. Each year is a tenth larger than the one before.
YEAR = {
    "total_revenue": 2000, "gross_profit": 900, "operating_income": 400, "ebit": 400, "income_before_tax": 380, "tax_expense": 80,
    "net_income": 300, "interest_expense": 20, "depreciation": 100, "operating_cash_flow": 420, "capital_expenditure": 120,
    "free_cash_flow": 300, "total_debt": 500, "total_debt_with_leases": 560, "long_term_debt": 450, "total_assets": 3000,
    "current_assets": 1100, "current_liabilities": 600, "stockholders_equity": 1500, "cash_and_equivalents": 400,
    "stock_based_compensation": 30, "amortization_of_intangibles": 10, "goodwill": 200, "other_intangible_assets": 80,
    "dividends_paid": -90, "research_and_development": 150, "selling_general_admin": 350,
}


def _period(end, size, kind, **other):
    amounts = {name: round(amount * size * M, 2) for name, amount in {**YEAR, **other}.items() if amount is not None}
    return FinancialAutopsyPeriod(
        fiscal_period_end=end, period_type=kind, source_tier="primary_best_effort", payout_ratio_pct=30.0,
        shares_outstanding=SHARES, operating_income_is_filed=True, **amounts,
    )


def _history(symbol, period):
    days = pd.date_range(end="2026-12-18", periods={"1y": 250, "2y": 500, "3y": 750, "5y": 1250}[period], freq="B", tz="America/New_York")
    calm = 0.4 if symbol.startswith("^") else 1.0
    close = pd.Series([
        PRICE * (1 + 0.0004 * (i - len(days) + 1)) * (1 + calm * (0.03 * math.sin(i / 9) + 0.01 * math.sin(i * 2.1)))
        for i in range(len(days))
    ], index=days).round(4)
    return pd.DataFrame({"Open": close, "High": close + 0.6, "Low": close - 0.6, "Close": close, "Volume": 3 * M})


def _observable(name, indicator, value):
    return MarketObservable(
        observable_id=name, indicator=indicator, value=value, asset_bucket="fixed_income", region="US", unit="%",
        observed_at="2026-12-17", source_file="made-up", provider="FRED", confidence="high", is_valid=True,
        observable_type="economic_indicator",
    )


class Company:
    def __init__(self, market="US", info=None, year=None, years=None, trailing=None, snapshot=None, accounts=True, day=NOW, money=1.0):
        self.market, self.day = market, day
        size = 1.1 * money
        self.info = {
            "shortName": "Example Company", "sector": "Industrials", "industry": "Specialty Industrial Machinery", "currency": "USD",
            "financialCurrency": "USD", "marketCap": PRICE * SHARES, "sharesOutstanding": SHARES, "impliedSharesOutstanding": SHARES,
            "trailingPE": 30.3, "forwardPE": 27.0, "trailingEps": 1.65, "forwardEps": 1.85, "priceToBook": 6.1, "bookValue": 8.2,
            "returnOnEquity": 0.21, "profitMargins": 0.15, "operatingMargins": 0.2, "totalRevenue": 2000 * size * M,
            "ebitda": 510 * size * M, "totalDebt": 560 * size * M, "totalCash": 400 * size * M, "freeCashflow": 300 * size * M,
            "operatingCashflow": 420 * size * M, "netIncomeToCommon": 300 * size * M, "debtToEquity": 34.0, "currentRatio": 1.8,
            "revenueGrowth": 0.11, "earningsQuarterlyGrowth": 0.14, "mostRecentQuarter": 1790726400, "averageVolume": 3 * M,
            "averageVolume10Day": 3 * M, "fiftyDayAverage": 49.0, "twoHundredDayAverage": 47.0, "targetMeanPrice": 58.0,
            "targetHighPrice": 70.0, "targetLowPrice": 40.0, "numberOfAnalystOpinions": 12, "trailingAnnualDividendRate": 0.45, "trailingAnnualDividendYield": 0.009,
            "dividendRate": 0.48, "heldPercentInstitutions": 0.7, "heldPercentInsiders": 0.02, "shortPercentOfFloat": 0.03,
            "sharesShort": 5 * M, "shortRatio": 2.0, **(info or {}),
        }
        periods = [
            _period(f"{2025 - ago}-12-31", money * 1.1 ** -ago, "annual", **{**(year or {}), **((years or {}).get(ago) or {})}) for ago in range(4)
        ] if accounts else []
        self.snapshot = FinancialAutopsySnapshot(
            ticker="EXMP", provider_symbol="EXMP", market=market, currency=self.info["currency"],
            statement_currency=self.info["financialCurrency"], retrieval_timestamp="2026-12-18T00:00:00+00:00", periods=periods,
            ttm_period=_period("2026-09-30 (TTM)", size, "ttm", **{**(year or {}), **(trailing or {})}) if accounts else None,
            trailing_quarters_growth={
                "revenue_growth_yoy_pct": 11.0, "net_income_growth_yoy_pct": 14.0, "quarters": 3, "period_end": "2026-09-30",
            } if accounts else None,
        ).model_copy(update=snapshot or {})

    def ask(self, name, function, args, kwargs):
        return getattr(self, name)(*args, **kwargs)

    def resolve_asset(self, *_, **__):
        return ResolvedAsset(
            raw_symbol="EXMP", provider_symbol="EXMP.BK" if self.market == "TH" else "EXMP",
            asset_class=AssetClass.STOCK_TH if self.market == "TH" else AssetClass.STOCK_US, market=self.market,
            confidence="high", eligible_for_financial_autopsy=True,
        )

    def get_financial_autopsy(self, asset):
        return FinancialAutopsyFetchResult(asset=asset, status="success", snapshot=self.snapshot)

    def company_data(self, symbol, part):
        if part is Part.YEARS:
            return CompanyAnswer(symbol, part, "sec", self.day, True, {"margins_pct": ["5", "20", "-30", "10", "35", "15"]})
        return CompanyAnswer(symbol, part, "yahoo", self.day, True, dict(self.info), is_old=self.day != NOW)

    def _get_price_history(self, symbol, period):
        return _history(symbol, period)

    def fetch_fx_close(self, source, target, *_, **__):
        return FxQuote(source, target, Decimal("0.03"), "2026-12-17", f"{source}{target}=X")

    def fetch_peer_metrics(self, *_, **__):
        return [{"symbol": "ONE", "pe": 22.0}, {"symbol": "TWO", "pe": 26.0}, {"symbol": "SIX", "pe": 31.0}]

    def fetch_earnings_revision_data(self, *_):
        return {"up_last_30d": 6, "down_last_30d": 2, "estimate_current": 1.85, "estimate_30d_ago": 1.8}, None

    def compute_smart_money_flags(self, *_, **__):
        return SmartMoneyFlags(institutional_ownership_pct=70.0, short_interest_pct=3.0), []

    def compute_canonical_insider_conviction(self, *_, **__):
        return InsiderConviction(
            open_market_s_count_90d=4, open_market_s_value_usd=2.0 * M, unflagged_s_count_90d=1, unflagged_s_value_usd=0.5 * M,
            rule_10b5_1_s_count_90d=3, rule_10b5_1_s_value_usd=1.5 * M, status="selling_activity",
        ), []

    def load_latest_macro_observables(self):
        return {
            "obs_dgs10": _observable("obs_dgs10", "10-Year Treasury Constant Maturity Rate", "4.20"),
            "obs_us_damodaran_erp": _observable("obs_us_damodaran_erp", "Equity Risk Premium", "4.60"),
        }

    def extract_verified_earnings_guidance(self, *_, **__):
        return None, []

    def _nothing(self, *_, **__):
        return None

    get_latest_price = read_promise_ledger_if_present = load_latest_macro_regime_context = _nothing

    def compute_pit_multiple_bands(self, *_, **__):
        raise RuntimeError("no history was kept")


GAIN = OneOffGainItem(reported=150 * M, taken_out=110 * M, period_end="2026-09-30", filed_on="2026-11-02", report="a report")
COMPANIES = {
    "ordinary": Company(),
    "foreign": Company(money=1 / 0.03, info={"financialCurrency": "TWD", "trailingAnnualDividendRate": 15.0, "trailingAnnualDividendYield": 0.3}),
    "bank": Company(info={"sector": "Financial Services", "industry": "Banks - Regional"}),
    "hidden_lender": Company(
        info={"sector": "Technology", "industry": "Software - Infrastructure"},
        year={"interest_expense": 200, "current_assets": 2600},
    ),
    "one_off_gain": Company(snapshot={"one_off_gain": GAIN, "filed_on": "2026-11-02"}),
    "peak_of_a_cycle": Company(
        years={1: {"operating_income": 200, "ebit": 200}, 2: {"operating_income": -200, "ebit": -200}},
        trailing={"operating_income": 1200, "ebit": 1200, "net_income": 950},
    ),
    "share_count_conflict": Company(info={"impliedSharesOutstanding": 4 * SHARES, "sharesOutstanding": 4 * SHARES}),
    "no_accounts": Company(accounts=False),
    "too_old": Company(day=NOW - timedelta(days=60), snapshot={"may_judge_price": False, "old_parts": {"statements": "2026-10-19"}}),
    "thai": Company(market="TH", info={"currency": "THB", "financialCurrency": "THB"}),
}
# What makes each of them special has to be in the result, or the case would protect nothing.
MARKS = {
    "foreign": "currency_converted:", "bank": "sector_excluded_from_dcf:", "hidden_lender": "lends_like_a_bank:",
    "one_off_gain": "one_off_gain_left_out:", "share_count_conflict": "share_count_conflict:", "too_old": "company_data_too_old:",
}


def _short(result):
    """Without the files of evidence: their names are sums over every digit, which differ between systems."""
    result = json.loads(json.dumps(result))
    evidence = result.pop("evidence_snapshot") or {}
    result["evidence"] = {name: item["metadata"]["status"] for name, item in evidence.get("manifest_items", {}).items()}
    return result


def _nearly(value):
    if isinstance(value, dict):
        return {k: _nearly(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_nearly(v) for v in value]
    return float(f"{value:.9g}") if isinstance(value, float) else value


@pytest.fixture
def stopped(tmp_path):
    with redirect_evidence_store(tmp_path), outside_swapped(NOW):
        yield


@pytest.mark.parametrize("name", COMPANIES)
def test_nothing_changes_by_accident(name, stopped):
    company = COMPANIES[name]
    result = _short(calculate("EXMP", company.market, company.ask))
    assert "error_code" not in result, result
    assert any(flag.startswith(MARKS.get(name, "")) for flag in result["data_quality_flags"])
    kept = KEPT / f"{name}.json"
    if os.getenv("KEEP_EQUITY_RESULTS") == "1":
        kept.write_text(json.dumps(_nearly(result), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    assert differences(json.loads(kept.read_text(encoding="utf-8")), _nearly(result)) == []


def test_an_impossible_figure_does_not_leave_the_calculation(stopped, monkeypatch):
    fields = assemble._price_fields
    monkeypatch.setattr(assemble, "_price_fields", lambda *parts: {**fields(*parts), "mdd_pct": 50.0})
    company = COMPANIES["ordinary"]
    result = calculate("EXMP", company.market, company.ask)
    assert result["mdd_pct"] is None and "impossible_figure:mdd_pct" in result["data_quality_flags"]
    assert result["volatility_pct"] is not None


def test_a_peak_is_valued_at_the_middle(stopped):
    company = COMPANIES["peak_of_a_cycle"]
    value = calculate("EXMP", "US", company.ask)["reverse_dcf_result"]
    assert value["intrinsic_value_today"] < value["intrinsic_value_at_peak_margin"]


def test_a_recording_gives_the_same_again_and_refuses_a_new_question(stopped):
    answers = {}
    result = calculate("EXMP", "US", recorder(answers, COMPANIES["ordinary"].ask))
    kept = Recording("EXMP", "US", NOW, answers, result)
    assert differences(kept.result, replay(kept)) == []
    answers.pop(next(key for key in answers if key.startswith("fetch_peer_metrics")))
    assert "fetch_peer_metrics" in replay(kept)["error_message"]


def test_errors_are_kept_too():
    def fails(symbol):
        raise ValueError(f"{symbol} is unknown")

    answers = {}
    for ask in (recorder(answers), player(answers)):
        with pytest.raises(RuntimeError, match="ValueError: ONE is unknown"):
            ask("fails", fails, ("ONE",), {})
    with pytest.raises(NotRecorded):
        player(answers)("fails", fails, ("TWO",), {})


def test_a_recording_from_before_a_field_existed_still_opens():
    snapshot = FinancialAutopsySnapshot(
        ticker="AAA", provider_symbol="AAA", market="US", currency="USD", retrieval_timestamp="2026-12-18", periods=[],
        common_equity=5.0,
    )
    del vars(snapshot)["common_equity"]
    opened = player({"f|[]": pickle.dumps((True, snapshot))})("f", lambda: None, (), {})
    assert (opened.common_equity, opened.ticker) == (None, "AAA")


def test_every_kind_of_difference_is_seen():
    before = {"a": 1.0, "b": [1, 2], "c": {"d": None}, "run_id": "x"}
    assert differences(before, {**before, "run_id": "y"}) == []
    assert differences(before, {**before, "a": 1.0000000001}) and differences(before, {**before, "a": 1})
    assert differences(before, {**before, "b": [2, 1]}) and differences(before, {**before, "c": {"d": 0}})
    assert differences(before, {k: v for k, v in before.items() if k != "a"}) == ["/a: only before"]


def test_everything_is_put_back():
    from tools.market.equity_analysis import inputs as tool
    held = tool.get_financial_autopsy, tool.datetime, tool.compute_beta
    with outside_swapped(NOW):
        assert tool.get_financial_autopsy is not held[0] and tool.datetime.now(timezone.utc) == NOW
        assert isinstance(NOW, tool.datetime)
    assert (tool.get_financial_autopsy, tool.datetime, tool.compute_beta) == held
