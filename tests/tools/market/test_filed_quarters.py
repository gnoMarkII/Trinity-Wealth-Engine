"""The last four quarters from the SEC, where Yahoo does not have the newest quarter yet."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pandas as pd
import pytest

from core.company_data.models import CompanyAnswer, Part
from tests.core.test_filed_accounts import A_QUARTER, FILED_UNDER, _filed
from tools.market import financial_autopsy as autopsy
from tools.market.adapters import yearly_accounts_adapter
from tools.market.asset_resolver import AssetClass, ResolvedAsset
from tools.market.company_data import filed_quarters, yearly_margins
from tools.market.company_data.sec_source import SecCompanySource, filed_amounts, only_what_is_used
from tools.market.equity_flag_registry import EquityFlagCategory, categorize_equity_flag
from tools.market.equity_report_formatter import _translate_flag

YAHOOS_NAMES = {
    "total_revenue": "Total Revenue", "operating_income": "Operating Income", "net_income": "Net Income",
    "operating_cash_flow": "Operating Cash Flow", "capital_expenditure": "Capital Expenditure",
    "depreciation": "Depreciation And Amortization", "stock_based_compensation": "Stock Based Compensation",
    "dividends_paid": "Cash Dividends Paid", "interest_expense": "Interest Expense",
}
INCOME = ("total_revenue", "operating_income", "net_income", "interest_expense")
QUARTERS = {"2026-06-30": 1.1, "2026-03-31": 1.1, "2025-12-31": 1, "2025-09-30": 1}


def _entry(item):
    return {"start": item.start.isoformat(), "end": item.end.isoformat(), "val": int(item.amount), "filed": item.filed, "accn": item.report, "form": "10-Q"}


FACTS = {tag: {"units": {"USD": [_entry(item) for item in _filed(tag, A_QUARTER[line])]}} for line, tag in FILED_UNDER.items()}


def _table(lines, periods):
    sign = {"capital_expenditure": -1, "dividends_paid": -1}
    return pd.DataFrame(
        {pd.Timestamp(end): [A_QUARTER[line] * factor * sign.get(line, 1) for line in lines] for end, factor in periods.items()},
        index=[YAHOOS_NAMES[line] for line in lines],
    )


@pytest.fixture
def analysed(monkeypatch):
    """The accounts of a company that Yahoo has up to June and that filed those up to September; the parts asked for too."""
    asked = []

    def run(market="US", facts=FACTS, currency="USD"):
        class Store:
            def get(self, symbol, part):
                asked.append(part)
                if isinstance(facts, Exception):
                    raise facts
                return CompanyAnswer(symbol, part, "sec", datetime.now(timezone.utc), True, only_what_is_used(facts))

        cash = [line for line in A_QUARTER if line not in INCOME]
        info = {"currency": currency, "financialCurrency": currency, "mostRecentQuarter": 1790726400}  # 2026-09-30
        raw = (
            info, _table(INCOME, {"2025-12-31": 4}), _table(cash, {"2025-12-31": 4}), None,
            _table(INCOME, QUARTERS), _table(cash, QUARTERS), {"2025-12-31": currency}, None, None, [],
        )
        monkeypatch.setattr(autopsy, "_AUTOPSY_ERROR_CACHE", {})
        monkeypatch.setattr(autopsy, "_fetch_autopsy_raw", lambda symbol: raw)
        monkeypatch.setattr(filed_quarters, "get_company_data", Store)
        return autopsy.get_financial_autopsy(ResolvedAsset(
            raw_symbol="AAA", provider_symbol="AAA" if market == "US" else "AAA.BK", market=market, confidence="high",
            asset_class=AssetClass.STOCK_US if market == "US" else AssetClass.STOCK_TH, eligible_for_financial_autopsy=True,
        )).snapshot

    run.asked = asked
    return run


def test_off_until_it_is_turned_on(analysed, monkeypatch):
    monkeypatch.delenv(filed_quarters.SWITCH, raising=False)
    snapshot = analysed()
    assert analysed.asked == [] and snapshot.filed_on is None
    assert (snapshot.ttm_period.fiscal_period_end, snapshot.ttm_period.source) == ("2026-06-30 (TTM)", "yahoo")


def test_the_filed_quarters_stand_for_all_of_the_period_and_say_so(analysed, monkeypatch):
    monkeypatch.setenv(filed_quarters.SWITCH, "1")
    snapshot = analysed()
    period = snapshot.ttm_period
    assert (period.fiscal_period_end, period.source, snapshot.filed_on) == ("2026-09-30 (TTM)", "sec", "2026-11-01")
    assert (period.total_revenue, period.free_cash_flow, period.dividends_paid) == (4300, 860, -172)
    assert autopsy.interest_and_profit(snapshot) == (129, 1290)  # four quarters of 30 and 300, the last three a tenth up
    assert period.payout_ratio_pct == 20 and period.operating_income_is_filed
    assert snapshot.data_ids["filed"].startswith("sec:")
    assert snapshot.periods[0].source == "yahoo" and snapshot.periods[0].total_revenue == 4000


@pytest.mark.parametrize("facts", [ConnectionError("down"), {}, {**FACTS, "OperatingIncomeLoss": {}}])
def test_yahoos_accounts_stay_when_the_sec_has_no_answer_or_not_every_line(analysed, monkeypatch, facts):
    monkeypatch.setenv(filed_quarters.SWITCH, "1")
    snapshot = analysed(facts=facts)
    assert analysed.asked == [Part.FILED]
    assert snapshot.ttm_period.source == "yahoo" and "filed" not in snapshot.data_ids


@pytest.mark.parametrize("of", [{"market": "TH", "currency": "THB"}, {"currency": "EUR"}])
def test_the_sec_is_not_asked_about_companies_that_file_elsewhere_or_in_another_currency(analysed, monkeypatch, of):
    monkeypatch.setenv(filed_quarters.SWITCH, "1")
    assert analysed(**of).ttm_period.source == "yahoo" and analysed.asked == []


def test_only_the_lines_and_years_in_use_are_kept(monkeypatch):
    old = _entry(_filed("Revenues", 1000)[0]) | {"start": "2015-01-01", "end": "2015-12-31"}
    all_of_it = {
        **FACTS, "Revenues": {"units": {"USD": [old, *FACTS["Revenues"]["units"]["USD"]], "EUR": [old]}},
        "SomethingElse": FACTS["Revenues"],
    }
    monkeypatch.setattr(yearly_accounts_adapter, "download_facts", lambda symbol: {"us-gaap": all_of_it})
    kept = SecCompanySource().fetch("AAA", Part.FILED)
    assert kept.is_whole and set(kept.content["amounts"]) == set(FACTS)
    assert filed_amounts(kept.content)["Revenues"] == _filed("Revenues", 1000)
    monkeypatch.setattr(yearly_accounts_adapter, "download_facts", lambda symbol: {})  # a fund
    assert SecCompanySource().fetch("BBB", Part.FILED).content == {"amounts": {}}


def test_the_page_says_where_the_accounts_are_from():
    flag = "accounts_from_sec:2026-09-30:2026-11-01"
    said = _translate_flag(flag)
    assert "SEC" in said and "2569" in said or "2026" in said
    assert categorize_equity_flag(flag) is EquityFlagCategory.INFO


def test_a_quarter_that_may_be_out_is_looked_for_only_then(monkeypatch):
    def not_asked():
        raise AssertionError("asked")

    monkeypatch.setattr(filed_quarters, "get_company_data", not_asked)
    recent = datetime.now(timezone.utc).date() - timedelta(days=60)
    period = autopsy.AccountsPeriod(recent, {"total_revenue": Decimal(1)})
    assert filed_quarters.filed_four_quarters("AAA", [period], recent) is None


GAIN = {
    "GainLossOnSaleOfBusiness": 500, "CostOfRevenue": 400, "SellingGeneralAndAdministrativeExpense": 200, "Revenues": 1100,
    "OperatingIncomeLoss": 1000, "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest": 970,
}


def test_a_one_off_gain_leaves_the_profit_that_is_valued_but_not_the_accounts(analysed, monkeypatch):
    monkeypatch.setenv(filed_quarters.SWITCH, "1")
    quarter = {"start": "2026-07-01", "end": "2026-09-30", "filed": "2026-11-01", "accn": "a report", "form": "10-Q"}
    facts = {tag: {"units": {"USD": list(FACTS.get(tag, {"units": {"USD": []}})["units"]["USD"])}} for tag in {*FACTS, *GAIN}}
    for tag, amount in GAIN.items():
        facts[tag]["units"]["USD"].append({**quarter, "val": amount})
    snapshot = analysed(facts=facts)
    assert snapshot.one_off_gain.reported == 500 and snapshot.one_off_gain.taken_out == 500
    assert snapshot.ttm_period.operating_income - autopsy.lasting_operating_income(snapshot) == 500


def test_the_years_behind_a_cycle_come_from_the_sec_only_when_today_is_high(monkeypatch):
    asked = []

    class Store:
        def get(self, symbol, part):
            asked.append(part)
            return CompanyAnswer(symbol, part, "sec", datetime.now(timezone.utc), True, {"margins_pct": ["30", "40", "-20", "25", "28", "30"]})

    monkeypatch.setattr(yearly_margins, "get_company_data", Store)
    known = [Decimal(m) for m in (25, 28, 30, 32)]
    assert yearly_margins.cycle_margin("AAA", known, Decimal(35), "US") is None and asked == []
    assert yearly_margins.cycle_margin("AAA", known, Decimal(70), "US") == 29 and asked == [Part.YEARS]
    assert yearly_margins.cycle_margin("AAA.BK", known, Decimal(70), "TH") is None and len(asked) == 1


def test_an_sec_without_an_answer_leaves_the_known_years(monkeypatch):
    def down():
        raise ConnectionError("down")

    monkeypatch.setattr(yearly_margins, "get_company_data", down)
    assert yearly_margins.cycle_margin("AAA", [Decimal(m) for m in (40, -20, 25, 28)], Decimal(70), "US") == Decimal("26.5")
