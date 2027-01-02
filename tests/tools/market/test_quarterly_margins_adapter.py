from datetime import date
from decimal import Decimal as D

import pandas as pd
import pytest

from core.equity_analytics import cyclical_footing as footing
from core.equity_analytics.cyclical_footing import Accounts, Balance, Today
from core.equity_analytics.filed_facts import BEFORE_TAX
from core.equity_analytics.margin_cycle import Quarter
from tools.market.adapters import quarterly_margins_adapter as adapter
from tools.market.adapters.quarterly_margins_adapter import MarginCycleSource, balances_of, quarters_of, yearly_profits_of

END = date(2026, 3, 31)


def _line(amount, filed="2026-05-10"):
    return {"units": {"USD": [{"start": "2026-01-01", "end": "2026-03-31", "val": amount, "filed": filed, "form": "10-Q"}]}}


def test_gross_profit_is_taken_as_filed_or_worked_out_from_the_costs():
    filed = {"Revenues": _line(200), "RevenueFromContractWithCustomerExcludingAssessedTax": _line(150), "GrossProfit": _line(80), "CostOfRevenue": _line(90), "NetIncomeLoss": _line(-5)}
    assert quarters_of(filed) == [Quarter(END, date(2026, 5, 10), D(200), D(80), D(-5))]
    del filed["GrossProfit"], filed["NetIncomeLoss"]
    assert quarters_of(filed) == [Quarter(END, date(2026, 5, 10), D(200), D(110), None)]
    del filed["CostOfRevenue"]
    assert quarters_of(filed)[0].gross_profit is None


def test_the_day_is_that_of_the_results_not_of_a_later_report():
    facts = {"Revenues": _line(200)}
    days = [date(2026, 1, 28), date(2026, 4, 25), date(2026, 7, 27)]
    assert quarters_of(facts, days)[0].known_on == date(2026, 4, 25)
    late = {"Revenues": _line(200, "2027-05-10")}  # only for comparison, a year later
    assert quarters_of(late)[0].known_on is None
    assert quarters_of(late, days)[0].known_on == date(2026, 4, 25)


def _source(lines, asked=None):
    return MarginCycleSource(lambda symbol: {"us-gaap": lines}, lambda symbol: (asked if asked is not None else []).append(symbol) or [], object())


def test_a_bank_has_no_margin_and_its_days_of_results_are_not_asked():
    asked = []
    lines = {"Revenues": _line(200), "OperatingIncomeLoss": _line(80)}
    assert _source({}, asked).accounts("T01") == Accounts([])
    assert _source({**lines, "InterestExpenseDeposits": _line(9)}, asked).accounts("T01").quarters[0].operating_profit is None
    assert asked == [] and _source(lines, asked).accounts("T01").quarters[0].operating_profit == D(80) and asked == ["T01"]


def test_the_profit_before_taxes_stands_in_with_the_interest_put_back():
    before_tax = {"Revenues": _line(200), BEFORE_TAX[0]: _line(30), "InterestAndDebtExpense": _line(5)}
    assert quarters_of(before_tax)[0].operating_profit == D(35)
    assert quarters_of({**before_tax, "OperatingIncomeLoss": _line(40)})[0].operating_profit == D(40)


def _at(amount, filed="2026-05-10"):
    return {"units": {"USD": [{"end": "2026-03-31", "val": amount, "filed": filed}]}}


def _shares(*counts):
    return {"units": {"shares": [{"start": start, "end": "2026-03-31", "val": count, "filed": filed} for start, count, filed in counts]}}


def test_a_balance_has_the_shares_of_its_quarter_as_first_filed():
    facts = {
        "StockholdersEquity": _at(500),
        "WeightedAverageNumberOfDilutedSharesOutstanding": _shares(("2025-04-01", 9, "2026-05-01"), ("2026-01-01", 20, "2027-05-10"), ("2026-01-01", 10, "2026-05-10")),
    }
    assert balances_of(facts) == [Balance(END, date(2026, 5, 10), D(500), D(10), date(2026, 5, 10))]
    assert balances_of({"StockholdersEquity": _at(500)}) == []


def test_yearly_profits_are_before_depreciation():
    def years(amount):
        return {"units": {"USD": [
            {"start": f"{year}-01-01", "end": f"{year}-12-31", "val": amount + year, "filed": f"{year + 1}-02-01"} for year in range(2022, 2026)
        ]}}

    assert yearly_profits_of({"OperatingIncomeLoss": years(0), "Depreciation": years(10)}, date(2025, 12, 31)) == [D(4060), D(4058), D(4056), D(4054), None]
    assert yearly_profits_of({"OperatingIncomeLoss": years(0)}, date(2025, 12, 31)) == [None] * 5


def test_closes_are_adjusted_for_splits_only():
    class Prices:
        def fetch_history(self, symbol, **asked):
            assert asked == {"period": "max", "interval": "1mo", "auto_adjust": False}
            days = pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-01", "2026-03-20"])
            return pd.DataFrame({"Close": [10.123456, float("nan"), 11.0, 12.0], "Stock Splits": [0.0, 0.0, 2.0, 0.0]}, index=days)

    assert MarginCycleSource(prices=Prices()).prices("T01") == footing.Prices({(2026, 1): D("10.1235"), (2026, 3): D("12.0")}, ((date(2026, 3, 1), D("2.0")),))


@pytest.mark.parametrize("currency, expected", [("USD", Today(D(500), D("1.5"), D(70))), ("EUR", None)])
def test_today_is_in_the_currency_of_the_accounts(monkeypatch, currency, expected):
    class Data:
        def get(self, symbol, part):
            return type("Answer", (), {"content": {
                "marketCap": 500, "currency": currency, "financialCurrency": "USD", "priceToBook": 1.5, "totalDebt": 100, "totalCash": 30,
            }})

    monkeypatch.setattr(adapter, "get_company_data", Data)
    assert MarginCycleSource(prices=object()).today("T01") == expected


def test_the_cost_of_oil_bought_to_resell_is_not_the_cost_of_the_business():
    filed = {"Revenues": _line(200), "CostOfRevenue": _line(90), "OperatingIncomeLoss": _line(30), "CostOfPurchasedOilAndGas": _line(1)}
    assert (quarters_of(filed)[0].gross_profit, quarters_of(filed)[0].operating_profit) == (None, D(30))
    assert quarters_of({**filed, "GrossProfit": _line(80)})[0].gross_profit == D(80)
