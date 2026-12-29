from datetime import date
from decimal import Decimal as D
from types import SimpleNamespace

import pytest

from core.equity_analytics.advantage import YearOfAccounts
from tools.market.adapters.yearly_accounts_adapter import YearlyAccounts, accounts_of, facts_from_sec
from tools.market.financials.adapters.edgar_subclient import EdgarSubclient


def _entry(year, val, start=True, form="10-K", filed=None):
    return {"end": f"{year}-12-31", "val": val, "form": form, "filed": filed or f"{year + 1}-02-01", **({"start": f"{year}-01-01"} if start else {})}


def _facts(currency="USD", **tags):
    return {tag: {"units": {currency: entries}} for tag, entries in tags.items()}


def _balance(years=(2025, 2026)):
    return {"Assets": [_entry(y, 1100, start=False) for y in years], "LiabilitiesCurrent": [_entry(y, 100, start=False) for y in years]}


def test_full_years_from_yearly_reports():
    quarter = {**_entry(2026, 60), "start": "2026-10-01"}
    facts = _facts(**_balance(), OperatingIncomeLoss=[_entry(2025, 150), quarter, _entry(2026, 200), _entry(2026, 9, form="10-Q")], Revenues=[_entry(2026, 800)])
    assert accounts_of(facts) == [
        YearOfAccounts(date(2025, 12, 31), D(150), D(1100), D(100), None), YearOfAccounts(date(2026, 12, 31), D(200), D(1100), D(100), D(800)),
    ]


def test_a_later_report_corrects_a_year_whatever_the_order():
    late, early = _entry(2025, 140, form="10-K/A", filed="2027-02-01"), _entry(2025, 150)
    for entries in ([late, early], [early, late]):
        assert accounts_of(_facts(**_balance(), OperatingIncomeLoss=entries))[0].operating_profit == 140


def test_profit_before_interest_stands_in_for_all_years_or_none():
    before_tax = "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"
    facts = _facts(**_balance(), OperatingIncomeLoss=[_entry(2025, 500)], InterestExpense=[_entry(2025, 10)], InterestExpenseNonoperating=[_entry(2026, 20)], **{before_tax: [_entry(2025, 100), _entry(2026, 100)]})
    assert [a.operating_profit for a in accounts_of(facts)] == [110, 120]
    facts["OperatingIncomeLoss"]["units"]["USD"].append(_entry(2026, 600))
    assert [a.operating_profit for a in accounts_of(facts)] == [500, 600]


def test_a_translation_into_dollars_is_not_mixed_in():
    facts = {
        "Assets": {"units": {"USD": [_entry(2026, 35, start=False, form="20-F")], "TWD": [_entry(y, 1100, start=False, form="20-F") for y in (2025, 2026)]}},
        "ProfitLossFromOperatingActivities": {"units": {"USD": [_entry(2026, 6, form="20-F")], "TWD": [_entry(2025, 150, form="20-F"), _entry(2026, 200, form="20-F")]}},
        "Revenue": {"units": {"USD": [_entry(2026, 25, form="20-F")]}},
    }
    found = YearlyAccounts(lambda symbol: {"ifrs-full": facts}).of("T01")
    assert [(a.operating_profit, a.current_liabilities, a.revenue) for a in found] == [(150, None, None), (200, None, None)]


def test_two_ends_of_one_year_count_once():
    facts = _facts(**_balance(), OperatingIncomeLoss=[_entry(2025, 150), _entry(2026, 200)])
    for tag, start in (("Assets", {}), ("LiabilitiesCurrent", {}), ("OperatingIncomeLoss", {"start": "2025-01-01"})):
        facts[tag]["units"]["USD"].append({"end": "2026-01-02", "val": 150, "form": "10-K", "filed": "2027-02-01", **start})
    assert [a.end for a in accounts_of(facts)] == [date(2026, 1, 2), date(2026, 12, 31)]
    del facts["LiabilitiesCurrent"]["units"]["USD"][-1]
    assert [a.end for a in accounts_of(facts)] == [date(2025, 12, 31), date(2026, 12, 31)]


def test_a_year_without_a_profit_is_still_told():
    assert [a.operating_profit for a in accounts_of(_facts(**_balance()))] == [None, None]


def test_nothing_is_made_of_nothing():
    assert YearlyAccounts(lambda symbol: {}).of("T01") == []


def test_the_largest_revenue_is_that_of_the_whole_company():
    facts = _facts(**_balance(), OperatingIncomeLoss=[_entry(2026, 200)], Revenues=[_entry(2026, 1000)], RevenueFromContractWithCustomerExcludingAssessedTax=[_entry(2026, 900)])
    assert accounts_of(facts)[-1].revenue == 1000


def test_a_company_without_figures_has_none_and_a_silent_sec_raises(monkeypatch):
    import edgar
    from edgar.entity import entity_facts

    asked = []

    def download(cik):
        asked.append(cik)
        if cik == 2:
            raise entity_facts.CompanyFactsNotFoundError(cik=cik)
        if cik == 3:
            raise TimeoutError
        return {"facts": {"us-gaap": {"Assets": {}}}}

    known = {"T-A": 1, "T02": 2, "T03": 3}
    monkeypatch.setattr(EdgarSubclient, "init_identity", lambda self: True)
    monkeypatch.setattr(edgar, "Company", lambda s: SimpleNamespace(not_found=s not in known, cik=known.get(s)))
    monkeypatch.setattr(entity_facts, "download_company_facts_from_sec", download)
    assert facts_from_sec("T.A") == {"us-gaap": {"Assets": {}}}
    assert facts_from_sec("T02") == {} == facts_from_sec("T04")
    with pytest.raises(TimeoutError):
        facts_from_sec("T03")
    assert asked == [1, 2, 3]
