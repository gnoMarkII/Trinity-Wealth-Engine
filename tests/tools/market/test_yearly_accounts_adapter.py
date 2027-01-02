from datetime import date
from decimal import Decimal as D
from types import SimpleNamespace

import pytest

from core.equity_analytics.advantage import YearOfAccounts
from tools.market.adapters.yearly_accounts_adapter import YearlyAccounts, accounts_of, download_facts, facts_from_sec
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
        YearOfAccounts(date(2025, 12, 31), D(150), D(1100), D(100), None, None, 2025),
        YearOfAccounts(date(2026, 12, 31), D(200), D(1100), D(100), D(800), None, 2026),
    ]


def test_goodwill_is_read():
    assert [a.goodwill for a in accounts_of(_facts(**_balance(), Goodwill=[_entry(2026, 300, start=False)]))] == [None, 300]


YEARS = range(2020, 2027)
BEFORE_TAX = "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"


def _every(amount):
    return [_entry(y, amount) for y in YEARS]


def test_a_missing_profit_is_what_is_left_of_the_gross_when_the_rest_adds_up():
    lines = {"GrossProfit": _every(500), "SellingGeneralAndAdministrativeExpense": _every(300), BEFORE_TAX: _every(215), "InterestPaidNet": _every(9)}
    beside = {"InterestIncomeExpenseNonoperatingNet": _every(-5), "OtherNonoperatingIncomeExpense": _every(20)}
    assert {a.operating_profit for a in accounts_of(_facts(**_balance(YEARS), **lines, **beside))} == {200}
    # Without the other items there may be a cost that is not known, such as research
    assert {a.operating_profit for a in accounts_of(_facts(**_balance(YEARS), **lines))} == {224}


def test_interest_paid_stands_in_only_for_enough_years():
    lines = {BEFORE_TAX: _every(100), "InterestPaidNet": _every(9)}
    assert {a.operating_profit for a in accounts_of(_facts(**_balance(YEARS), **lines))} == {109}
    assert {a.operating_profit for a in accounts_of(_facts(**_balance(YEARS), **lines, OperatingIncomeLoss=_every(130)))} == {130}
    assert all(a.is_estimate for a in accounts_of(_facts(**_balance(YEARS), **lines)))
    assert not any(a.is_estimate for a in accounts_of(_facts(**_balance(YEARS), **lines, OperatingIncomeLoss=_every(130))))
    lines["InterestPaidNet"] = lines["InterestPaidNet"][1:]
    assert {a.operating_profit for a in accounts_of(_facts(**_balance(YEARS), **lines))} == {None}


@pytest.mark.parametrize("ends, names, expected", [
    (["2025-01-31", "2026-01-31"], [2024, 2025], [2024, 2025]),
    (["2025-01-31", "2026-01-31"], [2025, 2026], [2025, 2026]),
    (["2024-01-31", "2025-01-31", "2026-01-31"], [2024, 2025, 2025], [2024, 2025, 2026]),  # one is wrong
    (["2026-01-02", "2026-12-31"], [2026, 2026], [2025, 2026]),
    (["2025-06-30", "2026-06-30"], [2025, 2025], [2025, 2026]),
])
def test_a_year_has_the_name_from_the_reports(ends, names, expected):
    entries = [{"end": e, "val": 1100, "form": "10-K", "filed": f"{e[:4]}-12-31", "accn": e, "fy": n} for e, n in zip(ends, names)]
    entries.append({**entries[0], "accn": ends[-1], "fy": names[-1], "filed": entries[-1]["filed"]})  # given again a year later
    assert [a.fiscal_year for a in accounts_of(_facts(Assets=entries))] == expected


def test_a_later_report_corrects_a_year_whatever_the_order():
    late, early = _entry(2025, 140, form="10-K/A", filed="2027-02-01"), _entry(2025, 150)
    for entries in ([late, early], [early, late]):
        assert accounts_of(_facts(**_balance(), OperatingIncomeLoss=entries))[0].operating_profit == 140


def test_profit_before_interest_stands_in_for_all_years_or_none():
    facts = _facts(**_balance(), OperatingIncomeLoss=[_entry(2025, 500)], InterestExpense=[_entry(2025, 10)], InterestExpenseNonoperating=[_entry(2026, 20)], **{BEFORE_TAX: [_entry(2025, 100), _entry(2026, 100)]})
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
    assert [(a.operating_profit, a.is_estimate) for a in accounts_of(_facts(**_balance()))] == [(None, False), (None, False)]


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


def _count(end, val, form="10-Q"):
    return {"end": end, "val": val, "form": form, "filed": end}


def _company(shares, **tags):
    return {"dei": {}, "us-gaap": {**_facts(**{**_balance(), **tags}), **{tag: {"units": {"shares": rows}} for tag, rows in shares.items()}}}


def test_figures_to_compare_with():
    filed = YearlyAccounts(lambda symbol: _company(
        {"CommonStockSharesOutstanding": [_count("2026-09-30", 40), _count("2026-12-31", 50)],
         "WeightedAverageNumberOfDilutedSharesOutstanding": [{**_count("2026-12-31", 52), "start": "2026-10-01"}]},
        Revenues=[_entry(2026, 800)], RevenueFromContractWithCustomerExcludingAssessedTax=[_entry(2025, 700), _entry(2026, 600)],
        NetIncomeLoss=[_entry(2026, 90)], ProfitLoss=[_entry(2026, 99)],
    )).filed("AAA")
    assert filed.currency == "USD"
    assert filed.revenue == {date(2025, 12, 31): 700, date(2026, 12, 31): 800}  # all of it, not a part
    assert filed.net_income == {date(2026, 12, 31): 90}  # without the part that others own
    assert filed.share_counts == (50, 52)


def test_a_share_count_that_the_company_stopped_giving_is_left_out():
    old = {"CommonStockSharesOutstanding": [_count("2019-12-31", 40)]}
    assert YearlyAccounts(lambda symbol: _company(old)).filed("AAA").share_counts == ()


def test_ordinary_shares_of_a_company_abroad_are_not_compared_with_adrs():
    shares = {"CommonStockSharesOutstanding": [_count("2026-12-31", 800, "20-F")]}
    assert YearlyAccounts(lambda symbol: _company(shares)).filed("AAA").share_counts == ()


def test_no_figures_at_the_sec():
    filed = YearlyAccounts(lambda symbol: {}).filed("FUND")
    assert (filed.revenue, filed.net_income, filed.share_counts) == ({}, {}, ())


def test_a_bank_earns_more_than_its_contracts_with_customers():
    facts = _company({}, RevenueFromContractWithCustomerExcludingAssessedTax=[_entry(2026, 40)], RevenuesNetOfInterestExpense=[_entry(2026, 72)])
    assert YearlyAccounts(lambda symbol: facts).filed("BANK").revenue == {date(2026, 12, 31): 72}


def test_the_filed_operating_profit():
    facts = _company({}, OperatingIncomeLoss=[_entry(2026, 28)])
    assert YearlyAccounts(lambda symbol: facts).filed("AAA").operating_profit == {date(2026, 12, 31): 28}


def test_the_filed_operating_cash_flow():
    facts = _company({}, NetCashProvidedByUsedInOperatingActivities=[_entry(2026, 35)])
    assert YearlyAccounts(lambda symbol: facts).filed("AAA").operating_cash_flow == {date(2026, 12, 31): 35}


def _period(start, end, val, filed):
    return {"start": start, "end": end, "val": val, "form": "10-Q", "filed": filed}


def _nine_months(now, before):
    return [
        _period("2025-01-01", "2025-09-30", before, "2025-11-01"), _entry(2025, before + 25),
        _period("2026-01-01", "2026-09-30", now, "2026-11-01"),
    ]


def test_four_quarters_are_the_year_and_what_changed_since():
    filed = YearlyAccounts(lambda symbol: _company(
        {}, Revenues=_nine_months(90, 75), RevenueFromContractWithCustomerExcludingAssessedTax=_nine_months(60, 50),
        NetIncomeLoss=_nine_months(9, 6), NetCashProvidedByUsedInOperatingActivities=_nine_months(30, 20),
    )).filed("AAA")
    end = date(2026, 9, 30)
    assert filed.revenue[end] == 115  # 100 + 90 - 75, all of it and not the part from contracts
    assert (filed.net_income[end], filed.operating_cash_flow[end]) == (34, 55)
    assert filed.revenue[date(2025, 12, 31)] == 100


def test_the_newest_report_and_the_day_it_came():
    again = _period("2026-01-01", "2026-09-30", 9, "2027-11-01")  # repeated a year later
    filed = YearlyAccounts(lambda symbol: _company({}, NetIncomeLoss=[*_nine_months(9, 6), again])).filed("AAA")
    assert (filed.newest_period_end, filed.newest_filed_on) == (date(2026, 9, 30), date(2026, 11, 1))
    nothing = YearlyAccounts(lambda symbol: {}).filed("FUND")
    assert (nothing.newest_period_end, nothing.newest_filed_on) == (None, None)


def test_a_company_that_got_another_number_keeps_its_past(monkeypatch):
    import edgar
    from edgar.entity import entity_facts

    def filed(*values):
        return {"facts": {"us-gaap": {"Revenues": {"units": {"USD": [{"val": value} for value in values]}}}}}

    monkeypatch.setattr(EdgarSubclient, "init_identity", lambda self: True)
    monkeypatch.setattr(edgar, "Company", lambda number: SimpleNamespace(not_found=False, cik=number))
    monkeypatch.setattr(entity_facts, "download_company_facts_from_sec", lambda number: {2115436: filed(3), 34088: filed(1, 2)}[number])
    assert download_facts("XOM") == {"us-gaap": {"Revenues": {"units": {"USD": [{"val": 3}, {"val": 1}, {"val": 2}]}}}}
