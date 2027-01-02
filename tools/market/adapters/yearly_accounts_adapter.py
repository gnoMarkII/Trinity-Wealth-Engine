"""Reads up to ten years of the accounts of a company from all its yearly reports at the SEC."""
from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

from core.data_health import watched
from core.equity_analytics.advantage import FEWEST_YEARS, YearOfAccounts
from core.equity_analytics.filed_facts import (
    BEFORE_TAX, INTEREST, NET_INCOME, OPERATING_CASH_FLOW, OPERATING_PROFIT, REVENUE, TOTAL_REVENUE,
    last_four_quarters, latest_filed, read_amounts,
)
from core.equity_analytics.second_source import FiledFigures
from tools.market.financials.adapters.edgar_subclient import EdgarSubclient, sec_numbers

FORMS = ("10-K", "20-F", "40-F")
# For companies that leave the lines above out. What was paid in a year is close to what it cost.
OTHER_BEFORE_TAX = (*BEFORE_TAX, "ProfitLossBeforeTax")
OTHER_INTEREST = (*INTEREST, "InterestPaidNet", "InterestPaid", "FinanceCosts")
BESIDE_BUSINESS = ("InterestIncomeExpenseNonoperatingNet", "OtherNonoperatingIncomeExpense")
SHARE_COUNTS = (
    "EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding",
    "WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic",
)
CURRENT_LIABILITIES = ("LiabilitiesCurrent", "CurrentLiabilities")

RECENT_COUNT_DAYS = 200  # before the newest accounts; companies stop giving a count when they add a share class
RECENT_QUARTERS = timedelta(days=300)  # what is in use can be some quarters behind
SAME_YEAR_DAYS = 60  # some reports give the end of one year as December 31 and as the Sunday near it

Facts = Mapping[str, Mapping[str, Any]]  # tag -> what the SEC says about it
Yearly = Dict[date, Decimal]


def _yearly(facts: Facts, tag: str, currency: str) -> Yearly:
    """The amount of each full year, or at the end of it. A later report has the last word."""
    found: Dict[date, Tuple[str, Decimal]] = {}
    for entry in facts.get(tag, {}).get("units", {}).get(currency, ()):
        if str(entry.get("form", "")).split("/")[0] not in FORMS or entry.get("val") is None:
            continue
        end = date.fromisoformat(entry["end"])
        if "start" in entry and not 340 < (end - date.fromisoformat(entry["start"])).days < 380:
            continue
        filed = str(entry.get("filed", ""))
        if end not in found or filed >= found[end][0]:
            found[end] = (filed, Decimal(str(entry["val"])))
    return {end: amount for end, (_, amount) in found.items()}


def _first(facts: Facts, tags: Sequence[str], currency: str) -> Yearly:
    """Companies change the tag of a line over the years, so each year takes the first tag that has it."""
    found: Yearly = {}
    for tag in reversed(tags):
        found.update(_yearly(facts, tag, currency))
    return found


def _currency(facts: Facts) -> str:
    """Some companies add a translation of their latest year into dollars, so the currency with most years counts."""
    units = facts.get("Assets", {}).get("units", {})
    return max(sorted(units), key=lambda unit: len(_yearly(facts, "Assets", unit)), default="")


def _before_interest(facts: Facts, before_tax: Sequence[str], interest: Sequence[str], currency: str) -> Yearly:
    profit, cost = _first(facts, before_tax, currency), _first(facts, interest, currency)
    return {end: profit[end] + cost[end] for end in profit.keys() & cost.keys()}


def _gross_less_selling(facts: Facts, currency: str) -> Yearly:
    """Gross profit less selling and administration, for the years where interest and other items outside the business
    explain all of the rest down to the profit before tax. So no large cost of another kind is left out, though a charge
    that a company counts among the other items can be. Reports differ in the sign of the two, so any sign will do."""
    gross, selling = _yearly(facts, "GrossProfit", currency), _yearly(facts, "SellingGeneralAndAdministrativeExpense", currency)
    before_tax = _first(facts, OTHER_BEFORE_TAX, currency)
    interest, other = (_yearly(facts, tag, currency) for tag in BESIDE_BUSINESS)
    found: Yearly = {}
    for end in gross.keys() & selling.keys() & before_tax.keys():
        profit = gross[end] - selling[end]
        rest, a, b = abs(before_tax[end] - profit), interest.get(end, Decimal(0)), other.get(end, Decimal(0))
        if min(abs(rest - abs(a + b)), abs(rest - abs(a - b))) <= abs(profit) / 100:
            found[end] = profit
    return found


def _named_by_its_start(facts: Facts, currency: str) -> bool:
    """Whether a year that ends in January or February has the name of the year before. Companies differ, so the
    reports decide; most of them, because the SEC has some years wrong."""
    latest: Dict[str, Tuple[date, int]] = {}  # of each report, which also gives earlier years under its own name
    for entry in facts.get("Assets", {}).get("units", {}).get(currency, ()):
        if str(entry.get("form", "")).split("/")[0] in FORMS and entry.get("fy"):
            report, end = str(entry.get("accn", "")), date.fromisoformat(entry["end"])
            latest[report] = max(latest.get(report, (end, entry["fy"])), (end, entry["fy"]))
    before = [name < end.year for end, name in latest.values() if end.month <= 2]
    return sum(before) * 2 > len(before)


def _fiscal_year(end: date, named_by_its_start: bool) -> int:
    """A year that ends in the first days of January is the one before in any case."""
    return end.year - 1 if end.month == 1 and end.day < 15 or end.month <= 2 and named_by_its_start else end.year


def accounts_of(facts: Facts) -> List[YearOfAccounts]:
    currency = _currency(facts)
    assets = _yearly(facts, "Assets", currency)
    newest = sorted(assets)[-10:]
    reported = profit = _first(facts, OPERATING_PROFIT, currency)
    before_interest = _before_interest(facts, BEFORE_TAX, INTEREST, currency)
    # One way for all years, because a change of the way would look like a change of the profit
    if sum(end in before_interest for end in newest) > sum(end in profit for end in newest):
        profit = before_interest
    if newest and (newest[-1] not in profit or sum(end in profit for end in newest) < FEWEST_YEARS):
        for other in (_gross_less_selling(facts, currency), _before_interest(facts, OTHER_BEFORE_TAX, OTHER_INTEREST, currency)):
            if newest[-1] in other and sum(end in other for end in newest) >= FEWEST_YEARS:
                profit = other
                break
    current = _first(facts, CURRENT_LIABILITIES, currency)
    # A tag for a part of the revenue is smaller than the one for all of it
    revenues = [_yearly(facts, tag, currency) for tag in REVENUE]
    goodwill, named_by_its_start = _yearly(facts, "Goodwill", currency), _named_by_its_start(facts, currency)
    years = [
        YearOfAccounts(
            end, profit.get(end), assets[end], current.get(end), max((r[end] for r in revenues if end in r), default=None),
            goodwill.get(end), _fiscal_year(end, named_by_its_start), profit is not reported and end in profit,
        )
        for end in sorted(assets)
    ]
    kept: List[YearOfAccounts] = []
    for year in years:
        if kept and (year.end - kept[-1].end).days <= SAME_YEAR_DAYS:
            # Often only one of the two dates has all the lines
            year = max(year, kept.pop(), key=_lines)
        kept.append(year)
    return kept


def _share_counts(facts: Facts, accounts_at: date) -> Tuple[Decimal, ...]:
    """The newest count of each kind. None for a company abroad, whose reports count ordinary shares, not ADRs."""
    newest = []
    for tag in SHARE_COUNTS:
        entries = [
            (date.fromisoformat(e["end"]), str(e.get("filed", "")), str(e.get("start", "")), str(e.get("form", "")), Decimal(str(e["val"])))
            for e in facts.get(tag, {}).get("units", {}).get("shares", ()) if e.get("val")
        ]
        if entries and (accounts_at - max(entries)[0]).days <= RECENT_COUNT_DAYS:
            newest.append(max(entries))
    if not newest or max(newest)[3].split("/")[0] in ("20-F", "40-F", "6-K"):
        return ()
    return tuple(count for *_, count in newest)


def _by_four_quarters(facts: Facts, tags: Sequence[str], currency: str, ends: Sequence[date]) -> Yearly:
    line = {tag: latest_filed(amount for amount, _ in read_amounts(facts, tag, currency)) for tag in tags}
    totals = {end: [total.amount for total in last_four_quarters(line, end)] for end in ends}
    # A part of the revenue is smaller than all of it; of the other lines the first name is the right one
    return {end: max(found) if tags is TOTAL_REVENUE else found[0] for end, found in totals.items() if found}


def filed_figures(facts: Facts) -> FiledFigures:
    currency = _currency(facts)
    filed_on: Dict[date, str] = {}  # the end of each period, and when it was first reported
    for tag in NET_INCOME:
        for amount, _ in read_amounts(facts, tag, currency):
            if amount.start:
                filed_on[amount.end] = min(filed_on.get(amount.end, amount.filed), amount.filed)
    newest = max(filed_on, default=None)
    ends = [end for end in filed_on if newest - end <= RECENT_QUARTERS]
    revenue: Yearly = {}
    for tag in TOTAL_REVENUE:
        for end, amount in _yearly(facts, tag, currency).items():
            revenue[end] = max(amount, revenue.get(end, amount))  # a part of the revenue is smaller than all of it
    accounts_at = max((date.fromisoformat(e["end"]) for e in facts.get("Assets", {}).get("units", {}).get(currency, ())), default=date.min)

    def amounts(tags: Sequence[str], years: Yearly) -> Yearly:
        return {**_by_four_quarters(facts, tags, currency, ends), **years}

    return FiledFigures(
        currency, amounts(TOTAL_REVENUE, revenue), amounts(NET_INCOME, _first(facts, NET_INCOME, currency)),
        _share_counts(facts, accounts_at),
        operating_profit=amounts(OPERATING_PROFIT, _first(facts, OPERATING_PROFIT, currency)),
        operating_cash_flow=amounts(OPERATING_CASH_FLOW, _first(facts, OPERATING_CASH_FLOW, currency)),
        newest_period_end=newest,
        newest_filed_on=date.fromisoformat(filed_on[newest]) if newest and filed_on[newest] else None,
    )


def _lines(year: YearOfAccounts) -> int:
    return sum(amount is not None for amount in (year.operating_profit, year.current_liabilities, year.revenue))


def download_facts(symbol: str) -> Mapping[str, Facts]:
    """Every figure of every report by standard. Megabytes for a large company, so it is not kept. Nothing for a fund
    or a company that files no figures; raises when the SEC does not answer."""
    if not EdgarSubclient().init_identity():
        raise RuntimeError("no SEC identity")
    from edgar import Company
    from edgar.entity.entity_facts import CompanyFactsNotFoundError, download_company_facts_from_sec

    found: List[Mapping[str, Facts]] = []
    for number in sec_numbers(symbol):
        company = Company(number)
        if company.not_found:
            continue
        try:
            found.append(download_company_facts_from_sec(company.cik).get("facts") or {})
        except CompanyFactsNotFoundError:
            continue
    return found[0] if len(found) == 1 else _joined(found)


def _joined(parts: Sequence[Mapping[str, Facts]]) -> Dict[str, Facts]:
    """The figures of one company that it filed under several numbers."""
    joined: Dict[str, Dict[str, Any]] = {}
    for facts in parts:
        for standard, lines in facts.items():
            for tag, line in lines.items():
                units = joined.setdefault(standard, {}).setdefault(tag, {"units": {}})["units"]
                for unit, entries in line.get("units", {}).items():
                    units[unit] = [*units.get(unit, ()), *entries]
    return joined


@watched("equity.yearly_accounts", "symbol")
def facts_from_sec(symbol: str) -> Mapping[str, Facts]:
    return download_facts(symbol)


class YearlyAccounts:
    def __init__(self, facts: Callable[[str], Mapping[str, Facts]] = facts_from_sec) -> None:
        self._facts = facts

    def of(self, symbol: str) -> List[YearOfAccounts]:
        """Raises when the SEC does not answer. Companies abroad report under names of another standard."""
        found = self._facts(symbol)
        return accounts_of({**found.get("ifrs-full", {}), **found.get("us-gaap", {})})

    def filed(self, symbol: str) -> FiledFigures:
        """Raises when the SEC does not answer."""
        found = self._facts(symbol)
        return filed_figures({**found.get("dei", {}), **found.get("ifrs-full", {}), **found.get("us-gaap", {})})
