"""Reads up to ten years of the accounts of a company from all its yearly reports at the SEC."""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

from core.data_health import watched
from core.equity_analytics.advantage import YearOfAccounts
from tools.market.financials.adapters.edgar_subclient import EdgarSubclient

FORMS = ("10-K", "20-F", "40-F")
PROFIT = ("OperatingIncomeLoss", "ProfitLossFromOperatingActivities")
BEFORE_TAX = (
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
)
INTEREST = ("InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt")
REVENUE = (
    "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet", "SalesRevenueGoodsNet", "Revenue", "RevenueFromContractsWithCustomers",
)
CURRENT_LIABILITIES = ("LiabilitiesCurrent", "CurrentLiabilities")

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


def accounts_of(facts: Facts) -> List[YearOfAccounts]:
    currency = _currency(facts)
    assets = _yearly(facts, "Assets", currency)
    newest = sorted(assets)[-10:]
    profit = _first(facts, PROFIT, currency)
    before_tax, interest = _first(facts, BEFORE_TAX, currency), _first(facts, INTEREST, currency)
    before_interest = {end: before_tax[end] + interest[end] for end in before_tax.keys() & interest.keys()}
    # One way for all years, because a change of the way would look like a change of the profit
    if sum(end in before_interest for end in newest) > sum(end in profit for end in newest):
        profit = before_interest
    current = _first(facts, CURRENT_LIABILITIES, currency)
    # A tag for a part of the revenue is smaller than the one for all of it
    revenues = [_yearly(facts, tag, currency) for tag in REVENUE]
    years = [
        YearOfAccounts(end, profit.get(end), assets[end], current.get(end), max((r[end] for r in revenues if end in r), default=None))
        for end in sorted(assets)
    ]
    kept: List[YearOfAccounts] = []
    for year in years:
        if kept and (year.end - kept[-1].end).days <= SAME_YEAR_DAYS:
            # Often only one of the two dates has all the lines
            year = max(year, kept.pop(), key=_lines)
        kept.append(year)
    return kept


def _lines(year: YearOfAccounts) -> int:
    return sum(amount is not None for amount in (year.operating_profit, year.current_liabilities, year.revenue))


@watched("equity.yearly_accounts", "symbol")
def facts_from_sec(symbol: str) -> Mapping[str, Facts]:
    """Every figure of every report by standard. Megabytes for a large company, so it is not kept. Nothing for a fund
    or a company that files no figures; raises when the SEC does not answer."""
    if not EdgarSubclient().init_identity():
        raise RuntimeError("no SEC identity")
    from edgar import Company
    from edgar.entity.entity_facts import CompanyFactsNotFoundError, download_company_facts_from_sec

    company = Company(symbol.replace(".", "-"))
    if company.not_found:
        return {}
    try:
        return download_company_facts_from_sec(company.cik).get("facts") or {}
    except CompanyFactsNotFoundError:
        return {}


class YearlyAccounts:
    def __init__(self, facts: Callable[[str], Mapping[str, Facts]] = facts_from_sec) -> None:
        self._facts = facts

    def of(self, symbol: str) -> List[YearOfAccounts]:
        """Raises when the SEC does not answer. Companies abroad report under names of another standard."""
        found = self._facts(symbol)
        return accounts_of({**found.get("ifrs-full", {}), **found.get("us-gaap", {})})
