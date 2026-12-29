"""Reads up to ten years of the accounts of a company from all its yearly reports at the SEC."""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

from core.data_health import watched
from core.equity_analytics.advantage import FEWEST_YEARS, YearOfAccounts
from tools.market.financials.adapters.edgar_subclient import EdgarSubclient

FORMS = ("10-K", "20-F", "40-F")
PROFIT = ("OperatingIncomeLoss", "ProfitLossFromOperatingActivities")
BEFORE_TAX = (
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
)
INTEREST = ("InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt")
# For companies that leave the lines above out. What was paid in a year is close to what it cost.
OTHER_BEFORE_TAX = (*BEFORE_TAX, "ProfitLossBeforeTax")
OTHER_INTEREST = (*INTEREST, "InterestPaidNet", "InterestPaid", "FinanceCosts")
BESIDE_BUSINESS = ("InterestIncomeExpenseNonoperatingNet", "OtherNonoperatingIncomeExpense")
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
    reported = profit = _first(facts, PROFIT, currency)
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
