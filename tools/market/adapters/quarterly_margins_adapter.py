"""What the margin cycle is made from: every quarter at the SEC, the price of each month, and today's market value."""
from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from core.company_data.models import Part
from core.data_health import watched
from core.equity_analytics.filed_facts import (
    BEFORE_TAX, COST_OF_SALES, DEPRECIATION, GROSS_PROFIT, INTEREST, NET_INCOME, OPERATING_PROFIT, QUARTER_DAYS, REVENUE,
    SAME_DAY, FiledAmount, last_four_quarters, latest_filed, quarters, read_amounts,
)
from core.equity_analytics.cyclical_footing import Accounts, Balance, Prices, Today
from core.equity_analytics.margin_cycle import Quarter
from tools.market.adapters.yearly_accounts_adapter import Facts, facts_from_sec
from tools.market.company_data.bootstrap import get_company_data
from tools.market.company_facts_source import read_company_facts
from tools.market.financials.adapters.edgar_subclient import EdgarSubclient, sec_numbers
from tools.market.ohlcv.adapters.yfinance_adapter import YFinanceOhlcvAdapter

CURRENCY = "USD"  # companies that file every quarter at the SEC do so in dollars, with a few exceptions
OIL_BOUGHT = "CostOfPurchasedOilAndGas"  # the cost of sales of COP and CVX is that of oil to resell, without what their own costs
EVERY_INTEREST = (*INTEREST, "InterestAndDebtExpense")
# A bank or an insurer: interest and claims are its business, so what is left before interest says nothing
FINANCIAL = ("InterestAndDividendIncomeOperating", "InterestExpenseDeposits", "RevenuesNetOfInterestExpense", "PremiumsEarnedNet")
SHARES = (
    "WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfShareOutstandingBasicAndDiluted",
    "WeightedAverageNumberOfSharesOutstandingBasic",
)
YEARS_BACK = 5
ANNOUNCED_WITHIN = timedelta(days=100)  # after the end of the quarter; a later report only repeats it for comparison


def quarters_of(facts: Facts, announced: Sequence[date] = ()) -> List[Quarter]:
    """`announced` are the days of the company's results. Its report follows days or weeks after them, and the price
    has moved by then."""
    def by_tag(tags: Sequence[str]) -> List[Dict[date, FiledAmount]]:
        return [quarters(amount for amount, _ in read_amounts(facts, tag, CURRENCY)) for tag in tags]

    def first(lines: Sequence[Dict[date, FiledAmount]], end: date) -> Optional[FiledAmount]:
        return next((line[end] for line in lines if end in line), None)

    revenues, gross, cost, net = (by_tag(tags) for tags in (REVENUE, GROSS_PROFIT, COST_OF_SALES, NET_INCOME))
    if OIL_BOUGHT in facts:
        cost = []
    operating = _operating_profits(by_tag)
    found = []
    for end in sorted({end for line in revenues for end in line}):
        # A tag for a part of the revenue is smaller than the one for all of it
        revenue = max((line[end] for line in revenues if end in line), key=lambda item: item.amount)
        profit, spent, left = first(gross, end), first(cost, end), first(net, end)
        gross_profit = profit.amount if profit else revenue.amount - spent.amount if spent else None
        found.append(Quarter(
            end, _known_on(end, revenue.filed, announced), revenue.amount, gross_profit, left.amount if left else None, operating.get(end),
        ))
    return found


def _known_on(end: date, filed: str, announced: Sequence[date]) -> Optional[date]:
    return min((day for day in (*announced, date.fromisoformat(filed)) if end < day <= end + ANNOUNCED_WITHIN), default=None)


def _operating_profits(by_tag: Callable[[Sequence[str]], List[Dict[date, FiledAmount]]]) -> Dict[date, Decimal]:
    """As filed, or else the profit before taxes with the interest put back: the one that reaches further, never both."""
    def joined(tags: Sequence[str]) -> Dict[date, Decimal]:
        return {end: item.amount for line in reversed(by_tag(tags)) for end, item in line.items()}

    filed, before_tax, interest = joined(OPERATING_PROFIT), joined(BEFORE_TAX), joined(EVERY_INTEREST)
    if filed and (not before_tax or max(filed) >= max(before_tax)):
        return filed
    return {end: amount + interest.get(end, Decimal(0)) for end, amount in before_tax.items()}


def balances_of(facts: Facts, announced: Sequence[date] = ()) -> List[Balance]:
    """Equity and shares as first filed. The average count of a quarter covers every share class, which the count at its
    end often does not; the last quarter has only that of the year."""
    def first_filed(tag: str, unit: str) -> List[FiledAmount]:
        return sorted((amount for amount, _ in read_amounts(facts, tag, unit)), key=lambda item: item.filed)

    counts = [
        item for tag in SHARES
        for item in sorted(first_filed(tag, "shares"), key=lambda item: item.is_year)
        if item.amount > 0 and (item.is_year or QUARTER_DAYS[0] <= item.days <= QUARTER_DAYS[1])
    ]
    found: Dict[date, Balance] = {}
    for equity in first_filed("StockholdersEquity", CURRENCY):
        count = next((item for item in counts if abs((item.end - equity.end).days) <= SAME_DAY), None)
        if count is not None and equity.end not in found:
            found[equity.end] = Balance(
                equity.end, _known_on(equity.end, equity.filed, announced), equity.amount, count.amount, date.fromisoformat(count.filed),
            )
    return sorted(found.values(), key=lambda item: item.end)


def yearly_profits_of(facts: Facts, newest: date) -> List[Optional[Decimal]]:
    """Before interest, taxes and depreciation, for the twelve months to `newest` and to the same day of the years before."""
    def line(tags: Sequence[str]) -> Dict[str, List[FiledAmount]]:
        return {tag: latest_filed(amount for amount, _ in read_amounts(facts, tag, CURRENCY)) for tag in tags}

    operating, before_tax, interest, depreciation = map(line, (OPERATING_PROFIT, BEFORE_TAX, EVERY_INTEREST, DEPRECIATION))

    def of_year(end: date) -> Optional[Decimal]:
        def amount(of: Dict[str, List[FiledAmount]]) -> Optional[Decimal]:
            return next((total.amount for total in last_four_quarters(of, end)), None)

        profit, worn = amount(operating), amount(depreciation)
        if profit is None and (left := amount(before_tax)) is not None:
            profit = left + (amount(interest) or Decimal(0))
        return None if profit is None or worn is None else profit + worn

    return [of_year(newest - timedelta(days=365 * back + back // 4)) for back in range(YEARS_BACK)]


@watched("equity.results_days", "symbol")
def results_days_from_sec(symbol: str) -> List[date]:
    """The day of every 8-K about results."""
    if not EdgarSubclient().init_identity():
        raise RuntimeError("no SEC identity")
    from edgar import Company

    lists = [Company(number).get_filings(form="8-K") for number in sec_numbers(symbol)]
    return [
        date.fromisoformat(str(day)) for filings in lists if filings
        for day, items in zip(filings.data["filing_date"].to_pylist(), filings.data["items"].to_pylist())
        if "2.02" in str(items or "")
    ]


class MarginCycleSource:
    """Implements MarginCycleSourcePort."""

    def __init__(
        self, facts: Callable[[str], Mapping[str, Mapping[str, Any]]] = facts_from_sec,
        results_days: Callable[[str], Sequence[date]] = results_days_from_sec, prices: Any = None,
    ) -> None:
        self._facts = facts
        self._results_days = results_days
        self._prices = prices or YFinanceOhlcvAdapter(raise_errors=True)

    def accounts(self, symbol: str) -> Accounts:
        facts = self._facts(symbol).get("us-gaap", {})
        found = quarters_of(facts)
        if not found:
            return Accounts([])
        if any(item.end >= found[-1].end - timedelta(days=400) for tag in FINANCIAL for item, _ in read_amounts(facts, tag, CURRENCY)):
            return Accounts([replace(item, operating_profit=None) for item in found])
        days = self._results_days(symbol)
        return Accounts(quarters_of(facts, days), balances_of(facts, days), yearly_profits_of(facts, found[-1].end))

    def prices(self, symbol: str) -> Prices:
        table = self._prices.fetch_history(symbol, period="max", interval="1mo", auto_adjust=False)
        splits = table["Stock Splits"] if "Stock Splits" in table else {}
        return Prices(
            {(day.year, day.month): Decimal(str(round(close, 4))) for day, close in table["Close"].dropna().items() if close > 0},
            tuple((day.date(), Decimal(str(ratio))) for day, ratio in splits.items() if ratio > 0),
        )

    def today(self, symbol: str) -> Optional[Today]:
        """Nothing when the accounts are in another currency than the share."""
        facts = read_company_facts(get_company_data().get(symbol, Part.PROFILE).content)
        value = facts.market_value
        if not value or value.currency != CURRENCY or facts.one_currency is False:
            return None
        net_debt = None if facts.total_debt is None or facts.cash is None else facts.total_debt - facts.cash
        return Today(value.amount, facts.price_to_book, net_debt)
