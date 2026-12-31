"""The only place that reads Yahoo's own names for a company's value, share count, debt, cash, price ratios,
total revenue and operating profit.

A test keeps those names out of every other file (tests/architecture/test_company_facts_entrance.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping, Optional

import pandas as pd

from core.company_data.four_quarters import AccountsPeriod
from core.company_data.models import CompanyAnswer, Part
from core.equity_analytics.company_facts import CompanyFacts, Money, equity_of_common_holders, return_on_equity_pct
from tools.market.company_data.bootstrap import get_company_data

FILED_OPERATING_INCOME = "Total Operating Income As Reported"
OPERATING_INCOME_BEFORE_SPECIAL = "Operating Income Before Special Items"

# Money in the accounts' currency.
INFO_MONEY_FIELDS: tuple[str, ...] = (
    "freeCashflow",
    "operatingCashflow",
    "totalDebt",
    "totalCash",
    "ebitda",
    "totalRevenue",
    "grossProfits",
    "netIncomeToCommon",
    "interestExpense",
    "totalStockholderEquity",
    "stockholderEquity",
)

# Yahoo builds these from mixed-currency inputs when the two currencies differ
# (observed: TSM EV/EBITDA 3.3x, SONY 0.3x, PTTEP 85x).
INFO_MIXED_CURRENCY_FIELDS: tuple[str, ...] = (
    "enterpriseValue",
    "enterpriseToEbitda",
    "enterpriseToRevenue",
    "priceToBook",
    "bookValue",
    "totalCashPerShare",
    "revenuePerShare",
)


def get_company_info(provider_symbol: str) -> dict:
    """Yahoo's company data for readers of what hardly changes, such as the business: it may be of an earlier day."""
    return get_company_data().get(provider_symbol, Part.PROFILE).content


def note_when_old(company: CompanyAnswer) -> list[str]:
    """A line for a text made from it, or none."""
    return [f"> ดึงข้อมูลบริษัทใหม่ไม่ได้ ทุกค่านอกจากราคาปัจจุบันเป็นของวันที่ {company.day}"] if company.is_old else []


def read_company_facts(info: Mapping[str, Any], trading_currency: Optional[str] = None) -> CompanyFacts:
    """Read a company's or a screener row's raw fields; `trading_currency` is used when the row has none."""
    trading = info.get("currency") or trading_currency
    # The plain count is that of one share class; companies with several, such as GOOGL, have up to twice as many
    shares = _positive(info.get("impliedSharesOutstanding")) or _positive(info.get("sharesOutstanding"))
    value = _positive(info.get("marketCap"))
    accounts = info.get("financialCurrency")
    two_currencies = bool(trading and accounts and trading != accounts)
    dividend = _number(info.get("dividendRate"))
    paid = _number(info.get("trailingAnnualDividendRate"))
    if not dividend and (not paid or not two_currencies):
        dividend = paid
    return CompanyFacts(
        trading_currency=trading,
        quoted_accounts_currency=accounts,
        whole_company_shares=shares,
        market_value=Money(value, trading) if value is not None and trading else None,
        total_debt=_number(info.get("totalDebt")),
        cash=_number(info.get("totalCash")),
        ebitda=_number(info.get("ebitda")),
        latest_quarter=_day(info.get("mostRecentQuarter")),
        trailing_net_income=_number(info.get("netIncomeToCommon")),
        trailing_eps=_first(info, "trailingEps", "epsTrailingTwelveMonths"),
        forward_eps=_number(info.get("forwardEps")),
        book_value_per_share=_number(info.get("bookValue")),
        trailing_pe=_first(info, "trailingPE", "peRatio"),
        forward_pe=_number(info.get("forwardPE")),
        price_to_book=_number(info.get("priceToBook")),
        debt_to_equity_pct=_number(info.get("debtToEquity")),
        dividend_per_share=dividend,
        trailing_dividend_yield=None if two_currencies else _number(info.get("trailingAnnualDividendYield")),
    )


def with_total_revenue(income: Any) -> Any:
    """Yahoo's income table (one column a period) with the line "Total Revenue", which Yahoo stopped sending in 2026.

    "Operating Revenue" is not the same: for some companies it leaves a part out, or is before discounts (V: 58.5
    instead of 45.9 billion). The total is what the other lines add up to, as they do in the reports filed at the SEC.
    """
    if income is None or getattr(income, "empty", True):
        return income

    def line(name: str) -> list[Optional[Decimal]]:
        return [_number(value) for value in income.loc[name]] if name in income.index else [None] * len(income.columns)

    gross, cost = line("Gross Profit"), line("Cost Of Revenue")
    # Without a cost of revenue in any period, the operating expenses are all the costs
    all_in_expenses = not any(value is not None for value in (*gross, *cost))
    parts = zip(line("Operating Income"), line("Operating Expense")) if all_in_expenses else zip(gross, cost)
    totals = [
        given if given is not None else a + b if a is not None and b is not None else None
        for given, (a, b) in zip(line("Total Revenue"), parts)
    ]
    # Banks and insurers have no such lines. For others a period without them, often the oldest, takes the operating
    # revenue only where that is the total in every other period: mixing the two would look like growth.
    operating = line("Operating Revenue")
    same = all(abs(o - t) <= abs(t) / 100 for o, t in zip(operating, totals) if o is not None and t is not None)
    out = income.copy()
    out.loc["Total Revenue"] = [
        float(value) if (value := total if total is not None else o if same else None) is not None else float("nan")
        for total, o in zip(totals, operating)
    ]
    return out


def with_operating_income_as_filed(income: Any) -> Any:
    """Yahoo's income table with "Operating Income" as the company reported it: Yahoo's own line of that name leaves
    out special charges such as lawsuits and restructuring (V: 29.9 instead of 28.1 billion). That one is kept as
    "Operating Income Before Special Items". Unchanged for a company that reports none, such as DIS, PFE and XOM, and
    where Yahoo has it for some periods only (PBR): one kind in one period and the other in the next would look like
    growth."""
    if income is None or getattr(income, "empty", True) or FILED_OPERATING_INCOME not in income.index:
        return income
    filed = [_number(value) for value in income.loc[FILED_OPERATING_INCOME]]
    own = [_number(value) for value in income.loc["Operating Income"]] if "Operating Income" in income.index else [None] * len(filed)
    if all(value is None for value in filed) or any(f is None and o is not None for f, o in zip(filed, own)):
        return income
    out = income.copy()
    out.loc["Operating Income"] = [float("nan") if f is None else float(f) for f in filed]
    out.loc[OPERATING_INCOME_BEFORE_SPECIAL] = [float("nan") if o is None else float(o) for o in own]
    return out


def without_content_amortization(cashflow: Any, income: Any, balance_sheet: Any) -> Any:
    """Yahoo's cash flow table without the cost of films and series, which Yahoo files as amortization of intangibles
    (NFLX: 16.8 instead of 0.3 billion of depreciation a year). It is a running cost of the business."""
    names = ("Depreciation", "Amortization Of Intangibles")
    if cashflow is None or getattr(cashflow, "empty", True) or any(name not in cashflow.index for name in names):
        return cashflow
    # Amortization of what was bought comes with acquisitions, and those leave goodwill
    goodwill = _latest(balance_sheet, "Goodwill") or Decimal(0)
    in_income = "Depreciation And Amortization In Income Statement"
    out = cashflow.copy()
    for column in cashflow.columns:
        depreciation, amortization = (_number(cashflow.at[name, column]) for name in names)
        if depreciation is None or amortization is None or amortization <= depreciation:
            continue
        reported = None
        if income is not None and in_income in getattr(income, "index", ()) and column in income.columns:
            reported = _number(income.at[in_income, column])
        # WBD bought much too, but its depreciation already is all that the company reports
        is_all = reported is not None and abs(depreciation - reported) <= abs(reported) / 100
        if goodwill < amortization or is_all:
            for name in ("Depreciation And Amortization", "Depreciation Amortization Depletion"):
                if name in out.index:
                    out.at[name, column] = float(depreciation)
            for name in ("Amortization Of Intangibles", "Amortization Cash Flow"):
                if name in out.index:
                    out.at[name, column] = float("nan")
    return out


def debt_with_leases(year_end_debt: Optional[float], facts: CompanyFacts, quarterly_balance_sheet: Any) -> Optional[float]:
    """The debt of the balance sheet table plus the leases that the table leaves out for some companies (MSFT: 57
    instead of 129 billion). The share left out is measured in the newest quarter, where the full debt is known."""
    if year_end_debt is None or facts.total_debt is None or facts.latest_quarter is None:
        return year_end_debt
    if quarterly_balance_sheet is None or getattr(quarterly_balance_sheet, "empty", True) or "Total Debt" not in quarterly_balance_sheet.index:
        return year_end_debt
    for column, value in quarterly_balance_sheet.loc["Total Debt"].items():
        in_table = _number(value)
        # Another quarter has another debt, which says nothing about leases
        if in_table and in_table > 0 and abs((pd.Timestamp(column).date() - facts.latest_quarter).days) <= 10:
            return float(Decimal(str(year_end_debt)) * max(Decimal(1), facts.total_debt / in_table))
    return year_end_debt


@dataclass(frozen=True)
class CommonEquity:
    """What the holders of common stock own by the newest balance sheet, and what was earned on it, in percent a year."""

    amount: Optional[Decimal] = None
    day: Optional[date] = None
    return_pct: Optional[Decimal] = None  # the last four quarters
    average_return_pct: Optional[Decimal] = None  # the last three business years


def read_common_equity(
    quarterly_balance_sheet: Any, balance_sheet: Any, income: Any, currencies: Optional[Mapping[str, str]],
    currency: Optional[str], four_quarters: Optional[AccountsPeriod] = None,
) -> CommonEquity:
    # Another currency in one of the periods would be converted at the wrong rate
    def columns(table: Any) -> list[tuple[date, Any]]:
        if table is None or getattr(table, "empty", True):
            return []
        dated = [(pd.Timestamp(column).date(), table[column]) for column in table.columns]
        return [(day, lines) for day, lines in dated if (currencies or {}).get(day.isoformat(), currency) == currency]

    coupon, on_preferred = "Otherunder Preferred Stock Dividend", "Preferred Stock Dividends"
    paid = _latest(income, coupon)
    equity: dict[date, Decimal] = {}
    without_preferred: set[date] = set()
    for day, sheet in (*columns(balance_sheet), *columns(quarterly_balance_sheet)):
        amount = equity_of_common_holders(
            _number(sheet.get("Common Stock Equity")), _number(sheet.get("Other Equity Interest")), paid,
        )
        if amount is not None:
            equity[day] = amount
            if _positive(sheet.get("Preferred Stock Equity")):
                without_preferred.add(day)
    if not equity:
        return CommonEquity()

    def earned(
        profit: Optional[Decimal], on_bonds: Optional[Decimal], dividend: Optional[Decimal], end: date,
    ) -> Optional[Decimal]:
        year_before = min(equity, key=lambda day: abs((end - day).days - 365))
        if end not in equity or abs((end - year_before).days - 365) > 20:
            return None
        # The preferred stock of BBD is part of that equity, and so is what it earned
        paid_to_others = (on_bonds or Decimal(0)) + ((dividend or Decimal(0)) if end in without_preferred else Decimal(0))
        return return_on_equity_pct(profit, paid_to_others, equity[year_before], equity[end])

    newest = max(equity)
    trailing = earned(
        four_quarters.figures.get("net_income"), paid, _latest(income, on_preferred), four_quarters.end,
    ) if four_quarters else None
    years = [
        earned(_number(lines.get("Net Income")), _number(lines.get(coupon)), _number(lines.get(on_preferred)), day)
        for day, lines in sorted(columns(income), key=lambda found: found[0], reverse=True)[:3]
    ]
    whole = [year for year in years if year is not None]
    return CommonEquity(equity[newest], newest, trailing, sum(whole) / 3 if len(whole) == 3 else None)


def _latest(table: Any, name: str) -> Optional[Decimal]:
    if table is None or getattr(table, "empty", True) or name not in table.index:
        return None
    return next((value for value in map(_number, table.loc[name]) if value is not None), None)


def _first(info: Mapping[str, Any], *names: str) -> Optional[Decimal]:
    return next((number for name in names if (number := _number(info.get(name))) is not None), None)


def _day(epoch: Any) -> Optional[date]:
    seconds = _number(epoch)
    return datetime.fromtimestamp(int(seconds), timezone.utc).date() if seconds else None


def _positive(value: Any) -> Optional[Decimal]:
    number = _number(value)
    return number if number is not None and number > 0 else None


def _number(value: Any) -> Optional[Decimal]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return None
    return number if number.is_finite() else None
