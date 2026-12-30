"""The only place that reads Yahoo's own names for a company's value, share count, debt, cash, price ratios,
total revenue and operating profit.

A test keeps those names out of every other file (tests/architecture/test_company_facts_entrance.py).
"""
from __future__ import annotations

import time
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping, Optional

import pandas as pd

from core.equity_analytics.company_facts import CompanyFacts, Money
from tools.market.core import _yf_info
from tools.market.yahoo_session import is_whole_info

_INFO_CACHE: dict[str, tuple[dict, float]] = {}
_INFO_ERROR_CACHE: dict[str, float] = {}
_INFO_SUCCESS_TTL_SECONDS = 6 * 3600
_INFO_ERROR_TTL_SECONDS = 60.0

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
    """Yahoo's company data, one copy for the stock page, its peers and the arena."""
    now = time.time()
    if provider_symbol in _INFO_CACHE:
        info, ts = _INFO_CACHE[provider_symbol]
        if now - ts < _INFO_SUCCESS_TTL_SECONDS:
            return info
        _INFO_CACHE.pop(provider_symbol, None)

    failed_at = _INFO_ERROR_CACHE.get(provider_symbol)
    if failed_at is not None:
        if now - failed_at < _INFO_ERROR_TTL_SECONDS:
            raise RuntimeError(f"cached failure for {provider_symbol}")
        _INFO_ERROR_CACHE.pop(provider_symbol, None)

    try:
        info = _yf_info(provider_symbol)
    except Exception:
        _INFO_ERROR_CACHE[provider_symbol] = now
        raise

    if is_whole_info(info):
        _INFO_CACHE[provider_symbol] = (info, now)
    return info


def read_company_facts(info: Mapping[str, Any], trading_currency: Optional[str] = None) -> CompanyFacts:
    """Read a company's or a screener row's raw fields; `trading_currency` is used when the row has none."""
    trading = info.get("currency") or trading_currency
    # The plain count is that of one share class; companies with several, such as GOOGL, have up to twice as many
    shares = _positive(info.get("impliedSharesOutstanding")) or _positive(info.get("sharesOutstanding"))
    value = _positive(info.get("marketCap"))
    return CompanyFacts(
        trading_currency=trading,
        quoted_accounts_currency=info.get("financialCurrency"),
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
