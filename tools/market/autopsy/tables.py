"""One period for each year of Yahoo's statement tables, whose dates may differ by some days."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, List, Optional

import pandas as pd

from tools.market.autopsy.models import FinancialAutopsyPeriod
from tools.market.company_facts_source import (
    FILED_OPERATING_INCOME,
    OPERATING_INCOME_BEFORE_SPECIAL,
    with_operating_income_as_filed,
    with_total_revenue,
    without_content_amortization,
)

SAME_YEAR_DAYS = 45
YEARS = 5
_DEPRECIATION = ("Depreciation And Amortization", "Depreciation & Amortization", "Depreciation Amortization Depletion", "Depreciation")
_LONG_TERM_DEBT = ("Long Term Debt And Capital Lease Obligation", "Long Term Debt", "Long Term Debt Noncurrent")
_SHORT_TERM_DEBT = ("Short Term Debt And Capital Lease Obligation", "Short Term Debt", "Current Debt", "Short Term Borrowings")


@dataclass(frozen=True)
class Tables:
    """Yahoo's tables: by year, by quarter, and its own total of the last four quarters."""

    income: Any = None
    cash_flow: Any = None
    balance_sheet: Any = None
    quarterly_income: Any = None
    quarterly_cash_flow: Any = None
    quarterly_balance_sheet: Any = None
    trailing_income: Any = None
    trailing_cash_flow: Any = None

    def put_right(self, market: str) -> Tables:
        """With the revenue that Yahoo no longer sends, and without the cost of films in the amortization."""
        income, quarterly, trailing = (
            with_total_revenue(table) for table in (self.income, self.quarterly_income, self.trailing_income)
        )
        cash_flow = without_content_amortization(self.cash_flow, income, self.balance_sheet)
        quarterly_cash_flow = without_content_amortization(self.quarterly_cash_flow, quarterly, self.balance_sheet)
        trailing_cash_flow = without_content_amortization(self.trailing_cash_flow, trailing, self.balance_sheet)
        if market == "US":  # Thai companies count other income and currency gains in theirs
            income, quarterly, trailing = (with_operating_income_as_filed(t) for t in (income, quarterly, trailing))
        return replace(
            self, income=income, cash_flow=cash_flow, quarterly_income=quarterly, quarterly_cash_flow=quarterly_cash_flow,
            trailing_income=trailing, trailing_cash_flow=trailing_cash_flow,
        )


def _to_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        if pd.isna(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def _first_figure(df: Any, col: Any, names: tuple[str, ...]) -> Optional[float]:
    for name in names:
        if name in df.index:
            v = _to_float(df.loc[name, col])
            if v is not None:
                return v
    return None


def _figure(df: Any, year_end: Any, *names: str) -> Optional[float]:
    """The first of these lines that has a figure, in the column nearest to the year end."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    nearest, days = None, SAME_YEAR_DAYS + 1
    try:
        end = pd.to_datetime(year_end)
        for col in df.columns:
            try:
                away = abs((pd.to_datetime(col) - end).days)
            except Exception:
                continue
            if away < days:
                nearest, days = col, away
    except Exception:
        pass
    if nearest is None and year_end in df.columns:
        nearest = year_end
    return None if nearest is None else _first_figure(df, nearest, names)


def year_ends(tables: Tables) -> List[Any]:
    """The newest years that any of the three tables has. Dates within 45 days are the same year."""
    ends = {
        col for df in (tables.income, tables.cash_flow, tables.balance_sheet)
        if isinstance(df, pd.DataFrame) and not df.empty for col in df.columns
    }
    kept: List[Any] = []
    for col in sorted(ends, key=pd.to_datetime, reverse=True):
        try:
            end = pd.to_datetime(col)
            is_new = not any(abs((pd.to_datetime(c) - end).days) <= SAME_YEAR_DAYS for c in kept)
        except Exception:
            is_new = col not in kept
        if is_new:
            kept.append(col)
    return kept[:YEARS]


def _day(col: Any) -> str:
    if hasattr(col, "strftime"):
        return col.strftime("%Y-%m-%d")
    try:
        return pd.to_datetime(col).strftime("%Y-%m-%d")
    except Exception:
        return str(col)[:10]


def _size(amount: Optional[float]) -> Optional[float]:
    return abs(amount) if amount is not None else None


def _total_debt(balance_sheet: Any, end: Any) -> Optional[float]:
    total = _figure(balance_sheet, end, "Total Debt", "Total Debt And Capital Lease Obligation")
    if total is not None:
        return total
    long_term, short_term = _figure(balance_sheet, end, *_LONG_TERM_DEBT), _figure(balance_sheet, end, *_SHORT_TERM_DEBT)
    if long_term is None and short_term is None:
        return None
    return (long_term or 0.0) + (short_term or 0.0)


def read_year(tables: Tables, end: Any) -> Optional[FinancialAutopsyPeriod]:
    """None where not one of the main figures is there."""
    income, cash_flow, balance_sheet = tables.income, tables.cash_flow, tables.balance_sheet
    free = _figure(cash_flow, end, "Free Cash Flow")
    operating = _figure(cash_flow, end, "Operating Cash Flow", "Total Cash From Operating Activities")
    spent = _figure(cash_flow, end, "Capital Expenditure", "Capital Expenditures")
    if free is None and operating is not None and spent is not None:
        free = operating - abs(spent)
    depreciation = _figure(cash_flow, end, *_DEPRECIATION)
    if depreciation is None:
        depreciation = _figure(income, end, *_DEPRECIATION)
    dividends = _figure(cash_flow, end, "Common Stock Dividend Paid", "Cash Dividends Paid", "Dividends Paid")
    bought = _figure(cash_flow, end, "Purchase Of Business", "Net Business Purchase And Sale")
    net_income = _figure(income, end, "Net Income", "Net Income Common Stockholders", "Net Income Loss")
    revenue = _figure(income, end, "Total Revenue")
    ebit = _figure(income, end, "EBIT", "Total Operating Income As Reported", "Operating Income")
    operating_income = _figure(income, end, "Operating Income", FILED_OPERATING_INCOME, "EBIT")
    debt, assets = _total_debt(balance_sheet, end), _figure(balance_sheet, end, "Total Assets", "Assets")

    main = (free, operating, spent, debt, revenue, net_income, dividends, ebit, operating_income, assets)
    if all(figure is None for figure in main):
        return None
    has_payout = dividends is not None and net_income is not None and net_income > 0
    return FinancialAutopsyPeriod(
        fiscal_period_end=_day(end),
        free_cash_flow=free,
        operating_cash_flow=operating,
        capital_expenditure=_size(spent),
        depreciation=_size(depreciation),
        total_debt=debt,
        total_revenue=revenue,
        net_income=net_income,
        dividends_paid=dividends,
        payout_ratio_pct=round((abs(dividends) / net_income) * 100.0, 2) if has_payout else None,
        ebit=ebit,
        operating_income=operating_income,
        operating_income_is_filed=(
            operating_income is not None and income is not None and OPERATING_INCOME_BEFORE_SPECIAL in income.index
        ),
        operating_income_before_special_items=_figure(income, end, OPERATING_INCOME_BEFORE_SPECIAL),
        interest_expense=_figure(income, end, "Interest Expense", "Interest Expense Non Operating"),
        # No substitutes: "Tax Effect Of Unusual Items" is not the provision and continuing-ops net
        # income is after tax; a missing pair falls back to the statutory rate downstream instead.
        tax_expense=_figure(income, end, "Tax Provision", "Income Tax Expense"),
        income_before_tax=_figure(income, end, "Pretax Income", "Income Before Tax"),
        gross_profit=_figure(income, end, "Gross Profit"),
        research_and_development=_figure(
            income, end, "Research And Development", "Research & Development", "ResearchAndDevelopmentExpense",
        ),
        selling_general_admin=_figure(
            income, end, "Selling General And Administration", "SG&A", "SellingGeneralAndAdministrativeExpense",
            "Selling General and Administrative",
        ),
        total_assets=assets,
        current_assets=_figure(balance_sheet, end, "Current Assets", "Total Current Assets", "Assets Current"),
        current_liabilities=_figure(balance_sheet, end, "Current Liabilities", "Total Current Liabilities", "Liabilities Current"),
        long_term_debt=_figure(balance_sheet, end, *_LONG_TERM_DEBT),
        stockholders_equity=_figure(
            balance_sheet, end, "Stockholders Equity", "Total Stockholder Equity", "Common Stock Equity",
            "Total Equity Gross Minority Interest",
        ),
        cash_and_equivalents=_figure(
            balance_sheet, end, "Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents",
        ),
        minority_interest=_figure(balance_sheet, end, "Minority Interest"),
        goodwill=_figure(balance_sheet, end, "Goodwill"),
        other_intangible_assets=_figure(balance_sheet, end, "Other Intangible Assets"),
        stock_based_compensation=_size(_figure(cash_flow, end, "Stock Based Compensation")),
        amortization_of_intangibles=_size(_figure(cash_flow, end, "Amortization Of Intangibles", "Amortization Cash Flow")),
        acquisitions=max(0.0, -bought) if bought is not None else None,
        inventory=_figure(balance_sheet, end, "Inventory"),
        # "Common Stock" is the par-value dollar line, not a share count.
        shares_outstanding=_figure(balance_sheet, end, "Ordinary Shares Number", "Share Issued"),
        source_tier="primary_best_effort",
        period_type="annual",
    )
