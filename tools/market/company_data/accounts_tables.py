"""Yahoo's statement tables under the app's own names of the lines."""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any, Callable, Dict, Mapping, Sequence, Tuple

import pandas as pd

from core.company_data.four_quarters import Table
from tools.market.company_facts_source import OPERATING_INCOME_BEFORE_SPECIAL

Line = Tuple[Sequence[str], Callable[[Decimal], Decimal]]  # the first of these names that has a figure, and its sign


def _as_it_is(amount: Decimal) -> Decimal:
    return amount


_DEPRECIATION: Line = (
    ("Depreciation And Amortization", "Depreciation & Amortization", "Depreciation Amortization Depletion", "Depreciation"), abs,
)
INCOME: Mapping[str, Line] = {
    "total_revenue": (("Total Revenue",), _as_it_is),
    "gross_profit": (("Gross Profit",), _as_it_is),
    "operating_income": (("Operating Income", "Total Operating Income As Reported"), _as_it_is),
    "operating_income_before_special_items": ((OPERATING_INCOME_BEFORE_SPECIAL,), _as_it_is),
    "ebit": (("EBIT", "Operating Income", "Total Operating Income As Reported"), _as_it_is),
    "net_income": (("Net Income", "Net Income Common Stockholders", "Net Income Loss"), _as_it_is),
    "depreciation": _DEPRECIATION,
    "interest_expense": (("Interest Expense", "Interest Expense Non Operating"), _as_it_is),
}
CASH_FLOW: Mapping[str, Line] = {
    "operating_cash_flow": (
        ("Operating Cash Flow", "Total Cash From Operating Activities", "Cash Flow From Continuing Operating Activities"), _as_it_is,
    ),
    "capital_expenditure": (("Capital Expenditure", "Capital Expenditures"), abs),
    "free_cash_flow": (("Free Cash Flow",), _as_it_is),
    "depreciation": _DEPRECIATION,
    "stock_based_compensation": (("Stock Based Compensation",), abs),
    "amortization_of_intangibles": (("Amortization Of Intangibles", "Amortization Cash Flow"), abs),
    "acquisitions": (("Purchase Of Business", "Net Business Purchase And Sale"), lambda amount: max(Decimal(0), -amount)),
    "dividends_paid": (("Common Stock Dividend Paid", "Cash Dividends Paid", "Dividends Paid"), abs),
}


def table_of(frame: Any, lines: Mapping[str, Line]) -> Table:
    """`frame` has one column a period; an empty table when there is none."""
    if not isinstance(frame, pd.DataFrame):
        return {}
    table: Dict[date, Dict[str, Decimal]] = {}
    for position, column in enumerate(frame.columns):
        day = pd.to_datetime(column, errors="coerce")
        if pd.isna(day) or day.date() in table:
            continue
        given = {
            name: Decimal(str(value)) for name, value in frame.iloc[:, position].items()
            if isinstance(value, (int, float)) and pd.notna(value) and abs(value) != float("inf")
        }
        table[day.date()] = {
            line: sign(given[name]) for line, (names, sign) in lines.items() if (name := next((n for n in names if n in given), None))
        }
    return table
