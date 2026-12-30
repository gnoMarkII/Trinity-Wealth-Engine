"""Adds up the last four quarters of a company's accounts.

Architecture Layer: core/company_data/ (Pure Domain)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SAME_QUARTER = 45  # days between the two statements of one quarter
SAME_END = 10
CENT = Decimal("0.01")

Figures = Mapping[str, Optional[Decimal]]
Table = Mapping[date, Mapping[str, Decimal]]  # by the end of each period; a line that the source leaves out is not there

SUMMED = (
    "total_revenue", "gross_profit", "operating_income", "operating_income_before_special_items", "ebit", "net_income",
    "operating_cash_flow", "capital_expenditure", "free_cash_flow", "depreciation", "stock_based_compensation",
    "amortization_of_intangibles", "acquisitions", "dividends_paid",
    "interest_expense",
)
# The source leaves these out for a company that has none
NONE_MEANS_ZERO = ("amortization_of_intangibles", "acquisitions")
# A quarter below zero is one that the source filled in with something else (SONY, TM), and a sum with it means nothing
NEVER_NEGATIVE = ("interest_expense",)
ALSO_IN_THE_NEWER = (
    "total_revenue", "operating_income", "net_income", "operating_cash_flow", "capital_expenditure", "depreciation",
)


@dataclass(frozen=True)
class AccountsPeriod:
    """Four quarters, or a year. Payments are positive numbers. None: the source does not say."""

    end: date
    figures: Figures

    @property
    def lacks_a_quarter(self) -> bool:
        return self.figures.get("net_income") is None or self.figures.get("operating_cash_flow") is None


def newest_four_quarters(income: Table, cash: Table) -> Optional[AccountsPeriod]:
    """None unless there are four that follow each other."""
    quarters = _by_quarter(income, cash)[:4]
    if len(quarters) < 4:
        return None
    ends = [end for end, _ in quarters]
    # Quarters of 12 to 16 weeks and years of 52 or 53 weeks are fine, a missing quarter is not
    gaps = [(newer - older).days for newer, older in zip(ends, ends[1:])]
    if any(not 70 <= gap <= 110 for gap in gaps) or not 250 <= (ends[0] - ends[3]).days <= 330:
        return None
    return add_up(ends[0], [figures for _, figures in quarters])


def _by_quarter(income: Table, cash: Table) -> List[Tuple[date, Mapping[str, Decimal]]]:
    """Newest first. The two statements of a quarter can have dates some days apart, so the nearest two go together."""
    near = sorted(
        ((abs((a - b).days), a, b) for a in income for b in cash if abs((a - b).days) <= SAME_QUARTER),
        key=lambda pair: (pair[0], -pair[1].toordinal(), -pair[2].toordinal()),
    )
    partner: Dict[date, date] = {}
    for _, a, b in near:
        if a not in partner and b not in partner.values():
            partner[a] = b
    # Depreciation can be in both; the cash flow statement has all of it
    quarters = [(end, {**figures, **(cash[partner[end]] if end in partner else {})}) for end, figures in income.items()]
    quarters += [(end, figures) for end, figures in cash.items() if end not in partner.values()]
    return sorted(quarters, key=lambda quarter: quarter[0], reverse=True)


def add_up(end: date, quarters: Sequence[Mapping[str, Decimal]]) -> AccountsPeriod:
    """Four quarters, or the one that holds all four. A line that one of them lacks has no sum: three quarters would
    be a quarter too little."""
    total: Dict[str, Optional[Decimal]] = {}
    for line in SUMMED:
        amounts = [_free_cash_flow(quarter) if line == "free_cash_flow" else quarter.get(line) for quarter in quarters]
        if line in NEVER_NEGATIVE and any(amount is not None and amount < 0 for amount in amounts):
            total[line] = None
        elif None not in amounts:
            total[line] = sum(amounts, Decimal(0)).quantize(CENT)
        else:
            total[line] = Decimal(0) if line in NONE_MEANS_ZERO and not any(a is not None for a in amounts) else None
    return AccountsPeriod(end, total)


def _free_cash_flow(quarter: Mapping[str, Decimal]) -> Optional[Decimal]:
    given, cash, spent = (quarter.get(line) for line in ("free_cash_flow", "operating_cash_flow", "capital_expenditure"))
    return given if given is not None else cash - spent if cash is not None and spent is not None else None


def total_of_the_source(income: Table, cash: Table, not_before: Optional[date]) -> Optional[AccountsPeriod]:
    """The last four quarters as the source adds them up itself. It has them even where it lacks one of the quarters
    (AMZN, second quarter of 2026) or does not have the newest one yet (NVDA, October 2026)."""
    if not income or not cash:
        return None
    end, cash_end = max(income), max(cash)
    if abs((end - cash_end).days) > SAME_END or not_before is not None and (not_before - end).days > SAME_END:
        return None  # older than the statements it would stand for
    return add_up(end, [{**income[end], **cash[cash_end]}])


def better_of(quarters: Optional[AccountsPeriod], total: Optional[AccountsPeriod]) -> Optional[AccountsPeriod]:
    """The sum of the quarters, or the total of the source where that is newer and has as much, or the sum has gaps."""
    if total is None or quarters is None or quarters.lacks_a_quarter:
        return total or quarters
    is_newer = (total.end - quarters.end).days > SAME_END
    has_as_much = all(total.figures[line] is not None or quarters.figures[line] is None for line in ALSO_IN_THE_NEWER)
    return total if is_newer and has_as_much else quarters


def growth_of_the_newest(income: Table) -> Optional[Dict[str, Any]]:
    """Revenue and profit of the newest one to four quarters against the same ones a year earlier, in percent. The
    source often leaves the older ones out; whether one quarter is enough is for the caller to say."""
    days = sorted((day for day, figures in income.items() if "total_revenue" in figures), reverse=True)
    count = min(4, len(days) - 4)
    pairs = [(income[days[i]], income[days[i + 4]]) for i in range(count)]
    if count < 1 or any(not 350 <= (days[i] - days[i + 4]).days <= 380 for i in range(count)):
        return None
    revenue = _growth(pairs, "total_revenue")
    if revenue is None:
        return None
    return {
        "revenue_growth_yoy_pct": revenue,
        "net_income_growth_yoy_pct": _growth(pairs, "net_income"),
        "quarters": count,
        "period_end": days[0].isoformat(),
    }


def _growth(pairs: Sequence[Tuple[Mapping[str, Decimal], Mapping[str, Decimal]]], line: str) -> Optional[float]:
    if any(line not in quarter for pair in pairs for quarter in pair):
        return None
    new, old = (sum((pair[i][line] for pair in pairs), Decimal(0)) for i in (0, 1))
    return float(((new - old) / old * 100).quantize(CENT)) if old > 0 else None


def a_newer_quarter_may_be_out(end: date, newest_known: Optional[date], today: date) -> bool:
    """Whether the company has filed, or may have filed, a quarter after `end`. Companies have 40 to 45 days for it."""
    if newest_known is not None and (newest_known - end).days > SAME_END:
        return True
    return today - end > timedelta(days=91 + 21)
