"""The growth of the first year in bad, middle and good times, and how it slows down after that."""
from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import List, Tuple

from tools.market.forward_dcf.inputs import ForwardInputs

MAX_YEAR1_GROWTH = 0.20


@dataclass(frozen=True)
class FirstYearGrowth:
    """Fractions; always bear < base < bull."""

    bear: float
    base: float
    bull: float
    flag: str


def _faded_growth_index(year1_growth: Decimal, terminal_growth: Decimal) -> List[Decimal]:
    """Cumulative growth index for years 1..5: years 1-2 at the year-1 rate, then a linear fade
    so that year 5 grows at the terminal rate (no 5-year plateau at a near-term rate)."""
    step = (year1_growth - terminal_growth) / Decimal("3")
    rates = [
        year1_growth,
        year1_growth,
        year1_growth - step,
        year1_growth - (Decimal("2") * step),
        terminal_growth,
    ]
    index: List[Decimal] = []
    level = Decimal("1")
    for r in rates:
        level = level * (Decimal("1") + r)
        index.append(level)
    return index


def _base_growth(given: ForwardInputs) -> Tuple[float, str]:
    """Analyst revenue consensus first: a forward/trailing EPS ratio explodes whenever trailing EPS is
    depressed by one-offs."""
    consensus, forward, trailing = given.consensus_revenue_growth_pct, given.forward_eps, given.trailing_eps
    if consensus is not None and math.isfinite(consensus):
        return max(-0.10, min(MAX_YEAR1_GROWTH, consensus / 100.0)), "revenue_consensus_base_growth:dcf"
    if forward is not None and trailing is not None and trailing != 0 and abs(trailing) > 0.01:
        yoy_eps_growth = (forward - trailing) / abs(trailing)
        return max(-0.10, min(MAX_YEAR1_GROWTH, yoy_eps_growth)), "eps_proxy_base_growth:dcf"
    return 0.05, "generic_base_growth_assumption:dcf"


def first_year_growth(given: ForwardInputs) -> FirstYearGrowth:
    base, flag = _base_growth(given)
    past = (given.fcf_cagr_3y / 100.0) if (given.fcf_cagr_3y is not None and given.fcf_cagr_3y > 0) else None
    if past is not None:
        bull = max(base + 0.03, min(MAX_YEAR1_GROWTH + 0.05, max(base * 1.25, past)))
    else:
        bull = max(base + 0.03, base * 1.25 if base > 0 else base + 0.05)
    bear = max(-0.15, min(base - 0.03, base * 0.50)) if base > 0 else max(-0.25, base - 0.05)
    return FirstYearGrowth(bear=bear, base=base, bull=bull, flag=flag)
