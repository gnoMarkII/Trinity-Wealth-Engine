"""What the price asks for: the growth, and the margin, that would make it the right price."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Optional, Tuple

from core.equity_analytics.valuation_bands import IMPLIED_GROWTH_LOWER_BOUND_PCT, IMPLIED_GROWTH_UPPER_BOUND_PCT
from tools.market.reverse_dcf.projection import Projection

LOWEST_MARGIN, HIGHEST_MARGIN = 0.01, 0.60


@dataclass(frozen=True)
class Implied:
    growth_pct: float
    margin_pct: Optional[float]
    solver_status: Literal["converged", "bounded_extreme"]
    flags: Tuple[str, ...]


def what_the_price_asks_for(projection: Projection, price: float, growth: float, margin: float) -> Implied:
    def at_growth(g: float) -> float:
        return projection.per_share(g, margin)

    def at_margin(m: float) -> float:
        return projection.per_share(growth, m)

    margin_asked = None
    if at_margin(LOWEST_MARGIN) <= price <= at_margin(HIGHEST_MARGIN):
        margin_asked = _solve(at_margin, LOWEST_MARGIN, HIGHEST_MARGIN, price)

    lowest, highest = IMPLIED_GROWTH_LOWER_BOUND_PCT / 100.0, IMPLIED_GROWTH_UPPER_BOUND_PCT / 100.0
    if price < at_growth(lowest):
        return Implied(lowest * 100.0, margin_asked, "bounded_extreme", ("implied_growth_below_lower_bound:dcf",))
    if price > at_growth(highest):
        return Implied(highest * 100.0, margin_asked, "bounded_extreme", ("implied_growth_above_upper_bound:dcf",))
    return Implied(_solve(at_growth, lowest, highest, price), margin_asked, "converged", ())


def _solve(value_at: Callable[[float], float], low: float, high: float, price: float) -> float:
    """Halve the range until the value is the price, 50 times at most; percent."""
    for _ in range(50):
        middle = (low + high) / 2.0
        value = value_at(middle)
        if abs(value - price) < 0.01:
            break
        if value < price:
            low = middle
        else:
            high = middle
    return round(((low + high) / 2.0) * 100.0, 2)
