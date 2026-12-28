"""What a finished round says about those who took part. Percentages are Decimal, 1.5 meaning 1.5%."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from core.arena.models import BookResult, Session
from core.equity_analytics.factor_exposure import ReturnObservation, ZeroVarianceError, calculate_descriptive_factor_beta
from core.equity_analytics.signal_audit import compute_rank_ic
from core.portfolio.attribution import BucketAttributionInput, compute_single_period_brinson

HUNDRED = Decimal(100)
ZERO = Decimal(0)
CASH = "cash"
BETA_DAYS = 20  # fewer say nothing


def grown(symbol: str, sessions: Sequence[Session]) -> Optional[Decimal]:
    """Percent from the first open to the last known close, dividends included. None without a first open."""
    bars = [b for s in sessions if (b := s.bars.get(symbol)) is not None]
    if not bars or sessions[0].bars.get(symbol) is None or bars[0].open is None:
        return None
    total = bars[0].close / bars[0].open
    for before, bar in zip(bars, bars[1:]):
        total *= (bar.close + bar.dividend) * bar.split / before.close
    return (total - 1) * HUNDRED


def contributions(before: BookResult, after: BookResult, worth: Decimal) -> Dict[str, Decimal]:
    """Points every stock added since `before`, a shorter run of the same book worth `worth`. They add up to its gain."""
    made: Dict[str, Decimal] = defaultdict(Decimal)
    for h in before.holdings:
        made[h.symbol] -= h.shares * h.price
    for t in after.trades[len(before.trades):]:
        made[t.symbol] += (t.shares * t.price if t.side == "sell" else -t.shares * t.price) - t.cost
    for h in after.holdings:
        made[h.symbol] += h.shares * h.price
    for symbol, amount in after.paid.items():
        made[symbol] += amount - before.paid.get(symbol, ZERO)
    return {symbol: amount / worth * HUNDRED for symbol, amount in made.items()}


def opening_weights(first_day: BookResult, session: Session) -> Dict[str, Decimal]:
    """Shares of the portfolio right after the trades at the open, cash included."""
    values = {CASH: first_day.cash}
    for h in first_day.holdings:
        bar = session.bars.get(h.symbol)
        values[h.symbol] = h.shares * (bar.open if bar is not None and bar.open is not None else h.price)
    total = sum(values.values(), ZERO)
    return {name: value / total for name, value in values.items()}


@dataclass(frozen=True)
class Origin:
    """Where the distance to the equal-weight list came from, in points."""

    sectors: Decimal  # more in the sectors that did well
    stocks: Decimal  # better ones inside the sectors
    other: Decimal  # trades during the month, costs and the night before the first open


def origin(
    ours: Mapping[str, Decimal],
    everyone: Mapping[str, Decimal],
    returns: Mapping[str, Decimal],
    sectors: Mapping[str, str],
    distance: Decimal,
) -> Origin:
    """`ours` and `everyone` are opening weights, `returns` what each stock did from that open to the end of the round."""

    def by_sector(weights: Mapping[str, Decimal]) -> Dict[str, Tuple[Decimal, Decimal]]:
        found: Dict[str, Tuple[Decimal, Decimal]] = defaultdict(lambda: (ZERO, ZERO))
        for name, weight in weights.items():
            sector = CASH if name == CASH else sectors.get(name, "")
            held, made = found[sector]
            found[sector] = held + weight, made + weight * returns.get(name, ZERO) / HUNDRED
        return found

    mine, list_ = by_sector(ours), by_sector(everyone)
    buckets = []
    for sector in sorted(mine.keys() | list_.keys()):
        (w, made), (w_all, made_all) = mine[sector], list_[sector]
        # A sector only one of them has counts as a choice of sector.
        r = made / w if w else (made_all / w_all if w_all else ZERO)
        r_all = made_all / w_all if w_all else r
        buckets.append(BucketAttributionInput(sector, sector, w, w_all, r, r_all))
    report = compute_single_period_brinson(buckets)
    by_sectors = report.allocation_effect_total * HUNDRED
    by_stocks = (report.selection_effect_total + report.interaction_effect_total) * HUNDRED
    return Origin(by_sectors, by_stocks, distance - by_sectors - by_stocks)


def daily_returns(values: Sequence[Decimal], start: Decimal) -> List[Decimal]:
    return [now / before - 1 for before, now in zip([start, *values], values)]


def beta(ours: Sequence[Decimal], market: Sequence[Decimal]) -> Optional[Decimal]:
    """How much the portfolio moves when the market moves 1. None while there are too few days."""
    if len(ours) < BETA_DAYS:
        return None
    try:
        return calculate_descriptive_factor_beta([ReturnObservation("", a, b) for a, b in zip(ours, market)]).beta
    except ZeroVarianceError:
        return None


def foresight(ranks: Mapping[str, int], returns: Mapping[str, Decimal]) -> Optional[Decimal]:
    """From -1 to 1: whether better ranked stocks did better afterwards."""
    both = sorted(ranks.keys() & returns.keys())
    found = compute_rank_ic([-ranks[s] for s in both], [returns[s] for s in both])
    return None if found is None else Decimal(str(found))
