"""Results read from booked daily values. All percentages are Decimal, 1.5 meaning 1.5%."""
from __future__ import annotations

from bisect import bisect_left
from datetime import date
from decimal import Decimal
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

HUNDRED = Decimal(100)


def gain(value: Decimal, start: Decimal) -> Decimal:
    return (value / start - 1) * HUNDRED


def worst_fall(values: Sequence[Decimal], start: Decimal) -> Decimal:
    """Largest fall from a peak, zero or below."""
    peak, worst = start, Decimal(0)
    for value in values:
        peak = max(peak, value)
        worst = min(worst, value / peak - 1)
    return worst * HUNDRED


def percentile(value: Decimal, sorted_values: Sequence[Decimal]) -> Optional[Decimal]:
    """Share of the random books that did worse."""
    if not sorted_values:
        return None
    return Decimal(bisect_left(sorted_values, value)) / len(sorted_values) * HUNDRED


def at_share(sorted_values: Sequence[Decimal], share: Decimal) -> Decimal:
    return sorted_values[int((len(sorted_values) - 1) * share)]


def round_gains(
    days: Sequence[Tuple[date, Decimal]], starts: Sequence[date], start_cash: Decimal
) -> List[Decimal]:
    """Gain of every round that has begun, each from the close before it."""
    gains = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else date.max
        inside = [value for day, value in days if start <= day < end]
        if not inside:
            break
        before = [value for day, value in days if day < start]
        gains.append(gain(inside[-1], before[-1] if before else start_cash))
    return gains


def champion(gains: Mapping[str, Decimal]) -> Optional[str]:
    """The best of a round; nobody when the first place is shared."""
    best = max(gains.values(), default=None)
    names = [name for name, value in gains.items() if value == best]
    return names[0] if len(names) == 1 else None


def places(excess: Mapping[str, Decimal]) -> Dict[str, int]:
    """1 for the best; equal results share a place."""
    return {name: 1 + sum(other > value for other in excess.values()) for name, value in excess.items()}


def below(gains: Mapping[str, Decimal], name: str) -> Set[str]:
    """Who did worse than `name` in a round."""
    return {other for other, value in gains.items() if value < gains[name]}


def record(ours: Sequence[Decimal], theirs: Sequence[Decimal]) -> Tuple[int, int, int]:
    """Rounds won, lost and drawn."""
    pairs = list(zip(ours, theirs))
    return sum(a > b for a, b in pairs), sum(a < b for a, b in pairs), sum(a == b for a, b in pairs)
