"""Which stocks the AI contestants talk over, and how much their portfolios are alike."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations
from typing import AbstractSet, Collection, Dict, FrozenSet, List, Mapping, Optional, Sequence

from core.arena.models import Pick, Rules


@dataclass(frozen=True)
class Draft:
    picks: Sequence[Pick]
    favourite: str
    turned_down: FrozenSet[str] = frozenset()  # looked at and noted as not wanted


def draft_lists(named: Mapping[str, Sequence[str]], sectors: Mapping[str, str], first: int, rules: Rules) -> Dict[str, List[str]]:
    """Own lists, drafted in turns: each takes the best name it still can. A stock goes to whoever ranks it higher, and
    two lists have only so many in common, so that the schools do not end up with the same portfolio."""
    order = sorted(named)
    order = order[first % len(order):] + order[: first % len(order)] if order else []
    lists: Dict[str, List[str]] = {c: [] for c in order}

    def fits(c: str, symbol: str) -> bool:
        mine = lists[c]
        return (
            symbol in sectors and symbol not in mine
            and sum(sectors[s] == sectors[symbol] for s in mine) < rules.shortlist_per_sector
            and all(
                len(set(mine) & set(other)) < rules.shortlist_shared
                for name, other in lists.items() if name != c and symbol in other
            )
        )

    for turn in range(rules.shortlist):
        for c in order if turn % 2 == 0 else reversed(order):
            if best := next((s for s in named[c] if fits(c, s)), None):
                lists[c].append(best)
    return lists


def borrowed_stocks(
    before: AbstractSet[str], picks: Collection[str], own: Collection[str], held: Collection[str]
) -> FrozenSet[str]:
    """Which stocks of a new portfolio come from others: taken over now, or earlier and never proposed since."""
    return frozenset(s for s in picks if s not in own and (s in before or s not in held))


def stocks_to_debate(drafts: Mapping[str, Draft], limit: int) -> List[str]:
    """Everyone's favourite first, then stocks one holds heavily and others turned down."""
    chosen = list(dict.fromkeys(d.favourite for _, d in sorted(drafts.items())))
    weights: dict[str, Decimal] = {}
    for draft in drafts.values():
        for pick in draft.picks:
            weights[pick.symbol] = max(pick.weight, weights.get(pick.symbol, Decimal(0)))
    against = {s: sum(s in d.turned_down for d in drafts.values()) for s in weights}
    disputed = sorted((s for s in weights if against[s]), key=lambda s: (-weights[s] * against[s], s))
    return list(dict.fromkeys([*chosen, *disputed]))[:limit]


def overlap(books: Sequence[Sequence[Pick]]) -> Optional[Decimal]:
    """Weight two portfolios have in common, in percent, averaged over every pair."""
    weights = [{p.symbol: p.weight for p in book} for book in books]
    pairs = list(combinations(weights, 2))
    if not pairs:
        return None
    shared = sum((min(a[s], b[s]) for a, b in pairs for s in a.keys() & b.keys()), Decimal(0))
    return shared / len(pairs) * 100
