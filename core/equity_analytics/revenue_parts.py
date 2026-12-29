"""Where a company's revenue comes from, worked out from the tagged figures of its yearly report.

Companies tag totals of totals, or one country inside a region, next to the parts themselves. A split is shown only
when its parts add up to the revenue of the company, or leave out a rest that is small enough to be named.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

KINDS = ("segment", "product", "place")
LARGEST = 6  # parts shown of each kind
LEAST_COVERED = Decimal("0.8")
MOST_COVERED = Decimal("1.005")  # sales between segments and rounding
SEARCHED = 12  # members among which totals of totals are looked for
REST = "other or not split"
NO_NAMES = frozenset({"reportable", "operating", "operating segments", "single", "one", "reporting"})  # of the only segment


@dataclass(frozen=True)
class RevenueFact:
    about: Mapping[str, str]  # kind to member; empty for the whole company
    label: str
    amount: Decimal
    unit: Decimal = Decimal(1)  # the amount is rounded to this


def revenue_parts(facts: Sequence[RevenueFact]) -> Dict[str, Decimal]:
    """Percent of revenue by "<kind>_pct.<name>", largest first; empty when the report gives no usable split."""
    total = max((f.amount for f in facts if not f.about), default=Decimal(0))
    if total <= 0:
        return {}
    found: Dict[str, Decimal] = {}
    seen: List[List[Decimal]] = []
    for kind in KINDS:
        parts = _that_add_up(*_members(facts, kind), total)
        amounts = sorted((amount for _, amount in parts), reverse=True)
        # Many companies tag the same figures as segments and as products
        if not parts or (amounts in seen and kind != "place"):
            continue
        seen.append(amounts)
        # Long names are cut, and two that begin alike become one name: they count as one part
        by_name: Dict[str, Decimal] = {}
        for name, amount in parts:
            by_name[name] = by_name.get(name, Decimal(0)) + amount
        ranked = sorted(by_name.items(), key=lambda p: (-p[1], p[0]))
        shares = [(name, amount / total * 100) for name, amount in ranked[:LARGEST]]
        rest = 100 - sum(share for _, share in shares)
        if rest >= Decimal("0.5"):
            shares.append((REST, rest))
        found.update({f"{kind}_pct.{name}": share.quantize(Decimal("0.1")) for name, share in shares if share >= Decimal("0.1")})
    return found


def _members(facts: Sequence[RevenueFact], kind: str) -> Tuple[List[Tuple[str, Decimal]], Decimal]:
    """Every member with its amount. A product given only segment by segment is added up."""
    whole: Dict[str, Tuple[str, Decimal]] = {}
    by_segment: Dict[str, Dict[str, Decimal]] = {}
    labels: Dict[str, str] = {}
    units = [f.unit for f in facts if kind in f.about]
    for f in facts:
        member = f.about.get(kind)
        if member is None or f.amount <= 0:
            continue
        if len(f.about) == 1:
            if member not in whole or whole[member][1] < f.amount:
                whole[member] = (f.label, f.amount)
        elif kind == "product" and set(f.about) == {"product", "segment"}:
            labels[member] = f.label
            inside = by_segment.setdefault(member, {})
            inside[f.about["segment"]] = max(f.amount, inside.get(f.about["segment"], Decimal(0)))
    for member, inside in by_segment.items():
        whole.setdefault(member, (labels[member], sum(inside.values(), Decimal(0))))
    return list(whole.values()), max(units, default=Decimal(1))


def _that_add_up(members: List[Tuple[str, Decimal]], unit: Decimal, total: Decimal) -> List[Tuple[str, Decimal]]:
    left = sorted(members, key=lambda m: -m[1])
    if len(left) == 1:
        return left if left[0][0].lower() not in NO_NAMES and Decimal("0.99") <= left[0][1] / total <= MOST_COVERED else []

    def covered(some: Sequence[Tuple[str, Decimal]]) -> Decimal:
        return sum((amount for _, amount in some), Decimal(0)) / total

    while covered(left) > MOST_COVERED:
        smaller = _without_a_total(left, unit)
        if smaller is None:
            # One or two members lie inside others, such as a country inside its region
            exact = unit * len(left)
            return next((
                keep for gone in (1, 2) for out in combinations(range(len(left)), gone)
                if len(keep := [m for i, m in enumerate(left) if i not in out]) > 1
                and abs(sum(amount for _, amount in keep) - total) <= exact
            ), [])
        left = smaller
    return left if len(left) > 1 and covered(left) >= LEAST_COVERED else []


def _without_a_total(members: List[Tuple[str, Decimal]], unit: Decimal) -> Optional[List[Tuple[str, Decimal]]]:
    """The members without the largest one that is the sum of others."""
    for i, (_, amount) in enumerate(members):
        others = [a for _, a in members[i + 1 : i + 1 + SEARCHED]]
        for size in range(2, len(others) + 1):
            if any(abs(sum(some) - amount) <= unit * size for some in combinations(others, size)):
                return members[:i] + members[i + 1 :]
    return None
