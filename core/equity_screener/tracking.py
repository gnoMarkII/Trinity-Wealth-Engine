"""What changed for a stock since it was picked from a ranking."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Iterable, List, Mapping, Optional, Tuple

from core.equity_screener.flags import WARNING_FLAGS
from core.equity_screener.recipes import RECIPES

_PREFIX = "screener:us:"
_ON_LIST, _OFF_LIST = "on-list", "off-list"


@dataclass(frozen=True)
class Baseline:
    """How a stock looked on the day it was picked; stored as one text reference in the watchlist."""

    recipe: str
    recipe_version: str
    as_of: str
    rank: int
    was_member: bool
    warnings: Tuple[str, ...]

    def to_ref(self) -> str:
        parts = (
            self.recipe,
            self.recipe_version,
            self.as_of,
            f"rank-{self.rank}",
            _ON_LIST if self.was_member else _OFF_LIST,
            "+".join(self.warnings) or "none",
        )
        return _PREFIX + ":".join(parts)


@dataclass(frozen=True)
class StockChange:
    # on_list: passes now. off_list: ranked but did not pass on the day either. left_list: passed then, not now.
    # not_ranked: a rule of the recipe removes it now. not_compared: no longer among the stocks compared at all.
    # recipe_changed: does not pass, but the recipe is another version, so that may be the only reason.
    status: str
    baseline: Baseline
    rank: Optional[int]
    reason: Optional[str]
    new_warnings: List[str]

    @property
    def needs_attention(self) -> bool:
        return self.status not in ("on_list", "off_list") or bool(self.new_warnings)


def warnings_of(flags: Iterable[str]) -> Tuple[str, ...]:
    return tuple(sorted(f for f in flags if f in WARNING_FLAGS))


def parse_ref(ref: str) -> Optional[Baseline]:
    if not ref.startswith(_PREFIX):
        return None
    parts = ref[len(_PREFIX) :].split(":")
    if len(parts) != 6 or parts[0] not in RECIPES or not parts[3].startswith("rank-") or parts[4] not in (_ON_LIST, _OFF_LIST):
        return None
    try:
        date.fromisoformat(parts[2])
        rank = int(parts[3].removeprefix("rank-"))
    except ValueError:
        return None
    warnings = () if parts[5] == "none" else tuple(parts[5].split("+"))
    return Baseline(parts[0], parts[1], parts[2], rank, parts[4] == _ON_LIST, warnings)


def newest_baseline(refs: Iterable[str]) -> Optional[Baseline]:
    """References are stored without a fixed order, so the date decides."""
    found = [b for b in map(parse_ref, refs) if b is not None]
    return max(found, key=lambda b: (b.as_of, b.recipe), default=None)


def change_since(baseline: Baseline, stock: Optional[Mapping[str, Any]], recipe_version: str) -> StockChange:
    """Compare with a stock of the current ranking, or None when it is no longer compared."""
    if stock is None:
        return StockChange("not_compared", baseline, None, None, [])
    new_warnings = [f for f in warnings_of(stock["flags"]) if f not in baseline.warnings]
    result = stock["recipes"].get(baseline.recipe)
    reason = stock.get("not_ranked", {}).get(baseline.recipe)
    if result is not None and result["is_member"]:
        status = "on_list"
    elif result is not None and not baseline.was_member:
        status = "off_list"
    elif recipe_version != baseline.recipe_version:
        status = "recipe_changed"
    else:
        status = "left_list" if result is not None else "not_ranked"
    return StockChange(status, baseline, result["rank"] if result else None, reason, new_warnings)
