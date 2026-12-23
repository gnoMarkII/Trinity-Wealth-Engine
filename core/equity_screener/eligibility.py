"""Which listings are ordinary, liquid companies the recipes can compare."""
from __future__ import annotations

from collections import Counter
from decimal import Decimal
import re
from typing import Dict, Iterable, List, Tuple

from core.equity_screener.models import UniverseMember

MIN_MARKET_CAP = Decimal("2000000000")
MIN_DOLLAR_VOLUME = Decimal("10000000")

_PREFERRED = re.compile(r"-P[A-Z]?$")


def _exclusion_reason(m: UniverseMember) -> str | None:
    if _PREFERRED.search(m.symbol):
        return "preferred_share"
    # Closed-end funds and commodity trusts are filed under asset management but never report earnings.
    if m.is_asset_manager and not m.has_earnings_date:
        return "fund"
    if m.is_reit:
        return "reit"
    if m.market_cap is None or m.market_cap < MIN_MARKET_CAP:
        return "too_small"
    if m.dollar_volume is None or m.dollar_volume < MIN_DOLLAR_VOLUME:
        return "illiquid"
    return None


def select_universe(members: Iterable[UniverseMember]) -> Tuple[List[UniverseMember], Dict[str, int]]:
    """Return one listing per company, and how many listings each rule removed."""
    excluded: Counter[str] = Counter()
    by_company: Dict[str, UniverseMember] = {}
    for m in members:
        reason = _exclusion_reason(m)
        if reason:
            excluded[reason] += 1
            continue
        key = m.name.strip().casefold() or m.symbol
        current = by_company.get(key)
        if current is None:
            by_company[key] = m
            continue
        excluded["other_share_class"] += 1
        if (m.dollar_volume or Decimal(0)) > (current.dollar_volume or Decimal(0)):
            by_company[key] = m
    return sorted(by_company.values(), key=lambda m: m.symbol), dict(excluded)
