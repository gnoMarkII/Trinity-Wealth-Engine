"""The most a portfolio may hold in one stock: the investor's own written limit, or the system default.

Architecture Layer: core/portfolio/ (Pure Domain)
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import re
from typing import Any, Dict, Optional

DEFAULT_SINGLE_STOCK_CAP_PCT = Decimal("15.0")
_NOT_A_SINGLE_STOCK = ("FUND", "ETF", "GOLD", "BOND", "COOP", "CASH")
_ONE_STOCK = re.compile(r"single[\s-]?stock|หุ้นเดี่ยว|หุ้นเดียว|หุ้นตัวเดียว|หุ้นรายตัว|สินทรัพย์เดี่ยว", re.IGNORECASE)
_AT_MOST = re.compile(r"เกิน\s*(\d+(?:\.\d+)?)\s*(?:%|เปอร์เซ็นต์)")


@dataclass(frozen=True)
class StockCap:
    pct: Decimal = DEFAULT_SINGLE_STOCK_CAP_PCT
    is_investors_own: bool = False  # False: the system default, because no written rule sets a lower one

    def for_asset(self, asset_class: str) -> "StockCap":
        """The investor's limit is about single stocks, so funds, gold, bonds, cooperative shares and cash keep the default."""
        return DEFAULT_STOCK_CAP if asset_class in _NOT_A_SINGLE_STOCK else self


DEFAULT_STOCK_CAP = StockCap()


def written_single_stock_cap(confirmed_axis: Optional[Dict[str, Any]]) -> Optional[Decimal]:
    """The single-stock limit the investor wrote among their rules, or None when no rule states one plainly."""
    caps = [
        Decimal(found[0])
        for rule in (confirmed_axis or {}).get("non_actions") or []
        if _ONE_STOCK.search(str(rule)) and len(found := _AT_MOST.findall(str(rule))) == 1
    ]
    return min((c for c in caps if c > 0), default=None)


def resolve_stock_cap(confirmed_axis: Optional[Dict[str, Any]]) -> StockCap:
    """A written limit only ever tightens the default, so a misread sentence can never allow more."""
    own = written_single_stock_cap(confirmed_axis)
    return StockCap(own, True) if own is not None and own <= DEFAULT_SINGLE_STOCK_CAP_PCT else DEFAULT_STOCK_CAP
