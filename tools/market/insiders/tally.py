"""Counts and amounts of the trades of the last 90 days."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Iterable, List, Set

import pandas as pd

from tools.market.insiders.window import is_head, number


@dataclass
class Sum:
    lots: int = 0
    cents: int = 0
    filings: Set[str] = field(default_factory=set)

    def add(self, cents: int, filing: str) -> None:
        self.lots += 1
        self.cents += cents
        if filing:
            self.filings.add(filing)


@dataclass
class Tally:
    bought: Sum = field(default_factory=Sum)
    sold: Sum = field(default_factory=Sum)
    sold_by_plan: Sum = field(default_factory=Sum)  # rule 10b5-1: decided long before
    sold_otherwise: Sum = field(default_factory=Sum)
    withheld_for_tax: Sum = field(default_factory=Sum)
    exercised: Sum = field(default_factory=Sum)
    # A cluster means several people buying, so count distinct reporting owners, not lots.
    buyers: Set[str] = field(default_factory=set)
    heads_buying: Set[str] = field(default_factory=set)
    lots_of_heads: int = 0
    prices_paid: List[float] = field(default_factory=list)
    undated: int = 0  # cannot be shown to fall in the window

    def add_purchase(self, trade: Dict[str, Any], price: float, cents: int, filing: str) -> None:
        self.bought.add(cents, filing)
        if price > 0:
            self.prices_paid.append(price)
        buyer = str(
            trade.get("reporting_owner_cik")
            or trade.get("reporting_owner_name")
            or str(trade.get("officer_title") or "").strip().lower()
            or f"lot{self.bought.lots}"
        )
        self.buyers.add(buyer)
        if trade.get("is_c_suite") or is_head(trade.get("officer_title", "")):
            self.lots_of_heads += 1
            self.heads_buying.add(buyer)


def _when(trade: Dict[str, Any]) -> Any:
    try:
        return pd.to_datetime(trade.get("transaction_date") or trade.get("filing_date") or "", utc=True)
    except Exception:
        return pd.NaT


def _cents(trade: Dict[str, Any], price: float) -> int:
    given = trade.get("lot_value_cents")
    if given is None or pd.isna(given):
        return int(round(number(trade.get("shares")) * price * 100))
    try:
        return int(given)
    except (ValueError, TypeError):
        return 0


def add_up(trades: Iterable[Dict[str, Any]], since: datetime) -> Tally:
    tally = Tally()
    for trade in trades:
        when = _when(trade)
        if pd.isna(when):
            tally.undated += 1
            continue
        if when < since:
            continue
        filing = trade.get("accession_number") or ""
        code = str(trade.get("transaction_code", "")).upper()
        kind = str(trade.get("transaction_type", code)).upper()
        price = number(trade.get("price_per_share"))
        cents = _cents(trade, price)
        if code == "P" or kind == "P":
            tally.add_purchase(trade, price, cents, filing)
        elif code == "S" or kind.startswith("S"):
            by_plan = bool(trade.get("is_10b5_1_plan", False)) or kind == "S_10B5_1_FLAGGED"
            tally.sold.add(cents, filing)
            (tally.sold_by_plan if by_plan else tally.sold_otherwise).add(cents, filing)
        elif code == "F" or kind == "F_TAX_WITHHOLDING":
            tally.withheld_for_tax.add(cents, filing)
        elif code == "M" or kind == "M_EXERCISE":
            tally.exercised.add(cents, filing)
    return tally
