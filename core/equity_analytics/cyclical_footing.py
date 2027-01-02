"""What to hold a company with cycles against when its P/E misleads: its book value, and its debt on a usual profit.

Architecture Layer: core/equity_analytics/ (Pure Domain)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from statistics import median
from typing import List, Mapping, Optional, Sequence, Tuple

from core.equity_analytics.margin_cycle import FEWEST_QUARTERS, Month, Quarter

YEARS_OF_PROFIT = 5
OTHER_UNIT = Decimal(3)  # times the share count one quarter later: one of the two was filed in thousands
SAME_PRICE_TO_BOOK = Decimal("0.1")  # of the listed one; further off, the two do not count the same shares or equity


@dataclass(frozen=True)
class Balance:
    end: date
    known_on: Optional[date]
    equity: Decimal  # of the shareholders of this company alone
    shares: Decimal
    shares_filed_on: date


@dataclass(frozen=True)
class Accounts:
    quarters: Sequence[Quarter]
    balances: Sequence[Balance] = ()
    yearly_profits: Sequence[Optional[Decimal]] = ()  # before interest, taxes and depreciation, the newest twelve months first


@dataclass(frozen=True)
class Prices:
    closes: Mapping[Month, Decimal] = field(default_factory=dict)  # the last of each month, adjusted for splits but not for dividends
    splits: Sequence[Tuple[date, Decimal]] = ()  # the new shares for each old one


@dataclass(frozen=True)
class Today:
    market_value: Optional[Decimal] = None
    price_to_book: Optional[Decimal] = None
    net_debt: Optional[Decimal] = None  # every lease counted; below zero there is more cash than debt


@dataclass(frozen=True)
class BookValue:
    now: Decimal
    usual: Decimal
    lowest: Decimal
    highest: Decimal
    beats_pct: Decimal  # of the earlier quarters
    since: date


@dataclass(frozen=True)
class DebtLoad:
    """Net debt in years of profit before interest, taxes and depreciation. None where that profit is a loss."""
    net_debt: Decimal
    years_now: Optional[Decimal]
    years_at_average: Optional[Decimal]
    weakest_profit: Decimal


def book_value(balances: Sequence[Balance], prices: Prices, listed: Optional[Decimal]) -> Optional[BookValue]:
    """Each quarter at the close of the month in which it was announced. None unless the newest agrees with the one
    that the exchange's figures give, and for a company that had less than nothing within the last five years."""
    if not balances or not prices.closes or not listed or listed <= 0:
        return None
    known = _in_todays_shares(balances, prices.splits)
    newest = known[-1]
    if newest.equity <= 0:
        return None
    now = prices.closes[max(prices.closes)] * newest.shares / newest.equity
    if abs(now / listed - 1) > SAME_PRICE_TO_BOOK:
        return None
    past: List[Tuple[date, Decimal]] = []
    for item in known:
        close = prices.closes.get((item.known_on.year, item.known_on.month)) if item.known_on else None
        if item.equity <= 0:
            past = []
        elif close:
            past.append((item.end, close * item.shares / item.equity))
    if len(past) < FEWEST_QUARTERS:
        return None
    values = [value for _, value in past]
    below = Decimal(sum(value < now for value in values)) / len(values) * 100
    return BookValue(now, median(values), min(values), max(values), below, past[0][0])


def _in_todays_shares(balances: Sequence[Balance], splits: Sequence[Tuple[date, Decimal]]) -> List[Balance]:
    """Oldest first, without the quarters whose share count is in another unit."""
    found: List[Balance] = []
    for item in sorted(balances, key=lambda one: one.end, reverse=True):
        shares = item.shares
        for day, ratio in splits:
            if day > item.shares_filed_on:
                shares *= ratio
        if not found or found[-1].shares / OTHER_UNIT < shares < found[-1].shares * OTHER_UNIT:
            found.append(Balance(item.end, item.known_on, item.equity, shares, item.shares_filed_on))
    return found[::-1]


def debt_load(net_debt: Optional[Decimal], yearly_profits: Sequence[Optional[Decimal]]) -> Optional[DebtLoad]:
    """`yearly_profits` are before interest, taxes and depreciation, the newest twelve months first."""
    recent = [profit for profit in yearly_profits[:YEARS_OF_PROFIT] if profit is not None]
    if net_debt is None or len(recent) < YEARS_OF_PROFIT:
        return None

    def years(profit: Decimal) -> Optional[Decimal]:
        return net_debt / profit if profit > 0 else None

    return DebtLoad(net_debt, years(recent[0]), years(sum(recent, Decimal(0)) / YEARS_OF_PROFIT), min(recent))
