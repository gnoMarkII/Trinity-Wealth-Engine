"""What was bought and sold in a period, how each purchase turned out and how long things were held.

A sale takes the oldest units first. Profit per purchase therefore differs from the realized profit
of the ledger, which goes by average cost; over a whole ledger both add up to the same.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any, Callable, Mapping, Optional, Sequence

LISTED_BUYS = 3
_ZERO = Decimal("0")
_CENT = Decimal("0.01")
_NO_UNITS = Decimal("1e-6")


@dataclass(frozen=True)
class Trade:
    day: str
    symbol: str
    units: Decimal
    paid: Decimal  # THB including costs; negative for a sale
    realized: Decimal
    estimated: bool


@dataclass(frozen=True)
class BuyResult:
    """One purchase: what its units were sold for, or are worth on the latest day."""

    symbol: str
    day: str
    paid: Decimal
    profit: Decimal
    pct: Decimal
    held: bool  # some of its units still are


@dataclass(frozen=True)
class TradedAsset:
    """An asset held or traded in the period."""

    symbol: str
    buys: int
    sells: int
    bought: Decimal
    sold: Decimal
    days_held: int  # since its first purchase up to the end of the period, without the time in between
    held: bool  # at the end of the period


@dataclass(frozen=True)
class TradingSummary:
    buys: int
    sells: int
    bought: Decimal
    sold: Decimal
    # Days from purchase to sale of what was sold in the period; None without a sale
    sold_after_days: Optional[int]  # on average, by the money paid for it
    sold_after_min: Optional[int]
    sold_after_max: Optional[int]
    best_buys: tuple[BuyResult, ...]  # those that made money, best first
    worst_buys: tuple[BuyResult, ...]  # those that lost money, worst first
    assets: tuple[TradedAsset, ...]  # most traded first


@dataclass(frozen=True)
class SymbolAmount:
    symbol: str
    amount: Decimal


@dataclass(frozen=True)
class MoneyMoves:
    """Dividends by pay date and money paid into or taken out of the portfolio, in THB."""

    dividends: Decimal
    dividends_waiting: Decimal  # not confirmed as received yet
    dividends_by_symbol: tuple[SymbolAmount, ...]  # received ones, largest first
    deposited: Optional[Decimal]  # None when no deposit or withdrawal was ever recorded
    withdrawn: Optional[Decimal]


@dataclass
class _Lot:
    symbol: str
    day: str
    paid: Decimal
    units: Decimal
    left: Decimal
    received: Decimal = _ZERO


@dataclass(frozen=True)
class _Sold:
    """The part of one purchase that went with one sale."""

    day: str
    days: int
    cost: Decimal


def _days(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def _money(value: Decimal) -> Decimal:
    return value.quantize(_CENT)


def money_moves(
    rounds: Sequence[Any], cash_flows: Sequence[Mapping[str, Any]], start: str, end: str, usd_thb: Any = None
) -> MoneyMoves:
    """Of the days from ``start`` to ``end``, both included.

    Args:
        rounds: Dividend rounds of the assets held and sold.
        cash_flows: Recorded deposits and withdrawals; an entry and the one that cancels it are left out.
        usd_thb: Current rate, for a dollar entry recorded when no rate was known.
    """
    by_symbol: dict[str, Decimal] = {}
    waiting = _ZERO
    for item in rounds:
        if not start <= str(item.pay_date or item.ex_date)[:10] <= end:
            continue
        amount = Decimal(str(item.net_thb))
        if item.status == "received":
            by_symbol[item.symbol] = by_symbol.get(item.symbol, _ZERO) + amount
        else:
            waiting += amount

    cancelled = {flow["payload"].get("reverses_event_id") for flow in cash_flows}
    kept = [f for f in cash_flows if f["event_id"] not in cancelled and not f["payload"].get("reverses_event_id")]
    moved = {"deposit": _ZERO, "withdraw": _ZERO}
    for flow in kept:
        if start <= str(flow["payload"].get("occurred_on") or flow["occurred_at_utc"])[:10] <= end:
            in_thb = flow["payload"].get("amount_thb_decimal")
            if in_thb is None:
                in_thb = Decimal(flow["amount_native_decimal"]) * Decimal(str(usd_thb or 0))
            moved[flow["action"]] += abs(Decimal(str(in_thb)))
    return MoneyMoves(
        dividends=_money(sum(by_symbol.values(), _ZERO)),
        dividends_waiting=_money(waiting),
        dividends_by_symbol=tuple(
            SymbolAmount(symbol, _money(amount))
            for symbol, amount in sorted(by_symbol.items(), key=lambda pair: (-pair[1], pair[0]))
        ),
        deposited=_money(moved["deposit"]) if kept else None,
        withdrawn=_money(moved["withdraw"]) if kept else None,
    )


class TradeBook:
    """Purchases matched with sales over the whole ledger."""

    def __init__(self, trades: Sequence[Trade], price_now: Callable[[str], Decimal]) -> None:
        """``price_now`` gives the THB price of one unit on the latest day; asked only for what is still held."""
        # Within a day purchases come first, so units bought and sold that day find each other
        self._trades = sorted(trades, key=lambda t: (t.day, t.paid < 0))
        self._sold: list[_Sold] = []
        lots: list[_Lot] = []
        for trade in self._trades:
            if trade.paid >= 0:
                lots.append(_Lot(trade.symbol, trade.day, trade.paid, trade.units, trade.units))
                continue
            wanted = trade.units
            for lot in lots:
                taken = min(wanted, lot.left) if lot.symbol == trade.symbol else _ZERO
                if taken <= 0:
                    continue
                lot.left -= taken
                wanted -= taken
                lot.received -= trade.paid * taken / trade.units
                self._sold.append(_Sold(trade.day, _days(lot.day, trade.day), lot.paid * taken / lot.units))
        self._buys = [self._result(lot, price_now) for lot in lots if lot.paid > 0]

    @staticmethod
    def _result(lot: _Lot, price_now: Callable[[str], Decimal]) -> BuyResult:
        held = lot.left > _NO_UNITS
        profit = lot.received + (lot.left * price_now(lot.symbol) if held else _ZERO) - lot.paid
        return BuyResult(lot.symbol, lot.day, _money(lot.paid), _money(profit), _money(profit / lot.paid * 100), held)

    def _asset(self, symbol: str, trades: Sequence[Trade], end: str) -> TradedAsset:
        units, since, days = _ZERO, "", 0
        for trade in self._trades:
            if trade.symbol != symbol or trade.day > end:
                continue
            had = units > _NO_UNITS
            units += trade.units if trade.paid >= 0 else -trade.units
            has = units > _NO_UNITS
            if has and not had:
                since = trade.day
            elif had and not has:
                days += _days(since, trade.day)
        held = units > _NO_UNITS
        own = [t for t in trades if t.symbol == symbol]
        bought, sold = [t.paid for t in own if t.paid >= 0], [-t.paid for t in own if t.paid < 0]
        return TradedAsset(
            symbol, len(bought), len(sold), _money(sum(bought, _ZERO)), _money(sum(sold, _ZERO)),
            days + (_days(since, end) if held else 0), held,
        )

    def summary(self, before: str, end: str, symbols: Sequence[str]) -> TradingSummary:
        """Of the trades after ``before`` up to ``end``; ``symbols`` are the assets held or traded then."""
        trades = [t for t in self._trades if before < t.day <= end]
        bought, sold = [t.paid for t in trades if t.paid >= 0], [-t.paid for t in trades if t.paid < 0]
        parts = [part for part in self._sold if before < part.day <= end]
        cost = sum((part.cost for part in parts), _ZERO)
        buys = sorted((b for b in self._buys if before < b.day <= end), key=lambda b: (b.pct, b.day, b.symbol))
        assets = [self._asset(symbol, trades, end) for symbol in symbols]
        return TradingSummary(
            buys=len(bought),
            sells=len(sold),
            bought=_money(sum(bought, _ZERO)),
            sold=_money(sum(sold, _ZERO)),
            sold_after_days=int((sum(p.days * p.cost for p in parts) / cost).to_integral_value()) if cost else None,
            sold_after_min=min((p.days for p in parts), default=None),
            sold_after_max=max((p.days for p in parts), default=None),
            best_buys=tuple([b for b in reversed(buys) if b.profit > 0][:LISTED_BUYS]),
            worst_buys=tuple([b for b in buys if b.profit < 0][:LISTED_BUYS]),
            assets=tuple(sorted(assets, key=lambda a: (-(a.buys + a.sells), -a.days_held, a.symbol))),
        )
