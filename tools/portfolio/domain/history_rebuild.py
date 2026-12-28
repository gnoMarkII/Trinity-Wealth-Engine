"""Rebuild daily portfolio history from the trade ledger and historical closing prices.

Each day is valued as the daily snapshot does it: at 06:00 in Bangkok, with the trades and
closing prices of the days before. Pure calculation: no files, no network.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from typing import Any, Mapping, Optional, Sequence

from core.market_calendar import BANGKOK_TZ
from core.portfolio.security_identity import is_coop
from tools.portfolio.domain.calculations import (
    active_trade_rows,
    compute_realized_pnl_total,
    compute_realized_pnl_ytd,
    replay_symbol_ledger,
)
from tools.portfolio.domain.errors import LedgerNotPricedError

_CENT = Decimal("0.01")
_NO_UNITS = Decimal("1e-6")
_OLD_PRICE_DAYS = 7
VALUED_AT = time(6, 0)
REBUILT_ID_PREFIX = "REBUILT-"


@dataclass(frozen=True)
class PriceHistory:
    """Closing prices of one asset in its own currency, oldest first, restated for later splits."""

    asset_class: str
    closes: tuple[tuple[str, Decimal], ...]
    splits: tuple[tuple[str, Decimal], ...] = ()  # first day at the new price, new units per old one


@dataclass(frozen=True)
class RebuiltHistory:
    rows: list[dict[str, Any]]
    # Assets valued at their last trade price, or at a close over a week old: name -> days affected
    estimated: dict[str, list[str]] = field(default_factory=dict)


class DailySeries:
    """Dated values, oldest first, looked up by day."""

    def __init__(self, closes: Sequence[tuple[str, Decimal]]) -> None:
        self._days = [day for day, _ in closes]
        self._values = [value for _, value in closes]

    def on_or_before(self, day: str) -> Optional[tuple[str, Decimal]]:
        at = bisect_right(self._days, day)
        return (self._days[at - 1], self._values[at - 1]) if at else None

    def scaled_before(self, day: str, ratio: Decimal) -> DailySeries:
        return DailySeries([(d, v * ratio if d < day else v) for d, v in zip(self._days, self._values)])


@dataclass(frozen=True)
class _Position:
    since: str
    units: Decimal
    cost_thb: Decimal
    last_trade_price: Decimal


def _positions(symbol: str, currency: str, trades: list[dict]) -> list[_Position]:
    """The position after each trading day of one asset."""
    ordered = sorted(trades, key=lambda r: str(r["Timestamp"]))
    steps = []
    for day in sorted({str(r["Timestamp"])[:10] for r in ordered}):
        so_far = [r for r in ordered if str(r["Timestamp"])[:10] <= day]
        _, units, _, _, cost_thb = replay_symbol_ledger(so_far, symbol, currency)
        steps.append(_Position(day, units, cost_thb, Decimal(str(so_far[-1]["Price"]))))
    return steps


def symbol_of(row: Mapping[str, Any]) -> str:
    return str(row["Symbol"]).strip().upper()


def _in_old_units(trade: Mapping[str, Any], closes: DailySeries, ratio: Decimal) -> bool:
    """Whether a trade from before a split is still entered as it happened: its price tells."""
    close = closes.on_or_before(str(trade["Timestamp"])[:10])
    if close is None:
        return True
    price = Decimal(str(trade["Price"]))
    return abs(price / close[1] - 1) > abs(price / (close[1] * ratio) - 1)


def valued_by_statement(trades: Sequence[Mapping[str, Any]]) -> list[str]:
    """Assets whose rows are statement balances instead of trades."""
    return sorted({symbol_of(r) for r in trades if str(r.get("Action") or "").upper() not in ("BUY", "SELL")})


class LedgerBook:
    """Units held and THB price of every traded asset at the end of any day."""

    def __init__(
        self,
        trades: Sequence[dict],
        prices: Mapping[str, PriceHistory],
        usd_thb: Sequence[tuple[str, Decimal]],
    ) -> None:
        """Args as for ``rebuild_history``; ``trades`` without the reversed ones."""
        by_symbol: dict[str, list[dict]] = {}
        for row in trades:
            by_symbol.setdefault(symbol_of(row), []).append(row)
        statement = valued_by_statement(trades)
        if statement:
            raise LedgerNotPricedError(
                "statement", statement,
                f"{', '.join(statement)} is valued by statement, which cannot be rebuilt from prices",
            )
        missing = sorted(set(by_symbol) - set(prices))
        if missing:
            raise LedgerNotPricedError("prices", missing, f"no price history for {', '.join(missing)}")

        self.symbols = tuple(by_symbol)
        self._currency = {s: str(rows[0]["Currency"]).strip().upper() for s, rows in by_symbol.items()}
        self._steps = {s: _positions(s, self._currency[s], rows) for s, rows in by_symbol.items()}
        self._since = {s: [step.since for step in steps] for s, steps in self._steps.items()}
        self._closes = {s: self._closes_per_unit(s, rows, prices[s]) for s, rows in by_symbol.items()}
        self._fx = DailySeries(usd_thb)

    def _closes_per_unit(self, symbol: str, trades: list[dict], history: PriceHistory) -> DailySeries:
        """Closes of the units the ledger counts: the source divides every older close by a later split."""
        closes = DailySeries(history.closes)
        for split, ratio in sorted(history.splits, reverse=True):
            earlier = [t for t in trades if str(t["Timestamp"])[:10] < split]
            if not any(_in_old_units(t, closes, ratio) for t in earlier):
                continue  # bought after the split, or corrected for it
            if self.position(symbol, (date.fromisoformat(split) - timedelta(days=1)).isoformat()):
                raise LedgerNotPricedError(
                    "split", [symbol],
                    f"{symbol} was split on {split} while it was held; its older trades still count the old units",
                )
            closes = closes.scaled_before(split, ratio)
        return closes

    def _step(self, symbol: str, day: str) -> Optional[_Position]:
        at = bisect_right(self._since[symbol], day)
        return self._steps[symbol][at - 1] if at else None

    def position(self, symbol: str, day: str) -> Optional[_Position]:
        """What was held at the end of ``day``, or None."""
        held = self._step(symbol, day)
        return held if held and held.units > _NO_UNITS else None

    def usd_thb(self, day: str) -> Decimal:
        rate = self._fx.on_or_before(day)
        if rate is None:
            raise ValueError(f"no USD/THB rate on or before {day}")
        return rate[1]

    def price_thb(self, symbol: str, day: str) -> tuple[Decimal, Optional[str]]:
        """THB price of one unit and the day of that close; without one yet, the last trade price and None."""
        close = self._closes[symbol].on_or_before(day)
        if close is None:
            step = self._step(symbol, day)
            if step is None:
                raise ValueError(f"no price of {symbol} on or before {day}")
            close = (None, step.last_trade_price)
        rate = self.usd_thb(day) if self._currency[symbol] == "USD" else Decimal("1")
        return close[1] * rate, close[0]


def _imported_at(row: Mapping[str, Any]) -> Optional[datetime]:
    """When a trade entered the ledger, from its ``tx_<milliseconds>_<random>`` id."""
    parts = str(row.get("Transaction_ID") or "").split("_")
    if len(parts) != 3 or parts[0] != "tx" or not parts[1].isdigit():
        return None
    return datetime.fromtimestamp(int(parts[1]) / 1000, timezone.utc)


def _cash_effect(row: Mapping[str, Any]) -> Decimal:
    net, rate = row.get("Net_Amount"), row.get("FX_Rate")
    if str(row["Currency"]).strip().upper() == "THB":
        rate = "1"
    if net in (None, "") or rate in (None, ""):
        raise ValueError(f"{row['Symbol']} on {str(row['Timestamp'])[:10]} has no net amount or exchange rate")
    amount = Decimal(str(net)) * Decimal(str(rate))
    return amount if str(row["Action"]).upper() == "SELL" else -amount


def cash_by_day(
    recorded: Sequence[Mapping[str, Any]], trade_rows: Sequence[dict], cash_from: date, through: date
) -> dict[str, Decimal]:
    """Cash at the end of each day from ``cash_from``, from the recorded snapshots.

    A trade imported days later counts from its trade date, so the money of a sale does not
    disappear between the sale and its import. A snapshot recorded after the import already has it.
    """
    known: dict[str, tuple[int, Decimal, Optional[datetime]]] = {}
    for row in recorded:
        if row.get("Cash_Balance") in (None, ""):
            continue
        day = date.fromisoformat(str(row["Date"])[:10])
        if str(row.get("Snapshot_ID") or "").startswith(REBUILT_ID_PREFIX):
            day -= timedelta(days=1)  # a rebuilt row holds the cash of the day before
        revision = int(row.get("Revision") or 0)
        if day < cash_from or revision < known.get(day.isoformat(), (0,))[0]:
            continue
        stamp = str(row.get("Recorded_At_UTC") or "")
        recorded_at = datetime.fromisoformat(stamp.replace("Z", "+00:00")) if stamp else None
        known[day.isoformat()] = (revision, Decimal(str(row["Cash_Balance"])), recorded_at)
    if not known:
        return {}

    moves = [
        (str(row["Timestamp"])[:10], _imported_at(row), row)
        for row in active_trade_rows(list(trade_rows))
        if str(row.get("Cash_Adjusted") or "").strip().upper() == "YES"
    ]
    result: dict[str, Decimal] = {}
    first = min(known)
    day, (_, cash, recorded_at) = date.fromisoformat(first), known[first]
    since = first
    while day <= through:
        label = day.isoformat()
        if label in known:
            since, (_, cash, recorded_at) = label, known[label]
        result[label] = cash + sum(
            (
                _cash_effect(row)
                for traded, imported, row in moves
                if traded <= label
                and (traded > since or (imported and recorded_at and imported > recorded_at))
            ),
            Decimal("0"),
        )
        day += timedelta(days=1)
    return result


def rebuild_history(
    trade_rows: Sequence[dict],
    prices: Mapping[str, PriceHistory],
    usd_thb: Sequence[tuple[str, Decimal]],
    through: date,
    cash_by_date: Optional[Mapping[str, Decimal]] = None,
) -> RebuiltHistory:
    """Value the portfolio on every day after its first trade, up to and including ``through``.

    Args:
        trade_rows: The whole ledger; reversed trades are ignored.
        prices: Closing prices of every asset traded.
        usd_thb: Daily USD/THB closes, oldest first.
        through: Last day to value.
        cash_by_date: Known cash in THB by date, carried forward; no cash is counted before the first.
    """
    trades = active_trade_rows(list(trade_rows))
    if not trades:
        return RebuiltHistory(rows=[])
    book = LedgerBook(trades, prices, usd_thb)
    cash = DailySeries(sorted((cash_by_date or {}).items()))

    result = RebuiltHistory(rows=[])
    day = date.fromisoformat(min(str(r["Timestamp"])[:10] for r in trades)) + timedelta(days=1)
    while day <= through:
        label, before = day.isoformat(), (day - timedelta(days=1)).isoformat()
        classes: dict[str, Decimal] = {}
        cost = Decimal("0")
        for symbol in book.symbols:
            held = book.position(symbol, before)
            if held is None:
                continue
            price, close_day = book.price_thb(symbol, before)
            fixed = is_coop(prices[symbol].asset_class)  # the last purchase price is the value, however old
            if not fixed and (close_day is None or (day - date.fromisoformat(close_day)).days > _OLD_PRICE_DAYS):
                result.estimated.setdefault(symbol, []).append(label)
            name = prices[symbol].asset_class
            classes[name] = classes.get(name, Decimal("0")) + held.units * price
            cost += held.cost_thb

        known_cash = cash.on_or_before(before)
        cash_thb = known_cash[1] if known_cash else Decimal("0")
        classes = {name: value.quantize(_CENT) for name, value in {"Cash": cash_thb, **classes}.items()}
        nav = sum(classes.values(), Decimal("0"))
        cost = (cost + cash_thb).quantize(_CENT)
        done = [r for r in trades if str(r["Timestamp"])[:10] <= before]
        result.rows.append({
            "Date": label,
            "Snapshot_ID": f"{REBUILT_ID_PREFIX}{label}",
            "Cutoff_UTC": datetime.combine(day, VALUED_AT, BANGKOK_TZ).astimezone(timezone.utc).isoformat(),
            "Total_NAV_THB": nav,
            "Total_Cost": cost,
            "Unrealized_PnL": nav - cost,
            "Cash_Balance": cash_thb,
            "Realized_PnL_YTD": compute_realized_pnl_ytd(done, label),
            "Realized_PnL_Total": compute_realized_pnl_total(done, label),
            "Asset_Class_Values_THB": {name: str(value) for name, value in classes.items()},
        })
        day += timedelta(days=1)
    return result
