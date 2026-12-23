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
from tools.portfolio.domain.calculations import (
    active_trade_rows,
    compute_realized_pnl_total,
    compute_realized_pnl_ytd,
    replay_symbol_ledger,
)

_CENT = Decimal("0.01")
_NO_UNITS = Decimal("1e-6")
_OLD_PRICE_DAYS = 7
VALUED_AT = time(6, 0)
REBUILT_ID_PREFIX = "REBUILT-"


@dataclass(frozen=True)
class PriceHistory:
    """Closing prices of one asset in its own currency, oldest first."""

    asset_class: str
    closes: tuple[tuple[str, Decimal], ...]
    split_dates: tuple[str, ...] = ()


@dataclass(frozen=True)
class RebuiltHistory:
    rows: list[dict[str, Any]]
    # Assets valued at their last trade price, or at a close over a week old: name -> days affected
    estimated: dict[str, list[str]] = field(default_factory=dict)


class _Series:
    def __init__(self, closes: Sequence[tuple[str, Decimal]]) -> None:
        self._days = [day for day, _ in closes]
        self._values = [value for _, value in closes]

    def on_or_before(self, day: str) -> Optional[tuple[str, Decimal]]:
        at = bisect_right(self._days, day)
        return (self._days[at - 1], self._values[at - 1]) if at else None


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


def _reject_unsupported(symbol: str, trades: list[dict], history: PriceHistory, steps: list[_Position]) -> None:
    if any(str(r.get("Action") or "").upper() not in ("BUY", "SELL") for r in trades):
        raise ValueError(f"{symbol} is valued by statement, which cannot be rebuilt from prices")
    for split in history.split_dates:
        # Closes before a split are restated for it, even when the asset was sold by then
        if steps[0].since < split:
            raise ValueError(f"{symbol} was split on {split}, after it was bought; its closes do not match the units")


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

    by_symbol: dict[str, list[dict]] = {}
    for row in trades:
        by_symbol.setdefault(str(row["Symbol"]).strip().upper(), []).append(row)
    missing = sorted(set(by_symbol) - set(prices))
    if missing:
        raise ValueError(f"no price history for {', '.join(missing)}")

    currency = {s: str(rows[0]["Currency"]).strip().upper() for s, rows in by_symbol.items()}
    steps = {s: _positions(s, currency[s], rows) for s, rows in by_symbol.items()}
    for symbol, rows in by_symbol.items():
        _reject_unsupported(symbol, rows, prices[symbol], steps[symbol])
    closes = {s: _Series(prices[s].closes) for s in by_symbol}
    fx = _Series(usd_thb)
    cash = _Series(sorted((cash_by_date or {}).items()))

    result = RebuiltHistory(rows=[])
    day = date.fromisoformat(min(str(r["Timestamp"])[:10] for r in trades)) + timedelta(days=1)
    while day <= through:
        label, before = day.isoformat(), (day - timedelta(days=1)).isoformat()
        rate = fx.on_or_before(before)
        if rate is None:
            raise ValueError(f"no USD/THB rate on or before {before}")
        classes: dict[str, Decimal] = {}
        cost = Decimal("0")
        for symbol, positions in steps.items():
            at = bisect_right([p.since for p in positions], before)
            if not at or positions[at - 1].units <= _NO_UNITS:
                continue
            held = positions[at - 1]
            close = closes[symbol].on_or_before(before)
            if close is None:
                price = held.last_trade_price
            else:
                price = close[1]
            if close is None or (day - date.fromisoformat(close[0])).days > _OLD_PRICE_DAYS:
                result.estimated.setdefault(symbol, []).append(label)
            value = held.units * price * (rate[1] if currency[symbol] == "USD" else Decimal("1"))
            name = prices[symbol].asset_class
            classes[name] = classes.get(name, Decimal("0")) + value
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
