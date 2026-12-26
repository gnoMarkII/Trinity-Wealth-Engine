"""What a change between two recorded portfolio states says about money moved in or out."""
from __future__ import annotations

from collections import defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable, Mapping, Optional

_ZERO = Decimal("0")
_UNITS_TOLERANCE = Decimal("0.000001")
_MONEY_TOLERANCE = Decimal("0.02")
# Confirmations arrive a few days late. An older trade brings a gain that is not of these days.
_LATE_TRADE_DAYS = 7
_TRADE_FIELDS = ("Action", "Symbol", "Units", "Price", "Net_Amount", "Currency", "Cash_Adjusted")


def _number(value: Any) -> Decimal:
    number = Decimal(str(value))
    if not number.is_finite():
        raise ValueError(f"not a finite number: {value!r}")
    return number


def _units(payload: Mapping[str, Any]) -> dict[str, Decimal]:
    units: dict[str, Decimal] = defaultdict(lambda: _ZERO)
    for holding in payload["state"].get("holdings") or []:
        units[str(holding["symbol"]).upper()] += _number(holding.get("units") or 0)
    return units


def _income(payload: Mapping[str, Any]) -> dict[str, Decimal]:
    """Cash added by recorded income, per cash holding."""
    cash: dict[str, Decimal] = defaultdict(lambda: _ZERO)
    for r in payload["state"].get("income_records") or []:
        if r.get("cash_amount") is None:
            cash["CASH_THB"] += _number(r["amount_thb"])
        else:
            cash[f"CASH_{r['cash_currency']}"] += _number(r["cash_amount"])
    return cash


def _already_in_cash(payload: Mapping[str, Any]) -> Decimal:
    """Dividends confirmed as part of the balance: owed no more, and the cash came in earlier unexplained."""
    records = payload["state"].get("income_records") or []
    return sum((_number(r["amount_thb"]) for r in records if r.get("cash_amount") == 0), _ZERO)


def _trades(payload: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {str(row["Transaction_ID"]): row for row in payload.get("ledger_rows") or []}


def money_from_outside_thb(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    recorded_on: date,
    cash_flows: Iterable[Mapping[str, Any]] = (),
) -> Optional[Decimal]:
    """Money that trades brought in (+) or took out (-) past the portfolio's cash, in THB.

    ``cash_flows`` are the deposits and withdrawals recorded with ``after``; they are only used to
    explain its cash, not counted here. None when the change is not fully explained: a corrected,
    cancelled or removed trade, units typed in by hand, an imported statement or a reset.
    """
    try:
        return _money_from_outside_thb(before, after, recorded_on, cash_flows)
    except (KeyError, TypeError, ValueError, InvalidOperation):
        return None


def _money_from_outside_thb(
    before: Mapping[str, Any], after: Mapping[str, Any], recorded_on: date, cash_flows: Iterable[Mapping[str, Any]]
) -> Optional[Decimal]:
    old_units, new_units = _units(before), _units(after)
    old_trades, new_trades = _trades(before), _trades(after)
    moved = {
        symbol: new_units[symbol] - old_units[symbol]
        for symbol in {*old_units, *new_units}
        if new_units[symbol] != old_units[symbol]
    }
    added = [row for tx_id, row in new_trades.items() if tx_id not in old_trades]
    outside = _already_in_cash(before) - _already_in_cash(after)
    if not moved and not added:
        return outside.quantize(Decimal("0.01"))  # prices, buckets, notes

    for tx_id, old in old_trades.items():
        new = new_trades.get(tx_id)
        if new is None or any(str(old.get(f) or "") != str(new.get(f) or "") for f in _TRADE_FIELDS):
            return None

    explained: dict[str, Decimal] = defaultdict(lambda: _ZERO)
    for symbol, amount in _income(after).items():
        explained[symbol] += amount
    for symbol, amount in _income(before).items():
        explained[symbol] -= amount
    for flow in cash_flows:
        explained[f"CASH_{flow['currency']}".upper()] += _number(flow["amount_native_decimal"])

    for row in added:
        action = str(row["Action"]).upper()
        if action not in ("BUY", "SELL"):
            return None
        if (recorded_on - date.fromisoformat(str(row["Timestamp"])[:10])).days > _LATE_TRADE_DAYS:
            return None
        currency = str(row["Currency"]).upper()
        sign = 1 if action == "BUY" else -1
        paid = sign * _number(row["Net_Amount"])
        explained[str(row["Symbol"]).upper()] += sign * _number(row["Units"])
        if str(row.get("Cash_Adjusted") or "YES").strip().upper() == "YES":
            explained[f"CASH_{currency}"] -= paid
        elif currency == "THB":
            outside += paid
        else:
            outside += paid * _number(row["FX_Rate"])

    for symbol in {*moved, *explained}:
        tolerance = _MONEY_TOLERANCE if symbol.startswith("CASH_") else _UNITS_TOLERANCE
        if abs(moved.get(symbol, _ZERO) - explained[symbol]) > tolerance:
            return None
    return outside.quantize(Decimal("0.01"))
