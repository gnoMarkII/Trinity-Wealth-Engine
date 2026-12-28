"""Dividends of cooperative shares: one round for each accounting year whose rate the user entered.

A round waits with an estimate until its money is recorded. The estimate is worked out again on every save,
so no path that changes trades can leave it behind; a year already paid is not touched.
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from typing import Iterator, Optional, Sequence

from core.portfolio.coop_dividend import check_year, estimate_dividend, full_month_units, month_end_after, pays_for
from core.portfolio.security_identity import is_coop
from tools.portfolio.domain.calculations import (
    active_trade_rows,
    is_recorded_dividend,
    resolve_dividend_withholding_rate,
)
from tools.portfolio.domain.constants import DIVIDENDS_CONFIRMED_FROM
from tools.portfolio.domain.ledger_change import LedgerChange
from tools.portfolio.domain.models import CoopDividendYear, DividendRound, Holding, PortfolioState

_ZERO = Decimal("0")
_CENT = Decimal("0.01")


def _held(state: PortfolioState, symbol: str) -> Optional[Holding]:
    return next((h for h in state.holdings if h.symbol == symbol), None)


def _rounds_of(state: PortfolioState, symbol: str) -> Iterator[DividendRound]:
    holding = _held(state, symbol)
    yield from (holding.dividend_rounds or []) if holding else []
    yield from (r for r in state.closed_dividend_rounds if r.symbol == symbol)


def _year_end(rnd: DividendRound) -> date:
    return date.fromisoformat(rnd.coop_year.year_end)


def _is_estimate(rnd: DividendRound) -> bool:
    return rnd.coop_year is not None and rnd.status == "upcoming"


def set_year(
    state: PortfolioState, symbol: str, year_end: date, rate_percent: Decimal, pay_date: date, today: date
) -> None:
    """Enter or change the rate of one accounting year. Its amount is worked out when the portfolio is saved."""
    check_year(year_end, rate_percent, pay_date, date.fromisoformat(DIVIDENDS_CONFIRMED_FROM), today)
    holding = _held(state, symbol)
    years = [r for r in _rounds_of(state, symbol) if r.coop_year is not None]
    current = next((r for r in years if _year_end(r) == year_end), None)
    if current is None and (holding is None or not is_coop(holding.asset_type)):
        raise ValueError(f"ไม่พบหุ้นสหกรณ์ {symbol} ในพอร์ต")
    if current is not None and not _is_estimate(current):
        raise ValueError("ปันผลของปีบัญชีนี้รับแล้ว แก้อัตราไม่ได้")
    clash = next(
        (r for r in years if r is not current
         and month_end_after(year_end, -12) < _year_end(r) < month_end_after(year_end, 12)),
        None,
    )
    if clash is not None:
        raise ValueError(f"ปีบัญชีทับกับปีที่สิ้นสุด {clash.coop_year.year_end}")

    year = CoopDividendYear(year_end=year_end.isoformat(), rate_percent=float(rate_percent), pay_date=pay_date.isoformat())
    if current is not None:
        current.coop_year, current.pay_date = year, year.pay_date
        return
    # The money may have been recorded before the rate was known
    paid = next(
        (r for r in _rounds_of(state, symbol)
         if r.coop_year is None and is_recorded_dividend(r) and pays_for(year_end, date.fromisoformat(r.pay_date or r.ex_date))),
        None,
    )
    if paid is not None:
        paid.coop_year, paid.ex_date = year, year.year_end
        return
    waiting = DividendRound(
        symbol=symbol, ex_date=year.year_end, pay_date=year.pay_date, dps=0.0, currency="THB", units_held=0.0,
        status="upcoming", fx_source="native", origin="synced", coop_year=year,
    )
    holding.dividend_rounds = sorted([*(holding.dividend_rounds or []), waiting], key=lambda r: r.ex_date, reverse=True)


def remove_year(state: PortfolioState, symbol: str, year_end: date) -> None:
    rnd = next((r for r in _rounds_of(state, symbol) if r.coop_year is not None and _year_end(r) == year_end), None)
    if rnd is None:
        raise ValueError(f"ไม่พบปีบัญชี {year_end} ของ {symbol}")
    if not _is_estimate(rnd):
        raise ValueError("ปันผลของปีบัญชีนี้รับแล้ว ให้ลบที่รายได้ที่บันทึกไว้")
    _drop(state, rnd)


def _drop(state: PortfolioState, rnd: DividendRound) -> None:
    for h in state.holdings:
        if any(r is rnd for r in h.dividend_rounds or []):
            h.dividend_rounds = [r for r in h.dividend_rounds if r is not rnd]
            _sum_waiting(h)
    state.closed_dividend_rounds = [r for r in state.closed_dividend_rounds if r is not rnd]


def waiting_year(state: PortfolioState, symbol: str, paid_on: str) -> Optional[DividendRound]:
    """The accounting year that money received on ``paid_on`` pays for, if it is still waiting."""
    day = date.fromisoformat(paid_on)
    return next((r for r in _rounds_of(state, symbol) if _is_estimate(r) and pays_for(_year_end(r), day)), None)


def year_settled_by(state: PortfolioState, symbol: Optional[str], income_id: str) -> Optional[DividendRound]:
    return next(
        (r for r in _rounds_of(state, symbol or "") if r.coop_year is not None and r.income_id == income_id), None
    )


def settle(rnd: DividendRound, income_id: str, amount: Decimal, paid_on: str) -> None:
    """Put the amount that really came in, on the day it did, in place of the estimate."""
    received = float(amount.quantize(_CENT, rounding=ROUND_HALF_UP))
    rnd.status, rnd.origin, rnd.income_id, rnd.pay_date = "received", "recorded", income_id, paid_on
    rnd.net_native = rnd.net_thb = received


def _sum_waiting(h: Holding) -> None:
    """Only what waits: the total received may be the user's own figure."""
    waiting = sum((Decimal(str(r.net_thb)) for r in h.dividend_rounds or [] if r.status == "upcoming"), _ZERO)
    h.upcoming_dividend_thb = h.upcoming_dividend_native = waiting


def _estimate(rnd: DividendRound, holding: Optional[Holding], trades: Sequence[dict]) -> None:
    year = rnd.coop_year
    year_end = _year_end(rnd)
    own = [r for r in trades if str(r.get("Symbol") or "").strip().upper() == rnd.symbol]
    moves = [
        (date.fromisoformat(str(r["Timestamp"])[:10]),
         Decimal(str(r["Units"])) * (1 if str(r["Action"]).upper() == "BUY" else -1))
        for r in own if str(r.get("Action") or "").upper() in ("BUY", "SELL")
    ]
    now = Decimal(str(holding.units)) if holding else _ZERO
    # Units on hand without a trade have been there all along
    opening = max(now - sum((units for _, units in moves), _ZERO), _ZERO)
    months = full_month_units(year_end, opening, moves)
    bought = [r for r in own if str(r["Action"]).upper() == "BUY" and str(r["Timestamp"])[:10] <= year.year_end]
    latest = max(bought, key=lambda r: str(r["Timestamp"]), default=None)
    price = Decimal(str(latest["Price"] if latest else (holding.avg_cost_thb if holding else None) or 0))
    gross = estimate_dividend(months, price, Decimal(str(year.rate_percent)))
    # Once withdrawn, the rate set for the shares is only on the round
    tax = resolve_dividend_withholding_rate(
        holding.dividend_withholding_rate, "THB", holding.asset_type
    ) if holding else Decimal(str(rnd.tax_rate))
    net = (gross * (1 - tax)).quantize(_CENT, rounding=ROUND_HALF_UP)
    units = months[-1]
    rnd.units_held = float(units)
    rnd.dps = float((gross / units).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)) if units else 0.0
    rnd.tax_rate = float(tax)
    rnd.gross_native = rnd.gross_thb = float(gross)
    rnd.net_native = rnd.net_thb = float(net)


def refresh_estimates(state: PortfolioState, rows: Sequence[dict]) -> None:
    """Work out every waiting year again from the ledger as it will be saved."""
    trades = active_trade_rows(list(rows))
    for h in state.holdings:
        waiting = [r for r in h.dividend_rounds or [] if _is_estimate(r)]
        if not waiting:
            continue
        if not is_coop(h.asset_type):  # its type was corrected
            h.dividend_rounds = [r for r in h.dividend_rounds if not _is_estimate(r)]
        for rnd in waiting:
            _estimate(rnd, h, trades)
        _sum_waiting(h)
    for rnd in state.closed_dividend_rounds:
        if _is_estimate(rnd):
            _estimate(rnd, _held(state, rnd.symbol), trades)


def has_estimates(state: PortfolioState) -> bool:
    held = (r for h in state.holdings for r in h.dividend_rounds or [])
    return any(_is_estimate(r) for r in [*held, *state.closed_dividend_rounds])


def rows_after(before: Sequence[dict], change: LedgerChange) -> list[dict]:
    if change.kind == "replace_all":
        return list(change.rows or [])
    return [*before, *([change.row] if change.kind == "append" and change.row else [])]
