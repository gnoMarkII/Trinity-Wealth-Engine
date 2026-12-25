"""Closing prices of every asset in a trade ledger, for whatever values the past from trades."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
import logging
from typing import Mapping, Optional, Sequence

from tools.portfolio.domain.errors import LedgerNotPricedError
from tools.portfolio.domain.history_rebuild import PriceHistory, symbol_of
from tools.portfolio.ports.price_history_port import PriceHistoryPort
from tools.portfolio.ports.repository_port import PortfolioRepositoryPort

log = logging.getLogger(__name__)

_PRICE_WORKERS = 6
# Prices are needed from before the first trade, across the longest market holiday.
_LEAD = timedelta(days=14)
# This long after the last sale of an asset every close it needs is out, late fund NAVs included.
_CLOSES_FINAL_AFTER = timedelta(days=14)
_NO_UNITS = Decimal("0.0001")


@dataclass(frozen=True)
class LedgerPrices:
    assets: dict[str, PriceHistory]
    usd_thb: tuple[tuple[str, Decimal], ...]
    index: tuple[tuple[str, Decimal], ...] = ()


def _units_left(trades: Sequence[dict]) -> dict[str, Decimal]:
    units: dict[str, Decimal] = {}
    for row in trades:
        signed = Decimal(str(row["Units"])) * (-1 if str(row["Action"]).upper() == "SELL" else 1)
        units[symbol_of(row)] = units.get(symbol_of(row), Decimal("0")) + signed
    return units


def require_ledger_matches_holdings(repo: PortfolioRepositoryPort, portfolio_id: str, trades: Sequence[dict]) -> None:
    """Missing trades would make a plausible but wrong history, so refuse them."""
    units = _units_left(trades)
    for holding in repo.load_state(portfolio_id).holdings:
        if holding.asset_type != "Cash" and holding.status == "active":
            symbol = holding.symbol.strip().upper()
            units[symbol] = units.get(symbol, Decimal("0")) - Decimal(str(holding.units))
    different = sorted(symbol for symbol, gap in units.items() if abs(gap) > _NO_UNITS)
    if different:
        raise LedgerNotPricedError("holdings", different, f"trades and holdings disagree on {', '.join(different)}")


def fetch_ledger_prices(
    source: PriceHistoryPort,
    trades: Sequence[dict],
    through: date,
    index: Optional[str] = None,
    kept: Optional[Mapping[str, PriceHistory]] = None,
) -> LedgerPrices:
    """Read the closes of every asset traded, USD/THB and one US index fund.

    Args:
        trades: The ledger without reversed trades.
        through: Last day the closes are for.
        kept: Closes read on an earlier day. They stand in for an asset that has been sold, whose ticker
            may be gone by now.

    Raises:
        LedgerNotPricedError: naming every asset that has no closes.
    """
    days: dict[str, list[str]] = {}
    currency: dict[str, str] = {}
    for row in trades:
        days.setdefault(symbol_of(row), []).append(str(row["Timestamp"])[:10])
        currency[symbol_of(row)] = str(row["Currency"]).strip().upper()
    sold = {
        symbol: kept[symbol]
        for symbol, units in _units_left(trades).items()
        if kept and symbol in kept and abs(units) <= _NO_UNITS and kept[symbol].closes[0][0] <= min(days[symbol])
    }
    assets = {s: closes for s, closes in sold.items() if date.fromisoformat(max(days[s])) < through - _CLOSES_FINAL_AFTER}

    def start(traded: Sequence[str]) -> str:
        return (date.fromisoformat(min(traded)) - _LEAD).isoformat()

    first = start([day for traded in days.values() for day in traded])
    with ThreadPoolExecutor(_PRICE_WORKERS) as pool:
        rates = pool.submit(source.fetch_usd_thb, first)
        index_closes = pool.submit(source.fetch_closes, index, "USD", first) if index else None
        jobs = {
            s: pool.submit(source.fetch_closes, s, currency[s], start(traded)) for s, traded in days.items() if s not in assets
        }
    missing = []
    for symbol, job in jobs.items():
        if job.exception() is None:
            assets[symbol] = job.result()
        elif symbol in sold:
            log.warning("[CLOSES %s] | not available: %s | sold, using the closes read before", symbol, job.exception())
            assets[symbol] = sold[symbol]
        else:
            missing.append((symbol, job.exception()))
    missing += [
        (name, job.exception()) for name, job in (("USD/THB", rates), (index, index_closes)) if job and job.exception()
    ]
    if missing:
        raise LedgerNotPricedError(
            "prices", [name for name, _ in missing], "; ".join(f"{name}: {problem}" for name, problem in missing)
        )
    return LedgerPrices(assets, rates.result(), index_closes.result().closes if index_closes else ())
