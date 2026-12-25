"""Replace a portfolio's recorded performance history with one rebuilt from its trades."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from typing import Any, Optional

from tools.portfolio.domain.calculations import (
    active_trade_rows,
    compute_realized_pnl_total,
    compute_realized_pnl_ytd,
)
from tools.portfolio.domain.history_rebuild import RebuiltHistory, cash_by_day, rebuild_history
from tools.portfolio.domain.validator import validate_portfolio_id
from tools.portfolio.ports.performance_port import PerformanceRepositoryPort
from tools.portfolio.ports.price_history_port import PriceHistoryPort
from tools.portfolio.ports.repository_port import PortfolioRepositoryPort

_PRICE_WORKERS = 6
# Prices are needed from before the first trade, across the longest market holiday.
_LEAD_DAYS = 14


@dataclass(frozen=True)
class HistoryRebuildResult:
    rebuilt: RebuiltHistory
    recorded: list[dict[str, Any]]
    backup: Optional[str] = None


class HistoryRebuildService:
    def __init__(
        self,
        repo: PortfolioRepositoryPort,
        perf_repo: PerformanceRepositoryPort,
        price_history: PriceHistoryPort,
    ) -> None:
        self._repo = repo
        self._perf_repo = perf_repo
        self._prices = price_history

    def rebuild(
        self, portfolio_id: str, through: date, cash_from: Optional[date] = None, apply: bool = False
    ) -> HistoryRebuildResult:
        """Rebuild the days up to ``through``; later snapshots are kept, with their realized P/L corrected.

        Args:
            cash_from: Date from which the recorded cash is reliable; no cash is counted before it.
            apply: Write the result. Otherwise nothing is changed.
        """
        pid = validate_portfolio_id(portfolio_id)
        ledger = list(self._repo.read_trade_log(pid))
        trades = active_trade_rows(ledger)
        if not trades:
            raise ValueError(f"portfolio '{pid}' has no trades to rebuild from")
        self._require_ledger_matches_holdings(pid, trades)

        start = (
            date.fromisoformat(min(str(r["Timestamp"])[:10] for r in trades)) - timedelta(days=_LEAD_DAYS)
        ).isoformat()
        assets = {str(r["Symbol"]).strip().upper(): str(r["Currency"]).strip().upper() for r in trades}
        with ThreadPoolExecutor(_PRICE_WORKERS) as pool:
            usd_thb = pool.submit(self._prices.fetch_usd_thb, start)
            closes = {s: pool.submit(self._prices.fetch_closes, s, ccy, start) for s, ccy in assets.items()}
            prices = {s: job.result() for s, job in closes.items()}
            rates = usd_thb.result()

        recorded = self._perf_repo.read_history(portfolio_id=pid)
        cash = cash_by_day(recorded, ledger, cash_from, through) if cash_from else {}
        if apply and not any(str(r["Date"]) > through.isoformat() for r in recorded):
            raise ValueError(f"no snapshot after {through} to continue from; record today's first or rebuild fewer days")
        rebuilt = rebuild_history(ledger, prices, rates, through, cash)
        backup = None
        if apply:
            backup = self._perf_repo.replace_history(
                pid,
                rebuilt.rows,
                keep_after=through.isoformat(),
                realized_total=lambda day: compute_realized_pnl_total(ledger, day),
                realized_ytd=lambda day: compute_realized_pnl_ytd(ledger, day),
            )
        return HistoryRebuildResult(rebuilt, recorded, backup)

    def _require_ledger_matches_holdings(self, portfolio_id: str, trades: list[dict]) -> None:
        """Missing trades would make a plausible but wrong history, so refuse them."""
        units: dict[str, Decimal] = {}
        for row in trades:
            symbol = str(row["Symbol"]).strip().upper()
            signed = Decimal(str(row["Units"])) * (-1 if str(row["Action"]).upper() == "SELL" else 1)
            units[symbol] = units.get(symbol, Decimal("0")) + signed
        for holding in self._repo.load_state(portfolio_id).holdings:
            if holding.asset_type != "Cash" and holding.status == "active":
                symbol = holding.symbol.strip().upper()
                units[symbol] = units.get(symbol, Decimal("0")) - Decimal(str(holding.units))
        different = sorted(symbol for symbol, gap in units.items() if abs(gap) > Decimal("0.0001"))
        if different:
            raise ValueError(f"trades and holdings disagree on {', '.join(different)}")
