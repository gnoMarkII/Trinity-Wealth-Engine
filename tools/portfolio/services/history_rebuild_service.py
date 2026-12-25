"""Replace a portfolio's recorded performance history with one rebuilt from its trades."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any, Mapping, Optional, Sequence

from tools.portfolio.domain.calculations import (
    active_trade_rows,
    compute_realized_pnl_total,
    compute_realized_pnl_ytd,
)
from tools.portfolio.domain.history_rebuild import (
    REBUILT_ID_PREFIX,
    RebuiltHistory,
    cash_by_day,
    rebuild_history,
)
from tools.portfolio.domain.validator import validate_portfolio_id
from tools.portfolio.ports.performance_port import PerformanceRepositoryPort
from tools.portfolio.ports.price_history_port import PriceHistoryPort
from tools.portfolio.ports.repository_port import PortfolioRepositoryPort
from tools.portfolio.services.ledger_prices import fetch_ledger_prices, require_ledger_matches_holdings


@dataclass(frozen=True)
class HistoryRebuildResult:
    rebuilt: RebuiltHistory
    recorded: list[dict[str, Any]]
    backup: Optional[str] = None


def _realized_in(snapshot: Mapping[str, Any], trades: Sequence[dict]) -> tuple[Decimal, Decimal]:
    """Realized P/L behind a snapshot, since the first trade and in its year.

    A rebuilt snapshot holds the trades of the days before, not those of its own day.
    """
    day = str(snapshot["Date"])[:10]
    if str(snapshot.get("Snapshot_ID") or "").startswith(REBUILT_ID_PREFIX):
        trades = [r for r in trades if str(r["Timestamp"])[:10] < day]
    return compute_realized_pnl_total(trades, day), compute_realized_pnl_ytd(trades, day)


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
        require_ledger_matches_holdings(self._repo, pid, trades)
        prices = fetch_ledger_prices(self._prices, trades, through)

        recorded = self._perf_repo.read_history(portfolio_id=pid)
        cash = cash_by_day(recorded, ledger, cash_from, through) if cash_from else {}
        if apply and not any(str(r["Date"]) > through.isoformat() for r in recorded):
            raise ValueError(f"no snapshot after {through} to continue from; record today's first or rebuild fewer days")
        rebuilt = rebuild_history(ledger, prices.assets, prices.usd_thb, through, cash)
        backup = None
        if apply:
            backup = self._perf_repo.replace_history(
                pid,
                rebuilt.rows,
                keep_after=through.isoformat(),
                realized=lambda snapshot: _realized_in(snapshot, trades),
            )
        return HistoryRebuildResult(rebuilt, recorded, backup)
