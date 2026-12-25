"""What each year earned: built in the background, kept on disk, rebuilt every morning, after each trade and on request."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import json
import logging
import threading
from typing import Any, Callable, Optional, Sequence

from core.market_calendar import BANGKOK_TZ
from tools.portfolio.domain.calculations import active_trade_rows
from tools.portfolio.domain.daily_profit import DayProfit, profit_by_day, recorded_profit
from tools.portfolio.domain.errors import LedgerNotPricedError
from tools.portfolio.domain.history_rebuild import VALUED_AT, valued_by_statement
from tools.portfolio.domain.validator import validate_portfolio_id
from tools.portfolio.domain.yearly_report import build_yearly_report
from tools.portfolio.ports.price_history_port import PriceHistoryPort
from tools.portfolio.ports.repository_port import PortfolioRepositoryPort
from tools.portfolio.ports.yearly_report_port import YearlyReportStorePort
from tools.portfolio.services.ledger_prices import fetch_ledger_prices, require_ledger_matches_holdings

log = logging.getLogger(__name__)

INDEX_FUND = "SPY"  # stands for the S&P 500: same prices, and it can be bought
REPORT_FORMAT = 2  # raise it when the figures or their layout change, so saved reports are rebuilt
_FIRST_RETRY = timedelta(minutes=30)  # doubles after every further failure
_NEEDS_A_CORRECTION = {"split", "totals"}  # trying again with the same trades fails the same way
_MAX_LAG = timedelta(days=7)


@dataclass(frozen=True)
class _Version:
    """What a report was built from; it is out of date as soon as this differs."""

    valued_on: str
    ledger: str


@dataclass(frozen=True)
class _Failure:
    version: _Version
    reason: str
    symbols: tuple[str, ...]
    tries: int
    retry_at: Optional[datetime]


def _start_thread(work: Callable[[], None]) -> None:
    threading.Thread(target=work, name="yearly-report", daemon=True).start()


class YearlyReportService:
    """One per process, so page views and the morning run share a build instead of repeating it."""

    def __init__(
        self,
        repo: PortfolioRepositoryPort,
        prices: PriceHistoryPort,
        store: YearlyReportStorePort,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        start: Callable[[Callable[[], None]], None] = _start_thread,
    ) -> None:
        self._repo = repo
        self._prices = prices
        self._store = store
        self._clock = clock
        self._start = start
        self._lock = threading.Lock()
        self._building: set[str] = set()
        self._saved: dict[str, Optional[dict[str, Any]]] = {}
        self._failures: dict[str, _Failure] = {}

    # --- reading -------------------------------------------------------------------------------

    def get_report(self, portfolio_id: str = "default") -> dict[str, Any]:
        """The latest report, starting a rebuild when it is out of date.

        ``problem`` says why there are no years, or why the ones given are not up to date.
        """
        pid = validate_portfolio_id(portfolio_id)
        trades = self._trades(pid)
        unsupported = _unsupported(trades)
        if unsupported:
            return _answer(None, unsupported)
        version = self._version(trades)
        self._rebuild_if_due(pid, version)
        refreshing = pid in self._building  # read first: a build that ends now is then asked about once more
        saved, failure = self._load(pid), self._failures.get(pid)
        failed = failure is not None and failure.version == version
        problem = {"reason": failure.reason, "symbols": list(failure.symbols)} if failed else None
        return _answer(saved, problem, refreshing)

    def refresh(self, portfolio_id: str = "default") -> dict[str, Any]:
        """Rebuild even when nothing is known to have changed, such as after a fund NAV came out late.

        Answers as ``get_report``.
        """
        pid = validate_portfolio_id(portfolio_id)
        trades = self._trades(pid)
        if not _unsupported(trades):
            self._rebuild_if_due(pid, self._version(trades), asked=True)
        return self.get_report(pid)

    def add_daily_profit(self, portfolio_id: str, rows: Sequence[dict]) -> list[dict]:
        """Add the profit of each day to recorded snapshots, for the calendar and the profit line.

        The profit comes from trades and closes, or from the snapshots themselves where no such report
        exists. The two use the exchange rate of different hours, so one answer never mixes them.
        """
        if not rows:
            return []
        pid = validate_portfolio_id(portfolio_id)
        trades = self._trades(pid)
        days = recorded_profit(rows)
        if not _unsupported(trades):
            self._rebuild_if_due(pid, self._version(trades))
            saved = self._load(pid)
            rebuilt = [
                DayProfit(d["date"], Decimal(d["unrealized"]), Decimal(d["realized"])) for d in (saved["daily"] if saved else [])
            ]
            if rebuilt and date.fromisoformat(days[-1].date) - date.fromisoformat(rebuilt[-1].date) <= _MAX_LAG:
                days = rebuilt
        totals, change = {d.date: d for d in days}, profit_by_day(days)
        return [
            {
                **row,
                "Profit_Unrealized": totals[row["Date"]].unrealized if row["Date"] in totals else None,
                "Profit_Realized": totals[row["Date"]].realized if row["Date"] in totals else None,
                "Profit_Day": change.get(row["Date"]),
            }
            for row in rows
        ]

    # --- building ------------------------------------------------------------------------------

    def rebuild_all_due(self) -> None:
        """Rebuild every report that is out of date, one after the other, and wait for them."""
        for portfolio in self._repo.list_portfolios():
            try:
                trades = self._trades(portfolio.id)
                if not _unsupported(trades) and self._claim(portfolio.id, self._version(trades)):
                    self._build(portfolio.id)
            except Exception:
                log.exception("[YEARLY REPORT %s] | trades not readable", portfolio.id)

    def _rebuild_if_due(self, pid: str, version: _Version, asked: bool = False) -> None:
        if self._claim(pid, version, asked):
            try:
                self._start(lambda: self._build(pid))
            except Exception:
                self._building.discard(pid)
                raise

    def _claim(self, pid: str, version: _Version, asked: bool = False) -> bool:
        """Whether the caller is to rebuild now; nobody else does until ``_build`` is done."""
        with self._lock:
            if pid in self._building or not (asked or self._is_due(pid, version)):
                return False
            if asked:
                self._failures.pop(pid, None)  # pressing the button again must not lengthen the wait
            self._building.add(pid)
            return True

    def _is_due(self, pid: str, version: _Version) -> bool:
        failure = self._failures.get(pid)
        if failure and failure.version == version:  # also after a failed refresh, when the saved report is current
            return failure.retry_at is not None and self._clock() >= failure.retry_at
        saved = self._load(pid)
        return saved is None or _version_of(saved) != version

    def _build(self, pid: str) -> None:
        version = None
        try:
            # Read again: a trade added since then belongs in this report
            trades = self._trades(pid)
            version = self._version(trades)
            require_ledger_matches_holdings(self._repo, pid, trades)
            valued_on = date.fromisoformat(version.valued_on)
            prices = fetch_ledger_prices(
                self._prices, trades, valued_on - timedelta(days=1), INDEX_FUND, self._store.load_closes(pid)
            )
            report = build_yearly_report(trades, prices.assets, prices.usd_thb, prices.index, valued_on)
            built_at = self._clock().astimezone(BANGKOK_TZ).isoformat(timespec="seconds")
            saved = json.loads(
                json.dumps({"format": REPORT_FORMAT, "built_at": built_at, **asdict(version), **asdict(report)}, default=str)
            )
            self._store.save_report(pid, saved)
            self._store.save_closes(pid, prices.assets)
            self._saved[pid] = saved
            self._failures.pop(pid, None)
            log.info("[YEARLY REPORT %s] | %d years, %d days | valued on %s", pid, len(report.years), len(report.daily), valued_on)
        except LedgerNotPricedError as exc:
            self._fail(pid, version, exc.reason, exc.symbols, exc)
        except Exception as exc:
            log.exception("[YEARLY REPORT %s] | failed", pid)
            self._fail(pid, version, "failed", (), exc)
        finally:
            self._building.discard(pid)

    def _fail(self, pid: str, version: Optional[_Version], reason: str, symbols: tuple[str, ...], exc: Exception) -> None:
        if version is None:
            return
        last = self._failures.get(pid)
        tries = last.tries + 1 if last and last.version == version else 1
        wait = None if reason in _NEEDS_A_CORRECTION else _FIRST_RETRY * 2 ** (tries - 1)
        self._failures[pid] = _Failure(version, reason, symbols, tries, self._clock() + wait if wait else None)
        log.warning(
            "[YEARLY REPORT %s] | not updated: %s | %s", pid, exc,
            f"next try in {wait}" if wait else "waiting for a corrected trade",
        )

    # --- state ---------------------------------------------------------------------------------

    def _trades(self, pid: str) -> list[dict]:
        return active_trade_rows(list(self._repo.read_trade_log(pid)))

    def _version(self, trades: Sequence[dict]) -> _Version:
        now = self._clock().astimezone(BANGKOK_TZ)
        # Before the morning valuation the US market may still be trading, so the day before is the latest
        valued_on = now.date() if now.time() >= VALUED_AT else now.date() - timedelta(days=1)
        rows = json.dumps(trades, sort_keys=True, default=str)
        return _Version(valued_on.isoformat(), hashlib.sha256(rows.encode("utf-8")).hexdigest())

    def _load(self, pid: str) -> Optional[dict[str, Any]]:
        if pid not in self._saved:
            saved = self._store.load_report(pid)
            # A build may have finished meanwhile; its report is the newer one
            self._saved.setdefault(pid, saved if saved and saved.get("format") == REPORT_FORMAT else None)
        return self._saved[pid]


def _answer(saved: Optional[dict[str, Any]], problem: Optional[dict[str, Any]], refreshing: bool = False) -> dict[str, Any]:
    return {
        "refreshing": refreshing,
        "problem": problem,
        "built_at": saved["built_at"] if saved else None,
        "late_navs": saved["late_navs"] if saved else [],
        "years": saved["years"] if saved else [],
    }


def _version_of(saved: dict[str, Any]) -> _Version:
    return _Version(saved["valued_on"], saved["ledger"])


def _unsupported(trades: Sequence[dict]) -> Optional[dict[str, Any]]:
    """Why a portfolio cannot have yearly results at all, if so."""
    if not trades:
        return {"reason": "no_trades", "symbols": []}
    statement = valued_by_statement(trades)
    return {"reason": "statement", "symbols": statement} if statement else None
