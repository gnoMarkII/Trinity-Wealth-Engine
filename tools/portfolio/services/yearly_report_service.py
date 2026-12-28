"""What each period earned: built in the background, kept on disk, rebuilt every morning, after each trade and on request."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import logging
import threading
from typing import Any, Callable, Optional, Sequence

from core.market_calendar import BANGKOK_TZ
from core.portfolio.security_identity import is_coop
from tools.portfolio.domain.calculations import active_trade_rows
from tools.portfolio.domain.errors import LedgerNotPricedError
from tools.portfolio.domain.history_rebuild import VALUED_AT, cash_by_day, symbol_of, valued_by_statement
from tools.portfolio.domain.trading_summary import money_moves
from tools.portfolio.domain.validator import validate_portfolio_id
from tools.portfolio.domain.yearly_report import RECENT_DAYS, build_yearly_report
from tools.portfolio.ports.performance_port import PerformanceRepositoryPort
from tools.portfolio.ports.price_history_port import PriceHistoryPort
from tools.portfolio.ports.repository_port import PortfolioRepositoryPort
from tools.portfolio.ports.yearly_report_port import YearlyReportStorePort
from tools.portfolio.services.ledger_prices import fetch_ledger_prices, require_ledger_matches_holdings

log = logging.getLogger(__name__)

INDEX_FUND = "SPY"  # stands for the S&P 500: same prices, and it can be bought
REPORT_FORMAT = 5  # raise it when the figures or their layout change, so saved reports are rebuilt
_NO_END = "9999-12-31"
_FIRST_RETRY = timedelta(minutes=30)  # doubles after every further failure
_NEEDS_A_CORRECTION = {"split", "totals"}  # trying again with the same trades fails the same way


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
        snapshots: PerformanceRepositoryPort,
        prices: PriceHistoryPort,
        store: YearlyReportStorePort,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        start: Callable[[Callable[[], None]], None] = _start_thread,
    ) -> None:
        self._repo = repo
        self._snapshots = snapshots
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
        coop = [row for row in trades if is_coop(row.get("Asset_Type"))]
        not_counted = sorted({symbol_of(row) for row in coop})
        unsupported = _unsupported(trades)
        if unsupported:
            return {**_answer(None, unsupported), "not_counted": not_counted}
        version = self._version(trades)
        self._rebuild_if_due(pid, version)
        refreshing = pid in self._building  # read first: a build that ends now is then asked about once more
        saved, failure = self._load(pid), self._failures.get(pid)
        failed = failure is not None and failure.version == version
        problem = {"reason": failure.reason, "symbols": list(failure.symbols)} if failed else None
        answer = {**_answer(saved, problem, refreshing), "not_counted": not_counted}
        return self._with_money(pid, answer, {str(row["Transaction_ID"]) for row in coop})

    def _with_money(self, pid: str, answer: dict[str, Any], coop_trades: set[str]) -> dict[str, Any]:
        """Dividends and deposits are read fresh: they change without a trade, and no return depends on them."""
        if not answer["years"]:
            return answer
        state = self._repo.load_state(pid)
        rounds = [*(r for h in state.holdings for r in h.dividend_rounds or []), *state.closed_dividend_rounds]
        # Only a portfolio kept in the transaction store has these on record
        reader = getattr(self._repo, "cash_flow_events_since_reset", None)
        recorded = reader(pid) if callable(reader) else []
        # What paid for shares that are not in this report is not either
        flows = [flow for flow in recorded if flow["payload"].get("trade_id") not in coop_trades]

        def within(period: Optional[dict[str, Any]], start: str, end: str) -> Optional[dict[str, Any]]:
            return period and {**period, "money": asdict(money_moves(rounds, flows, start, end, state.fx_rates.get("USDTHB")))}

        recent = answer["recent"]
        day_after = recent and (date.fromisoformat(recent["last_day"]) - timedelta(days=RECENT_DAYS - 1)).isoformat()
        return {
            **answer,
            "recent": within(recent, day_after or "", _NO_END),
            "years": [within(y, f"{y['year']}-01-01", f"{y['year']}-12-31") for y in answer["years"]],
            "since_start": within(answer["since_start"], "", _NO_END),
        }

    def refresh(self, portfolio_id: str = "default") -> dict[str, Any]:
        """Rebuild even when nothing is known to have changed, such as after a fund NAV came out late.

        Answers as ``get_report``.
        """
        pid = validate_portfolio_id(portfolio_id)
        trades = self._trades(pid)
        if not _unsupported(trades):
            self._rebuild_if_due(pid, self._version(trades), asked=True)
        return self.get_report(pid)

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
            cash = cash_by_day(self._snapshots.read_history(pid), trades, date.min, valued_on)
            measured = _with_a_market(trades)
            prices = fetch_ledger_prices(self._prices, measured, INDEX_FUND, self._store.load_closes(pid))
            report = build_yearly_report(measured, prices.assets, prices.usd_thb, prices.index, valued_on, cash)
            built_at = self._clock().astimezone(BANGKOK_TZ).isoformat(timespec="seconds")
            saved = json.loads(
                json.dumps({"format": REPORT_FORMAT, "built_at": built_at, **asdict(version), **asdict(report)}, default=str)
            )
            self._store.save_report(pid, saved)
            self._store.save_closes(pid, prices.assets)
            self._saved[pid] = saved
            self._failures.pop(pid, None)
            log.info("[YEARLY REPORT %s] | %d years | valued on %s", pid, len(report.years), valued_on)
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
        "cash_from": saved["cash_from"] if saved else None,
        "recent": saved["recent"] if saved else None,
        "years": saved["years"] if saved else [],
        "since_start": saved["since_start"] if saved else None,
    }


def _version_of(saved: dict[str, Any]) -> _Version:
    return _Version(saved["valued_on"], saved["ledger"])


def _with_a_market(trades: Sequence[dict]) -> list[dict]:
    """Trades that count in the results: cooperative shares would only pull every return towards zero."""
    return [row for row in trades if not is_coop(row.get("Asset_Type"))]


def _unsupported(trades: Sequence[dict]) -> Optional[dict[str, Any]]:
    """Why a portfolio cannot have yearly results at all, if so."""
    if not _with_a_market(trades):
        return {"reason": "no_trades", "symbols": []}
    statement = valued_by_statement(trades)
    return {"reason": "statement", "symbols": statement} if statement else None
