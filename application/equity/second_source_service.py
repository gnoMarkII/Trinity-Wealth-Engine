"""Once a week, compares the figures behind each stock's analysis with what the company filed. No AI."""
from __future__ import annotations

import logging
import threading
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence

from core.data_health import Outcome, reason_of, report
from core.equity_analytics.second_source import Comparison, FiguresInUse, FiledFigures, compare, newer_filed_period
from core.market_calendar import BANGKOK_TZ
from core.portfolio.security_identity import resolve_security_identity, share_class_key

log = logging.getLogger(__name__)

EVERY = timedelta(days=7)
MAX_TRIES_A_DAY = 3


class PortfoliosPort(Protocol):
    def list_portfolios(self) -> Sequence[Any]: ...

    def get_structured_portfolio_state(self, *, refresh_prices: bool, portfolio_id: str) -> Any: ...


class ComparedDaysPort(Protocol):
    """The day each stock was last compared; it has to outlive a restart, which happens at every sign-in."""

    def load(self) -> Dict[str, date]: ...

    def save(self, days: Mapping[str, date]) -> None: ...


class SecondSourceService:
    def __init__(
        self,
        portfolios: PortfoliosPort,
        analyses: Callable[[], Sequence[Mapping[str, Any]]],
        in_use: Callable[[str], FiguresInUse],
        filed: Callable[[str], FiledFigures],
        days: ComparedDaysPort,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._portfolios, self._analyses = portfolios, analyses
        self._in_use, self._filed = in_use, filed
        self._days, self._clock = days, clock
        self._tries: Counter[tuple[str, date]] = Counter()
        self._running = threading.Lock()

    def compare_all_due(self) -> None:
        """Only US companies: the SEC has no Thai ones."""
        if not self._running.acquire(blocking=False):
            return
        try:
            today = self._clock().astimezone(BANGKOK_TZ).date()
            self._tries = Counter({key: n for key, n in self._tries.items() if key[1] == today})
            stocks = self._stocks()
            days = {symbol: day for symbol, day in self._days.load().items() if symbol in stocks}
            for symbol in stocks:
                if (symbol in days and today - days[symbol] < EVERY) or self._tries[symbol, today] >= MAX_TRIES_A_DAY:
                    continue
                self._tries[symbol, today] += 1
                if self._compare(symbol, today):
                    days[symbol] = today
                    self._days.save(days)
        finally:
            self._running.release()

    def _compare(self, symbol: str, today: date) -> bool:
        try:
            used, filed = self._in_use(symbol), self._filed(symbol)
            found, newer = compare(used, filed), newer_filed_period(used, filed, today)
        except Exception as exc:
            log.warning("[SECOND SOURCE] | %s | not compared: %s", symbol, type(exc).__name__)
            report("equity.second_source", Outcome.FAILED, symbol, reason_of(exc))
            return False
        if used.year_end is None and filed.net_income:
            # The company has accounts, so an empty answer is a gap at the other source and not a fund
            report("equity.second_source", Outcome.FAILED, symbol, "no accounts")
            return False
        if found.differences or newer:
            log.warning("[SECOND SOURCE] | %s | %s", symbol, _reason(found, newer))
            report("equity.second_source", Outcome.SUSPECT, symbol, _reason(found, newer))
        else:
            # A fund, or a company abroad whose newest report has no figures at the SEC yet, has nothing to compare
            report("equity.second_source", Outcome.OK if found.compared else Outcome.EMPTY, symbol)
        return True

    def _stocks(self) -> List[str]:
        """Held or analysed before, in one spelling."""
        rows: List[tuple[Any, ...]] = []
        for portfolio in self._portfolios.list_portfolios():
            state = self._portfolios.get_structured_portfolio_state(refresh_prices=False, portfolio_id=portfolio.id)
            rows += [
                (h.symbol, getattr(h, "market", None), getattr(h, "company_name", None), h.asset_type)
                for h in state.holdings or ()
            ]
        rows += [(a["ticker"], a.get("market"), None, None) for a in self._analyses()]
        found = set()
        for symbol, market, name, asset_type in rows:
            identity = resolve_security_identity(symbol, market, name, asset_type)
            if identity.market == "US" and identity.asset_type in ("EQUITY", "REIT"):
                found.add(share_class_key(symbol))
        return sorted(found)


def _reason(found: Comparison, newer: Optional[date] = None) -> str:
    """The page turns this into Thai."""
    parts = [f"newer {newer}"] if newer else []
    return "against filing: " + ", ".join([*parts, *(f"{d.figure} {d.percent:+d}%" for d in found.differences)])
