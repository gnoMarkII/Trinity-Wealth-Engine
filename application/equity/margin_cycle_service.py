"""The margin of a company over the years, with what its price did after each high.

Worked out without AI and kept for a day. Shown on the web pages and told to the AI that writes
about a stock, the round table, NotebookLM and the arena: no score or advice is worked out from it.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal
import logging
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence

from application.equity.ports import AssetResolverPort
from application.equity.validation import validate_ticker
from core.equity_analytics.cyclical_footing import Accounts, Prices, Today, book_value, debt_load
from core.equity_analytics.margin_cycle import (
    CYCLES_OF_A_CYCLICAL, FEWEST_QUARTERS, LASTING, LASTING_OF_YEARS, Margin, beats_pct, cycles, follows_a_gap, is_seasonal, margins,
    normal_earnings, price_result, yearly_operating_margins,
)
from core.portfolio.security_identity import resolve_market

log = logging.getLogger(__name__)

KEPT = timedelta(days=1)
TRY_AGAIN = timedelta(minutes=10)
STILL_REPORTED = timedelta(days=250)  # since the newest quarter; some companies stop filing these lines
FORM = 3  # of what is kept; another number reads everything again


class MarginCycleSourcePort(Protocol):
    """Each raises when its source does not answer."""

    def accounts(self, symbol: str) -> Accounts: ...

    def prices(self, symbol: str) -> Prices: ...

    def today(self, symbol: str) -> Optional[Today]:
        """In the currency of the accounts."""
        ...


class MarginCycleStorePort(Protocol):
    def load(self, symbol: str) -> Optional[Dict[str, Any]]: ...

    def save(self, symbol: str, found: Mapping[str, Any]) -> None: ...


class MarginCycleUnavailableError(RuntimeError):
    """The accounts could not be read and none are kept."""


def _tenth(value: Optional[Decimal], step: str = "0.1") -> Optional[str]:
    return None if value is None else str(value.quantize(Decimal(step)))


class MarginCycleService:
    def __init__(
        self, resolver: AssetResolverPort, source: MarginCycleSourcePort, store: MarginCycleStorePort, clock: Callable[[], datetime],
    ) -> None:
        self._resolver = resolver
        self._source = source
        self._store = store
        self._clock = clock
        self._guard = threading.Lock()
        self._locks: Dict[str, threading.Lock] = {}

    def get(self, ticker: str) -> Dict[str, Any]:
        """Raises ValueError for a ticker that cannot be one, and MarginCycleUnavailableError."""
        clean = validate_ticker(ticker)
        resolved = self._resolver.resolve(clean)
        symbol = validate_ticker(str(getattr(resolved, "provider_symbol", None) or clean))
        if (resolve_market(symbol, getattr(resolved, "market", None)) or "US") != "US":
            return {**self._answer("not_us"), "ticker": clean, "is_old": False}
        with self._guard:
            lock = self._locks.setdefault(symbol, threading.Lock())
        with lock:
            kept = self._store.load(symbol)
            if kept is not None and kept.get("form") != FORM:
                kept = None
            if kept is None or datetime.fromisoformat(kept["ask_again_at"]) <= self._clock():
                kept = self._ask(symbol, kept)
                self._store.save(symbol, kept)
        return {**kept, "ticker": clean}

    def for_the_text(self, ticker: str) -> Optional[Dict[str, Any]]:
        """What the AI that writes about the stock has to know, or None. A failure only leaves it out."""
        try:
            found = self.get(ticker)
        except Exception as exc:
            log.warning("[MARGIN CYCLE] | %s | left out of the text: %s", ticker, type(exc).__name__)
            return None
        if not found["is_cyclical"]:
            return None
        earnings, book = found["earnings"] or {}, found["book_value"] or {}
        figures = {
            "pe_now": earnings.get("pe_now"), "pe_if_profit_were_average": earnings.get("pe_at_average_profit"),
            "pe_if_margin_were_usual": earnings.get("pe_at_usual_margin"), "price_to_book_now": book.get("now"), "price_to_book_usual": book.get("usual"),
        }
        return {
            "profit_now": earnings.get("profit_now"), "times_margin_fell_hard": len(found["falls"]),
            **{name: float(value) for name, value in figures.items() if value is not None},
        }

    def _ask(self, symbol: str, before: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        try:
            accounts = self._source.accounts(symbol)
        except Exception as exc:
            log.warning("[MARGIN CYCLE] | %s | accounts not read: %s", symbol, type(exc).__name__)
            if before is None:
                raise MarginCycleUnavailableError(symbol) from exc
            return {**before, "is_old": True, "ask_again_at": (self._clock() + TRY_AGAIN).isoformat()}
        basis, points = "gross", margins(accounts.quarters)
        if not self._is_current(points) or is_seasonal(points):
            basis, points = "operating", yearly_operating_margins(accounts.quarters)
        if not self._is_current(points):
            found = self._answer("no_gross_profit")
        elif len(points) < FEWEST_QUARTERS:
            found = self._answer("too_few_quarters")
        else:
            found = self._read(symbol, accounts, basis, points)
        wait = TRY_AGAIN if found["missing"] else KEPT
        return {**found, "form": FORM, "is_old": False, "ask_again_at": (self._clock() + wait).isoformat()}

    def _is_current(self, points: Sequence[Margin]) -> bool:
        return bool(points) and self._clock().date() - points[-1].end <= STILL_REPORTED

    def _answer(self, status: str) -> Dict[str, Any]:
        return {
            "status": status, "basis": "gross", "margins": [], "beats_pct": None, "is_cyclical": False, "falls": [], "prices": [], "earnings": None,
            "book_value": None, "debt": None,
            "missing": [], "checked_at": self._clock().isoformat(),
        }

    def _read(self, symbol: str, accounts: Accounts, basis: str, points: Sequence[Margin]) -> Dict[str, Any]:
        missing: List[str] = []

        def ask(name: str, question: Callable[[str], Any]) -> Any:
            try:
                answer = question(symbol)
            except Exception as exc:
                log.warning("[MARGIN CYCLE] | %s | %s not read: %s", symbol, name, type(exc).__name__)
                answer = None
            if not answer:
                missing.append(name)
            return answer

        prices: Prices = ask("prices", self._source.prices) or Prices()
        today: Today = ask("market_value", self._source.today) or Today()
        falls = []
        for cycle in cycles(points, LASTING if basis == "gross" else LASTING_OF_YEARS):
            price = price_result(cycle, prices.closes)
            falls.append({
                "high_end": cycle.high.end.isoformat(), "high_pct": _tenth(cycle.high.pct),
                "known_on": cycle.high.known_on.isoformat() if cycle.high.known_on else None,
                "low_end": cycle.low.end.isoformat(), "low_pct": _tenth(cycle.low.pct), "is_over": cycle.is_over,
                "price_after_year_pct": _tenth(price.after_year_pct), "price_lowest_pct": _tenth(price.lowest_pct),
            })
        begin = (points[0].end.year, points[0].end.month)
        earnings = normal_earnings(accounts.quarters, today.market_value) if today.market_value else None
        is_cyclical = len(falls) >= CYCLES_OF_A_CYCLICAL
        # Elsewhere a P/E does not mislead, and a book value shrunk by buybacks would
        book = book_value(accounts.balances, prices, today.price_to_book) if is_cyclical else None
        debt = debt_load(today.net_debt, accounts.yearly_profits) if is_cyclical else None
        return {
            **self._answer("ok"), "basis": basis,
            "margins": [
                {"end": point.end.isoformat(), "pct": _tenth(point.pct), "after_gap": index > 0 and follows_a_gap(points[index - 1], point)}
                for index, point in enumerate(points)
            ],
            "beats_pct": _tenth(beats_pct(points)), "is_cyclical": is_cyclical, "falls": falls,
            "prices": [{"month": f"{y}-{m:02d}", "close": str(close)} for (y, m), close in sorted(prices.closes.items()) if (y, m) >= begin],
            "earnings": earnings and {
                "pe_now": _tenth(earnings.now), "pe_at_average_profit": _tenth(earnings.at_average_profit),
                "pe_at_usual_margin": _tenth(earnings.at_usual_margin), "profit_now": earnings.profit_now,
            },
            "book_value": book and {
                **{name: _tenth(getattr(book, name), "0.01") for name in ("now", "usual", "lowest", "highest")},
                "beats_pct": _tenth(book.beats_pct), "since": book.since.isoformat(),
            },
            "debt": debt and {
                "net_debt": str(debt.net_debt), "years_now": _tenth(debt.years_now), "years_at_average": _tenth(debt.years_at_average),
                "weakest_profit": str(debt.weakest_profit),
            },
            "missing": missing,
        }
