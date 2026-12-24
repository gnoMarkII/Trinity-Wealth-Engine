"""Stock screener use case: build a dated ranking in the background and serve the latest one."""
from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import logging
import threading
from typing import Any, Callable, Collection, Dict, Iterable, List, Optional, Sequence, Tuple

from application.equity.screener_ports import (
    AnnualHistoryPort,
    ExchangeRatePort,
    ScreenerDataError,
    ScreenerMarketPort,
    ScreenerSnapshotPort,
)
from core.data_health import Outcome, check, report
from core.equity_screener.eligibility import select_universe
from core.equity_screener.models import AnnualHistory, MarketData, Membership, ScreenedStock, ScreenResult, UniverseMember
from core.equity_screener.ranking import screen, weighted_score
from core.equity_screener.recipes import RECIPE_VERSION, RECIPES
from core.equity_screener.tracking import Baseline, warnings_of
from core.portfolio.security_identity import share_class_key

log = logging.getLogger(__name__)

MAX_AGE = timedelta(hours=24)
# After a failure, page views wait this long before trying again; the refresh button does not wait.
RETRY_AFTER = timedelta(minutes=10)
MAX_UNIVERSE_DROP = Decimal("0.10")
MAX_COVERAGE_DROP = Decimal("0.25")
MAX_WITHOUT_RATE = Decimal("0.10")
# How long a saved record of dividend growth may stand in; it changes about once a year per company.
MAX_GROWTH_AGE = timedelta(days=90)
SNAPSHOT_FORMAT = 1
OUTSIDE_UNIVERSE = "outside_universe"


class ScreenerUnavailableError(RuntimeError):
    """There is no ranking to show and the last attempt to build one failed."""


def _start_thread(work: Callable[[], None]) -> None:
    threading.Thread(target=work, name="equity-screener-refresh", daemon=True).start()


def _number(value: Optional[Decimal], places: int = 4) -> Optional[float]:
    return None if value is None else round(float(value), places)


class EquityScreenerService:
    def __init__(
        self,
        market: ScreenerMarketPort,
        sec_accounts: AnnualHistoryPort,
        other_accounts: AnnualHistoryPort,
        exchange_rates: ExchangeRatePort,
        store: ScreenerSnapshotPort,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        start: Callable[[Callable[[], None]], None] = _start_thread,
    ) -> None:
        self._market = market
        self._sec_accounts = sec_accounts
        self._other_accounts = other_accounts
        self._exchange_rates = exchange_rates
        self._store = store
        self._clock = clock
        self._start = start
        self._lock = threading.Lock()
        self._refreshing = False
        self._failed_at: Optional[datetime] = None
        self._error: Optional[str] = None
        self._snapshot: Optional[Dict[str, Any]] = None
        self._loaded = False

    # --- reading -------------------------------------------------------------------------------

    @property
    def refreshing(self) -> bool:
        return self._refreshing

    def current(self) -> Optional[Dict[str, Any]]:
        """Latest result, starting a rebuild when it is old; None while the first one is being built."""
        snapshot = self._latest()
        now = self._clock()
        if snapshot is None or now - datetime.fromisoformat(snapshot["built_at"]) >= MAX_AGE:
            recently_failed = self._failed_at is not None and now - self._failed_at < RETRY_AFTER
            if not recently_failed:
                self.start_refresh()
            elif snapshot is None and not self._refreshing:
                raise ScreenerUnavailableError(self._error or "screener data is unavailable")
        return snapshot

    def find(self, symbols: Iterable[str]) -> Dict[str, Dict[str, Any]]:
        """Stocks of the latest result under the symbols asked for; another share class stands in for its company."""
        snapshot = self._latest()
        if snapshot is None:
            return {}
        stocks = {s["symbol"]: s for s in snapshot["stocks"]}
        other_classes = snapshot.get("other_classes", {})
        found: Dict[str, Dict[str, Any]] = {}
        for symbol in symbols:
            key = share_class_key(symbol)
            stock = stocks.get(key) or stocks.get(other_classes.get(key, ""))
            if stock is not None:
                found[symbol] = stock
        return found

    def stocks(self) -> List[Dict[str, Any]]:
        """Every stock of the latest result, ranked by a recipe or not."""
        snapshot = self._latest()
        return [] if snapshot is None else snapshot["stocks"]

    def get_ranking(
        self, recipe: str, sector: Optional[str] = None, limit: int = 50, only: Optional[Collection[str]] = None
    ) -> Dict[str, Any]:
        """Latest ranking for one recipe. Status is "building" when there is none yet.

        With `only`, just those symbols are listed at their rank among all stocks, and `left_out` says why
        the recipe does not rank the rest of them.
        """
        if recipe not in RECIPES:
            raise ValueError(f"unknown recipe: {recipe}")
        snapshot = self.current()
        if snapshot is None:
            return {"status": "building", "recipe": recipe, "recipe_version": RECIPE_VERSION}

        sectors = sorted({s["sector"] for s in snapshot["stocks"]})
        if sector is not None and sector not in sectors:
            raise ValueError(f"unknown sector: {sector}")
        ranked = [
            s
            for s in snapshot["stocks"]
            if recipe in s["recipes"] and (sector is None or s["sector"] == sector) and (only is None or s["symbol"] in only)
        ]
        ranked.sort(key=lambda s: s["recipes"][recipe]["rank"])
        left_out = [
            {"symbol": s["symbol"], "reason": s["not_ranked"].get(recipe, "not_enough_data")}
            for s in snapshot["stocks"]
            if only is not None and s["symbol"] in only and recipe not in s["recipes"] and (sector is None or s["sector"] == sector)
        ]
        known = {s["symbol"] for s in snapshot["stocks"]}
        left_out += [{"symbol": symbol, "reason": OUTSIDE_UNIVERSE} for symbol in only or () if symbol not in known]
        return {
            "status": "ready",
            "left_out": left_out,
            "recipe": recipe,
            "recipe_version": snapshot["recipe_version"],
            "as_of": snapshot["as_of"],
            "built_at": snapshot["built_at"],
            "dividend_growth_as_of": snapshot.get("dividend_growth", snapshot)["as_of"],
            "refreshing": self._refreshing,
            "refresh_error": self._error,
            "sectors": sectors,
            "universe_size": len(snapshot["stocks"]),
            "ranked_count": len(ranked),
            "excluded": snapshot["excluded"],
            "not_ranked": snapshot["not_ranked"][recipe],
            "dropped": snapshot["membership"][recipe]["dropped"],
            "stocks": [self._row(s, recipe, snapshot) for s in ranked[:limit]],
        }

    @staticmethod
    def _row(stock: Dict[str, Any], recipe: str, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        weights = RECIPES[recipe].weights(stock["is_financial"])
        row = {k: v for k, v in stock.items() if k not in ("recipes", "percentiles", "is_financial", "not_ranked")}
        result = stock["recipes"][recipe]
        row.update(result)
        row["tracking_ref"] = Baseline(
            recipe, snapshot["recipe_version"], snapshot["as_of"], result["rank"], result["is_member"], warnings_of(stock["flags"])
        ).to_ref()
        row["factors"] = [
            {"name": name, "weight": weight, "percentile": stock["percentiles"].get(name)} for name, weight in weights.items()
        ]
        row["quality_score"] = _recipe_score(stock, "quality")
        row["cheapness_score"] = _recipe_score(stock, "value")
        return row

    def _latest(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            if not self._loaded:
                stored = self._store.load_latest()
                if stored is not None and stored.get("format") == SNAPSHOT_FORMAT:
                    self._snapshot = stored
                self._loaded = True
            return self._snapshot

    # --- building ------------------------------------------------------------------------------

    def start_refresh(self) -> bool:
        """Start a background build; False when one is already running."""
        with self._lock:
            if self._refreshing:
                return False
            self._refreshing = True
        try:
            self._start(self._refresh)
        except Exception:
            self._refreshing = False
            raise
        return True

    def _refresh(self) -> None:
        try:
            snapshot = self.build()
            self._store.save(snapshot)
            with self._lock:
                self._snapshot, self._loaded = snapshot, True
                self._failed_at = self._error = None
            log.info("[SCREENER] | stocks %d | recipe %s", len(snapshot["stocks"]), RECIPE_VERSION)
        except Exception as exc:
            log.exception("Stock screener refresh failed")
            self._error = str(exc) if isinstance(exc, ScreenerDataError) else "unexpected error"
            self._failed_at = self._clock()
        finally:
            self._refreshing = False

    def build(self) -> Dict[str, Any]:
        """Fetch everything, rank it and return the result without storing it."""
        previous = self._latest()
        now = self._clock()
        as_of = now.date()
        with check("screener.market"):
            market = self._market.fetch_market_data()
        universe, _ = select_universe(market.members)
        market, growth = self._with_dividend_growth(market, {m.symbol for m in universe}, previous, as_of)
        with check("screener.sec_accounts") as answer:
            histories: Dict[str, AnnualHistory] = dict(
                answer.got(self._sec_accounts.fetch_histories([m.symbol for m in universe], as_of))
            )
        # Most foreign companies do not file yearly accounts in the SEC format, and those that do
        # restate each year at another exchange rate, so their own currency is the better series.
        uncovered = [m.symbol for m in universe if m.symbol not in histories or m.reporting_currency not in (None, "USD")]
        with check("screener.other_accounts") as answer:
            histories.update(answer.got(self._other_accounts.fetch_histories(uncovered, as_of)))

        same_recipe = previous is not None and previous["recipe_version"] == RECIPE_VERSION
        membership = (
            {name: Membership(**value) for name, value in previous["membership"].items()} if previous and same_recipe else None
        )
        result = screen(market, histories, as_of, membership, self._usd_rates(universe, histories))
        self._check_against(previous, result)
        chosen = {m.name.strip().casefold(): m.symbol for m in universe}
        other_classes = {
            m.symbol: chosen[name]
            for m in market.members
            if (name := m.name.strip().casefold()) in chosen and chosen[name] != m.symbol
        }
        return {**self._to_snapshot(result, now), "other_classes": other_classes, "dividend_growth": growth}

    @staticmethod
    def _with_dividend_growth(
        market: MarketData, universe: Collection[str], previous: Optional[Dict[str, Any]], as_of: date
    ) -> Tuple[MarketData, Dict[str, Any]]:
        """Today's record of dividend growth, or the last complete one when the provider has lost much of it."""
        today = {
            "as_of": as_of.isoformat(),
            "order": [s for s in market.factor_order["dividend_growth_years"] if s in universe],
            "growers": sorted(s for s in market.dividend_growers if s in universe),
        }
        saved = (previous or {}).get("dividend_growth")
        if saved is None or as_of - date.fromisoformat(saved["as_of"]) > MAX_GROWTH_AGE:
            report("screener.dividend_growth", Outcome.OK)
            return market, today
        if all(len(today[k]) >= len(saved[k]) * (1 - MAX_COVERAGE_DROP) for k in ("order", "growers")):
            report("screener.dividend_growth", Outcome.OK)
            return market, today
        report("screener.dividend_growth", Outcome.SAVED, reason=f"{len(today['order'])} of {len(saved['order'])} stocks")
        log.warning(
            "[SCREENER] | dividend growth for %d stocks, was %d | using %s", len(today["order"]), len(saved["order"]), saved["as_of"]
        )
        orders = {**market.factor_order, "dividend_growth_years": saved["order"]}
        return replace(market, factor_order=orders, dividend_growers=frozenset(saved["growers"])), saved

    def _usd_rates(self, universe: Sequence[UniverseMember], histories: Dict[str, AnnualHistory]) -> Dict[str, Decimal]:
        """Rates for every foreign currency in the accounts; refuses when many companies would be left without one."""
        used = [histories[m.symbol].currency or m.reporting_currency for m in universe if m.symbol in histories]
        foreign = [c for c in used if c not in (None, "USD")]
        rates: Dict[str, Decimal] = {}
        if foreign:
            with check("screener.rates") as answer:
                rates = answer.got(self._exchange_rates.fetch_usd_rates(sorted(set(foreign))))
        missing = sum(c not in rates for c in foreign)
        if missing > len(foreign) * MAX_WITHOUT_RATE:
            raise ScreenerDataError(f"no exchange rate for {missing} of {len(foreign)} foreign companies")
        return rates

    @staticmethod
    def _check_against(previous: Optional[Dict[str, Any]], result: ScreenResult) -> None:
        """Refuse a result that lost much of its data, so it cannot replace a good one."""
        if not result.stocks:
            raise ScreenerDataError("no eligible stocks")
        if previous is None:
            return
        before = len(previous["stocks"])
        if len(result.stocks) < before * (1 - MAX_UNIVERSE_DROP):
            raise ScreenerDataError(f"only {len(result.stocks)} stocks, was {before}")
        for factor, count in previous["factor_coverage"].items():
            if result.factor_coverage.get(factor, 0) < count * (1 - MAX_COVERAGE_DROP):
                raise ScreenerDataError(f"{factor} covers {result.factor_coverage.get(factor, 0)} stocks, was {count}")

    @staticmethod
    def _to_snapshot(result: ScreenResult, now: datetime) -> Dict[str, Any]:
        return {
            "format": SNAPSHOT_FORMAT,
            "recipe_version": RECIPE_VERSION,
            "as_of": now.date().isoformat(),
            "built_at": now.isoformat(),
            "excluded": result.excluded,
            "factor_coverage": result.factor_coverage,
            "not_ranked": result.not_ranked,
            "membership": {k: {"members": m.members, "dropped": m.dropped} for k, m in result.membership.items()},
            "stocks": [_stock_dict(s) for s in result.stocks],
        }


def _recipe_score(stock: Dict[str, Any], recipe: str) -> Optional[float]:
    """Score under a recipe, also for a stock its entry rules keep off that list."""
    if recipe in stock["recipes"]:
        return stock["recipes"][recipe]["score"]
    percentiles = {name: Decimal(str(value)) for name, value in stock["percentiles"].items() if value is not None}
    scored = weighted_score(percentiles, RECIPES[recipe].weights(stock["is_financial"]))
    return None if scored is None else float(scored[0])


def _stock_dict(s: ScreenedStock) -> Dict[str, Any]:
    m = s.member
    foreign = any(c not in (None, "USD") for c in (m.reporting_currency, s.accounts_currency))
    return {
        "symbol": m.symbol,
        "name": m.name,
        "sector": m.sector,
        "is_financial": m.is_financial,
        "price": _number(m.price),
        "market_cap": _number(m.market_cap, 0),
        "trailing_pe": _number(m.trailing_pe, 2),
        # Yahoo divides a dollar price by book value in the reporting currency, so the figure is wrong for these.
        "price_to_book": None if foreign else _number(m.price_to_book, 2),
        "dividend_yield_pct": _number(m.dividend_yield_pct, 2),
        "reporting_currency": s.accounts_currency,
        "next_earnings": m.next_earnings.isoformat() if m.next_earnings else None,
        "fundamentals_source": s.fundamentals_source,
        "fiscal_end": s.fiscal_end.isoformat() if s.fiscal_end else None,
        "latest_revenue": _number(s.latest_revenue, 0),
        "latest_net_income": _number(s.latest_net_income, 0),
        "years_used": s.years_used,
        "metrics": {k: _number(v) for k, v in s.metrics.items()},
        "flags": list(s.flags),
        "not_ranked": s.not_ranked,
        "percentiles": {k: _number(v, 2) for k, v in s.percentiles.items()},
        "recipes": {
            name: {
                "score": _number(r.score, 2),
                "sector_percentile": _number(r.sector_percentile, 2),
                "rank": r.rank,
                "is_member": r.is_member,
                "member_since": r.member_since,
                "factors_used_pct": _number(r.factors_used_pct, 1),
            }
            for name, r in s.recipes.items()
        },
    }
