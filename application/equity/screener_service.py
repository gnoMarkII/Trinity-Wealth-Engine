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
    DividendHistoryPort,
    ExchangeRatePort,
    ScreenerDataError,
    ScreenerMarketPort,
    ScreenerSnapshotPort,
)
from core.data_health import Outcome, check, report
from core.equity_screener.eligibility import select_universe
from core.equity_screener.factors import dividend_cover, usable_years, yearly_profitability
from core.equity_screener.models import AnnualHistory, AnnualRow, DividendHistory, Membership, ScreenedStock, ScreenResult, UniverseMember
from core.equity_screener.ranking import MIN_DIVIDEND_YIELD, screen, weighted_score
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
# Above this share of companies read on an earlier day, the page says so.
MAX_OLD_DIVIDENDS = Decimal("0.05")
# After a merger SEC lists the new company while Yahoo can still give the old one's accounts.
MAX_ASSETS_GAP = Decimal("0.10")
# Looser when only a newer quarter can be compared, because a company also grows by itself.
MAX_ASSETS_CHANGE = Decimal("1.5")
MAX_GROSS_GAP = Decimal("0.10")
MAX_CAPEX_GAP = Decimal("0.10")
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
        dividend_history: DividendHistoryPort,
        exchange_rates: ExchangeRatePort,
        store: ScreenerSnapshotPort,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        start: Callable[[Callable[[], None]], None] = _start_thread,
    ) -> None:
        self._market = market
        self._sec_accounts = sec_accounts
        self._other_accounts = other_accounts
        self._dividend_history = dividend_history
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

    def sector_rank(self, symbol: str) -> Optional[float]:
        """Percent of its sector with a lower operating profit on assets over five years. None for a bank or insurer,
        which is ranked by another profit."""
        stock = self.find([symbol]).get(symbol)
        return None if stock is None or stock["is_financial"] else stock["percentiles"].get("operating_profitability_5y")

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
        dividends, dividends_as_of = self._dividends(universe, as_of)
        with check("screener.sec_accounts") as answer:
            histories: Dict[str, AnnualHistory] = dict(
                answer.got(self._sec_accounts.fetch_histories([m.symbol for m in universe], as_of))
            )
        histories = self._with_other_accounts(universe, histories, as_of)

        same_recipe = previous is not None and previous["recipe_version"] == RECIPE_VERSION
        membership = (
            {name: Membership(**value) for name, value in previous["membership"].items()} if previous and same_recipe else None
        )
        result = screen(market, histories, dividends, as_of, membership, self._usd_rates(universe, histories))
        self._check_against(previous, result)
        chosen = {m.name.strip().casefold(): m.symbol for m in universe}
        other_classes = {
            m.symbol: chosen[name]
            for m in market.members
            if (name := m.name.strip().casefold()) in chosen and chosen[name] != m.symbol
        }
        return {**self._to_snapshot(result, now), "other_classes": other_classes, "dividend_growth": {"as_of": dividends_as_of and dividends_as_of.isoformat()}}

    def _dividends(
        self, universe: Sequence[UniverseMember], as_of: date
    ) -> Tuple[Optional[Dict[str, DividendHistory]], Optional[date]]:
        """Payments and the day they are complete to, or nothing when too many companies are missing."""
        payers = [m.symbol for m in universe if m.dividend_yield_pct]
        found = self._dividend_history.fetch_payments(payers, as_of)
        if len(found) < len(payers) * (1 - MAX_COVERAGE_DROP):
            report("screener.dividend_growth", Outcome.FAILED, reason=f"{len(found)} of {len(payers)} stocks")
            log.warning("[SCREENER] | dividends of %d of %d stocks | dividend recipe paused", len(found), len(payers))
            return None, None
        old = [h.fetched_on for h in found.values() if h.fetched_on < as_of]
        if len(old) <= len(payers) * MAX_OLD_DIVIDENDS:
            report("screener.dividend_growth", Outcome.OK)
            return found, as_of
        report("screener.dividend_growth", Outcome.SAVED, reason=f"{len(found) - len(old)} of {len(payers)} stocks")
        return found, min(old)

    def _with_other_accounts(
        self, universe: Sequence[UniverseMember], histories: Dict[str, AnnualHistory], as_of: date
    ) -> Dict[str, AnnualHistory]:
        """Fill in from the second source, one whole history at a time: years of two sources never mix."""
        # Most foreign companies do not file yearly accounts in the SEC format, and those that do
        # restate each year at another exchange rate, so their own currency is the better series.
        replaced = {m.symbol for m in universe if m.symbol not in histories or m.reporting_currency not in (None, "USD")}
        gaps = {m.symbol for m in universe if m.symbol not in replaced and not _is_complete(histories[m.symbol], as_of)}
        # Banks and insurers are not scored on gross profit.
        derived = {m.symbol for m in universe if m.symbol in histories and histories[m.symbol].gross_is_derived and not m.is_financial}
        listed = {m.symbol: m.first_trade for m in universe}
        payers = {
            m.symbol: m.pays_dividends_from_profit
            for m in universe
            if m.symbol not in replaced | gaps and (m.dividend_yield_pct or 0) >= MIN_DIVIDEND_YIELD
        }
        # Cover from profit needs only the dividends; cover from cash also needs investment, often a partial line at SEC.
        payers = {
            s: from_profit
            for s, from_profit in payers.items()
            if not from_profit or dividend_cover(usable_years(histories[s].rows, as_of), from_profit) is None
        }
        unprofiled = {
            m.symbol
            for m in universe
            if m.symbol not in replaced | gaps and not m.is_financial and not _yearly_profit(histories[m.symbol], as_of)
        }
        with check("screener.other_accounts") as answer:
            others = answer.got(self._other_accounts.fetch_histories(sorted(replaced | gaps | derived | unprofiled | payers.keys()), as_of))
        out = dict(histories)
        for symbol, other in others.items():
            if symbol not in replaced | gaps:
                continue
            if symbol in gaps and not _is_same_company(histories[symbol], other, listed[symbol]):
                log.warning("[SCREENER] | %s has accounts of another company at Yahoo | not used", symbol)
                continue
            if symbol in replaced or _is_complete(other, as_of) or (
                not usable_years(histories[symbol].rows, as_of) and usable_years(other.rows, as_of)
            ):
                sec = histories.get(symbol)
                out[symbol] = replace(other, latest_assets=sec.latest_assets) if sec else other
        for symbol, from_profit in payers.items():
            other = others.get(symbol)
            if other and _needs_other_cover(histories[symbol], other, from_profit, as_of):
                out[symbol] = replace(out[symbol], dividend_rows=other.rows)
        for symbol in unprofiled & others.keys():
            other = others[symbol]
            # An adjusted profit would flatter these next to companies judged on the reported one.
            if not other.operating_is_adjusted and _yearly_profit(other, as_of) and _is_same_company(histories[symbol], other, None):
                out[symbol] = replace(out[symbol], profit_rows=other.rows)
        return {s: h if _gross_is_confirmed(h, others.get(s)) else _without_gross(h) for s, h in out.items()}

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
            if factor == "dividend_growth_years":  # judged on its own, because only one recipe needs it
                continue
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


def _is_complete(history: AnnualHistory, as_of: date) -> bool:
    rows = usable_years(history.rows, as_of)
    return bool(rows) and all(r.revenue is not None for r in rows)


def _yearly_profit(history: AnnualHistory, as_of: date) -> List[Decimal]:
    return yearly_profitability(usable_years(history.rows, as_of), False)


def _same_years(a: AnnualHistory, b: AnnualHistory) -> List[Tuple[AnnualRow, AnnualRow]]:
    return [(x, y) for x in a.rows for y in b.rows if abs((x.fiscal_end - y.fiscal_end).days) <= 10]


def _is_same_company(sec: AnnualHistory, other: AnnualHistory, first_trade: Optional[date]) -> bool:
    """Compare total assets at the latest year end both sources have; nothing to compare counts as the same."""
    pairs = _same_years(sec, other)
    if not pairs:
        newest = max(other.rows, key=lambda r: r.fiscal_end, default=None)
        # An old listing under a new SEC id is a successor; a new listing has just raised capital instead.
        if not sec.is_new_filer or not sec.latest_assets or newest is None or (first_trade and first_trade > newest.fiscal_end):
            return True
        return 1 / MAX_ASSETS_CHANGE <= sec.latest_assets / newest.assets <= MAX_ASSETS_CHANGE
    ours, theirs = max(pairs, key=lambda pair: pair[0].fiscal_end)
    return abs(ours.assets - theirs.assets) <= theirs.assets * MAX_ASSETS_GAP


def _needs_other_cover(sec: AnnualHistory, other: AnnualHistory, from_profit: bool, as_of: date) -> bool:
    """True when SEC lacks a line for dividend cover, or its investment line leaves out a part such as software."""
    years = usable_years(other.rows, as_of)
    if not years or dividend_cover(years, from_profit) is None or not _is_same_company(sec, other, None):
        return False
    if dividend_cover(usable_years(sec.rows, as_of), from_profit) is None:
        return True
    capex = [(a.capex, b.capex) for a, b in _same_years(sec, other) if a.capex is not None and b.capex is not None]
    ours, theirs = (sum(side, Decimal(0)) for side in zip(*capex)) if capex else (Decimal(0), Decimal(0))
    return not from_profit and theirs > ours * (1 + MAX_CAPEX_GAP)


def _gross_is_confirmed(history: AnnualHistory, other: Optional[AnnualHistory]) -> bool:
    """A derived gross profit counts only when the second source has about the same one.

    UnitedHealth and Yum name only a part of their costs as cost of sales, which makes them look far too profitable.
    """
    if not history.gross_is_derived:
        return True
    known = [(a.gross_profit, b.gross_profit) for a, b in _same_years(history, other)] if other else []
    pairs = [(a, b) for a, b in known if a is not None and b is not None]
    return bool(pairs) and all(abs(a - b) <= MAX_GROSS_GAP * abs(b) for a, b in pairs)


def _without_gross(history: AnnualHistory) -> AnnualHistory:
    return replace(history, rows=tuple(replace(r, gross_profit=None) for r in history.rows), gross_is_derived=False)


def _recipe_score(stock: Dict[str, Any], recipe: str) -> Optional[float]:
    """Score under a recipe, also for a stock its entry rules keep off that list."""
    if recipe in stock["recipes"]:
        return stock["recipes"][recipe]["score"]
    percentiles = {name: Decimal(str(value)) for name, value in stock["percentiles"].items() if value is not None}
    scored = weighted_score(percentiles, RECIPES[recipe].weights(stock["is_financial"]))
    return None if scored is None else float(scored[0])


def _stock_dict(s: ScreenedStock) -> Dict[str, Any]:
    m = s.member
    return {
        "symbol": m.symbol,
        "name": m.name,
        "sector": m.sector,
        "is_financial": m.is_financial,
        "price": _number(m.price),
        "market_cap": _number(m.market_cap, 0),
        "trailing_pe": _number(m.trailing_pe, 2),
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
