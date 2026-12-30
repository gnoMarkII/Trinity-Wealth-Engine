"""Yahoo adapter for the stock screener: listings, provider rankings and accounts of companies SEC does not cover."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import json
import logging
from pathlib import Path
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import yfinance as yf
from yfinance import EquityQuery
from yfinance.const import EQUITY_SCREENER_EQ_MAP

from application.equity.screener_ports import ScreenerDataError
from core.equity_screener.eligibility import MIN_MARKET_CAP
from core.equity_screener.models import AnnualHistory, AnnualRow, DividendHistory, DividendPayment, MarketData, UniverseMember
from core.equity_screener.recipes import PROVIDER_FACTORS
from tools._atomic_io import _atomic_write_to
from tools.market.company_facts_source import read_company_facts, with_total_revenue
from tools.market.fx_quote import FxQuote, fetch_fx_close
from tools.market.yahoo_session import get_yahoo_session

log = logging.getLogger(__name__)

PAGE_SIZE = 250
WORKERS = 3
ATTEMPTS = 3
# Prices move while pages are read, so a few symbols may slip between two pages.
MIN_COMPLETE = 0.97
EXCHANGES = ("NMS", "NYQ", "NGM", "NCM", "ASE")
SECTORS = tuple(sorted(EQUITY_SCREENER_EQ_MAP["sector"]))

# factor -> (Yahoo field, lowest value that counts, whether a high value is good)
_FACTOR_FIELDS: Dict[str, tuple[str, float, bool]] = {
    "ev_ebitda": ("lastclosetevebitda.lasttwelvemonths", 0, False),
    "pe": ("peratio.lasttwelvemonths", 0, False),
    "pb": ("pricebookratio.quarterly", 0, False),
    "revenue_growth_ttm": ("totalrevenues1yrgrowth.lasttwelvemonths", -1e12, True),
}
assert set(_FACTOR_FIELDS) == set(PROVIDER_FACTORS)

_ROW_LABELS: Dict[str, tuple[str, tuple[str, ...]]] = {
    "assets": ("balance_sheet", ("Total Assets",)),
    "equity": ("balance_sheet", ("Stockholders Equity", "Total Equity Gross Minority Interest")),
    "net_income": ("income_stmt", ("Net Income",)),
    "operating_income": ("income_stmt", ("Operating Income",)),  # without special charges
    "operating_reported": ("income_stmt", ("Total Operating Income As Reported",)),
    "pretax_income": ("income_stmt", ("Pretax Income",)),
    "interest_expense": ("income_stmt", ("Interest Expense",)),
    "revenue": ("income_stmt", ("Total Revenue",)),
    "gross_profit": ("income_stmt", ("Gross Profit",)),
    "operating_cash_flow": ("cashflow", ("Operating Cash Flow",)),
    "capex": ("cashflow", ("Capital Expenditure",)),
    "dividends_paid": ("cashflow", ("Common Stock Dividend Paid", "Cash Dividends Paid")),
}

_ROW_FIELDS = tuple(f.name for f in fields(AnnualRow))


def _dec(value: Any) -> Optional[Decimal]:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return out if out.is_finite() else None


_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _next_earnings(quote: Dict[str, Any], today: date) -> Optional[date]:
    stamps = [quote.get(k) for k in ("earningsTimestamp", "earningsTimestampStart", "earningsTimestampEnd")]
    days = [datetime.fromtimestamp(s, timezone.utc).date() for s in stamps if isinstance(s, (int, float))]
    return min((d for d in days if d >= today), default=None)


def _first_trade(quote: Dict[str, Any]) -> Optional[date]:
    stamp = quote.get("firstTradeDateMilliseconds")
    # Added to the epoch because old listings started before 1970, which fromtimestamp refuses on Windows.
    return (_EPOCH + timedelta(milliseconds=stamp)).date() if isinstance(stamp, (int, float)) else None


class YahooScreenerAdapter:
    """Implements ScreenerMarketPort with Yahoo's screener."""

    def __init__(
        self,
        screen: Callable[..., Dict[str, Any]] | None = None,
        *,
        pause: float = 0.5,
        today: Callable[[], date] = date.today,
    ) -> None:
        self._screen = screen or self._yahoo_screen
        self._pause = pause
        self._today = today

    @staticmethod
    def _yahoo_screen(query: EquityQuery, **kwargs: Any) -> Dict[str, Any]:
        return yf.screen(query, session=get_yahoo_session(), **kwargs)

    def _page(self, conditions: Sequence[EquityQuery], field: str, ascending: bool, offset: int) -> Dict[str, Any]:
        query = EquityQuery(
            "and",
            [
                EquityQuery("eq", ["region", "us"]),
                EquityQuery("is-in", ["exchange", *EXCHANGES]),
                EquityQuery("gt", ["intradaymarketcap", float(MIN_MARKET_CAP)]),
                *conditions,
            ],
        )
        for attempt in range(1, ATTEMPTS + 1):
            try:
                return self._screen(query, size=PAGE_SIZE, offset=offset, sortField=field, sortAsc=ascending)
            except Exception as exc:
                if attempt == ATTEMPTS:
                    raise ScreenerDataError(f"Yahoo screener failed for {field}: {type(exc).__name__}") from exc
                time.sleep(self._pause * attempt)
        raise AssertionError("unreachable")

    def _all(
        self, pool: ThreadPoolExecutor, conditions: Sequence[EquityQuery], field: str = "intradaymarketcap", ascending: bool = False
    ) -> List[Dict[str, Any]]:
        first = self._page(conditions, field, ascending, 0)
        total = int(first.get("total") or 0)
        pages = [first, *pool.map(lambda o: self._page(conditions, field, ascending, o), range(PAGE_SIZE, total, PAGE_SIZE))]
        quotes = {q["symbol"]: q for page in pages for q in page.get("quotes", [])}
        if len(quotes) < MIN_COMPLETE * total:
            raise ScreenerDataError(f"Yahoo returned {len(quotes)} of {total} rows for {field}")
        return list(quotes.values())

    def fetch_market_data(self) -> MarketData:
        industries = EQUITY_SCREENER_EQ_MAP["industry"]
        reit_names = sorted(i for i in industries["Real Estate"] if i.startswith("REIT"))
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            reits = {q["symbol"] for q in self._all(pool, [EquityQuery("is-in", ["industry", *reit_names])])}
            managers = {q["symbol"] for q in self._all(pool, [EquityQuery("eq", ["industry", "Asset Management"])])}
            members: List[UniverseMember] = []
            for sector in SECTORS:
                for quote in self._all(pool, [EquityQuery("eq", ["sector", sector])]):
                    members.append(self._member(quote, sector, quote["symbol"] in reits, quote["symbol"] in managers))
            orders: Dict[str, List[str]] = {}
            for factor, (field, lowest, high_is_good) in _FACTOR_FIELDS.items():
                quotes = self._all(pool, [EquityQuery("gt", [field, lowest])], field, not high_is_good)
                orders[factor] = [q["symbol"] for q in quotes]
        return MarketData(members, orders)

    def _member(self, q: Dict[str, Any], sector: str, is_reit: bool, is_manager: bool) -> UniverseMember:
        facts = read_company_facts(q, "USD")
        return UniverseMember(
            symbol=q["symbol"],
            name=q.get("longName") or q.get("shortName") or q["symbol"],
            sector=sector,
            price=_dec(q.get("regularMarketPrice")),
            market_cap=facts.market_value.amount if facts.market_value is not None else None,
            avg_daily_volume=_dec(q.get("averageDailyVolume3Month")),
            reporting_currency=facts.quoted_accounts_currency,
            is_reit=is_reit,
            is_asset_manager=is_manager,
            has_earnings_date=q.get("earningsTimestamp") is not None,
            next_earnings=_next_earnings(q, self._today()),
            trailing_pe=facts.trailing_pe,
            dividend_yield_pct=_dec(q.get("dividendYield")),
            change_52w_pct=_dec(q.get("fiftyTwoWeekChangePercent")),
            avg_price_50d=_dec(q.get("fiftyDayAverage")),
            first_trade=_first_trade(q),
        )


class YahooExchangeRateAdapter:
    """Implements ExchangeRatePort."""

    def __init__(self, quote: Callable[[str, str], Optional[FxQuote]] = fetch_fx_close) -> None:
        self._quote = quote

    def fetch_usd_rates(self, currencies: Iterable[str]) -> Dict[str, Decimal]:
        wanted = list(currencies)
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            # Asked as units per dollar: the other way round Yahoo rounds weak currencies to one or two digits.
            quotes = pool.map(lambda c: self._quote("USD", c), wanted)
            return {c: 1 / q.rate for c, q in zip(wanted, quotes) if q is not None}


_CHART_URL = "https://query2.finance.yahoo.com/v8/finance/chart/{symbol}"


def _read_payments(symbol: str) -> List[List[str]]:
    """[day, dollars per share] of each dividend. Longer steps than a month make Yahoo drop payments."""
    response = get_yahoo_session().get(
        _CHART_URL.format(symbol=symbol), params={"range": "30y", "interval": "1mo", "events": "div"}, timeout=20
    )
    response.raise_for_status()
    events = response.json()["chart"]["result"][0].get("events", {}).get("dividends", {})
    return sorted([(_EPOCH + timedelta(seconds=e["date"])).date().isoformat(), str(e["amount"])] for e in events.values())


class YahooDividendAdapter:
    """Implements DividendHistoryPort, keeping the last good answer of each company for the days Yahoo fails."""

    KEEP = timedelta(days=90)  # a dividend changes about once a year
    GIVE_UP_AFTER = 30

    def __init__(self, cache_file: Path, read_payments: Callable[[str], List[List[str]]] = _read_payments) -> None:
        self._cache_file = cache_file
        self._read_payments = read_payments

    def fetch_payments(self, symbols: Iterable[str], as_of: date) -> Dict[str, DividendHistory]:
        cache = _load_cache(self._cache_file)
        wanted = sorted(set(symbols))
        today = as_of.isoformat()
        failed: List[str] = []

        def read(symbol: str) -> Optional[List[List[str]]]:
            if len(failed) >= self.GIVE_UP_AFTER:
                return None
            try:
                return self._read_payments(symbol)
            except Exception as exc:
                failed.append(symbol)
                log.warning("Yahoo dividends failed for %s: %s", symbol, type(exc).__name__)
                return None

        missing = [s for s in wanted if cache.get(s, {}).get("fetched_on") != today]
        if missing:
            with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                for symbol, payments in zip(missing, pool.map(read, missing)):
                    if payments:  # these companies pay, so an empty answer is a gap
                        cache[symbol] = {"fetched_on": today, "payments": payments}
            self._cache_file.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_to(self._cache_file, json.dumps(cache, separators=(",", ":")))
        out: Dict[str, DividendHistory] = {}
        for symbol in wanted:
            entry = cache.get(symbol)
            if entry and as_of - date.fromisoformat(entry["fetched_on"]) <= self.KEEP:
                payments = tuple(DividendPayment(date.fromisoformat(day), Decimal(amount)) for day, amount in entry["payments"])
                out[symbol] = DividendHistory(payments, date.fromisoformat(entry["fetched_on"]))
        return out


def _load_cache(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        log.warning("Screener cache %s is unreadable and will be rebuilt: %s", path.name, exc)
        return {}


_STATEMENTS_URL = "https://query2.finance.yahoo.com/ws/fundamentals-timeseries/v1/finance/timeseries/{symbol}"


def _read_currencies(symbol: str) -> Dict[str, str]:
    """Currency of each yearly report by its end date.

    yfinance drops this, and the currency in the quote is wrong for some companies (PBR and VALE report in dollars).
    """
    names = ("annualTotalAssets", "annualNetIncome")
    response = get_yahoo_session().get(
        _STATEMENTS_URL.format(symbol=symbol),
        params={"symbol": symbol, "type": ",".join(names), "period1": 1262304000, "period2": int(time.time())},
        timeout=20,
    )
    response.raise_for_status()
    out: Dict[str, str] = {}
    for series in response.json()["timeseries"]["result"]:
        for name in names:
            out.update({p["asOfDate"]: p["currencyCode"] for p in series.get(name) or [] if p and p.get("currencyCode")})
    return out


def _operating_profit(rows: Sequence[Dict[str, Any]]) -> tuple[List[Optional[Decimal]], bool]:
    """One measure for all years, and whether it is Yahoo's own one that leaves out special charges.

    The reported line is the one SEC has. Profit before tax plus interest stands in for it there too.
    """
    reported = [r.get("operating_reported") for r in rows]
    if None not in reported:
        return reported, False
    before_interest = [
        None if r.get("pretax_income") is None or r.get("interest_expense") is None else r["pretax_income"] + r["interest_expense"]
        for r in rows
    ]
    if None not in before_interest:
        return before_interest, False
    return [r.get("operating_income") for r in rows], True


class YahooAnnualAccountsAdapter:
    """Implements AnnualHistoryPort one company at a time, keeping answers on disk for a month."""

    KEEP = timedelta(days=30)
    KEEP_EMPTY = timedelta(days=7)
    # Yahoo refuses everything after some 800 companies in a row. Saved accounts can wait for the next refresh.
    MAX_RENEWED = 250

    def __init__(
        self,
        cache_file: Path,
        ticker_factory: Callable[[str], Any] | None = None,
        read_currencies: Callable[[str], Dict[str, str]] = _read_currencies,
    ) -> None:
        self._cache_file = cache_file
        self._ticker = ticker_factory or (lambda s: yf.Ticker(s, session=get_yahoo_session()))
        self._read_currencies = read_currencies

    def fetch_histories(self, symbols: Iterable[str], as_of: date) -> Dict[str, AnnualHistory]:
        cache = _load_cache(self._cache_file)
        wanted = sorted(set(symbols))
        old = sorted((s for s in wanted if s in cache and not self._is_fresh(cache[s], as_of)), key=lambda s: cache[s]["fetched_on"])
        missing = [s for s in wanted if s not in cache] + old[: self.MAX_RENEWED]
        if missing:
            with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                for symbol, rows in zip(missing, pool.map(self._fetch, missing)):
                    # Yahoo sometimes answers with nothing for a company it has; the saved accounts stay then.
                    if rows or (rows is not None and not cache.get(symbol, {}).get("rows")):
                        cache[symbol] = {"fetched_on": as_of.isoformat(), "rows": rows, "total_revenue": True}
            self._cache_file.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_to(self._cache_file, json.dumps(cache))
        out: Dict[str, AnnualHistory] = {}
        for symbol in wanted:
            rows = cache.get(symbol, {}).get("rows")
            if rows:
                out[symbol] = self._history(rows)
        return out

    def _is_fresh(self, entry: Optional[Dict[str, Any]], as_of: date) -> bool:
        if not entry or "total_revenue" not in entry:  # saved while another line stood in for the revenue
            return False
        if any(not {"currency", *_ROW_LABELS} <= row.keys() for row in entry["rows"]):  # saved before a line was kept
            return False
        keep = self.KEEP if entry["rows"] else self.KEEP_EMPTY
        return as_of - date.fromisoformat(entry["fetched_on"]) < keep

    def _fetch(self, symbol: str) -> Optional[List[Dict[str, Optional[str]]]]:
        """Rows as text, [] when Yahoo has none, None when the request failed."""
        try:
            ticker = self._ticker(symbol)
            frames = {name: getattr(ticker, name) for name in ("income_stmt", "balance_sheet", "cashflow")}
            currencies = self._read_currencies(symbol)
        except Exception as exc:
            log.warning("Yahoo accounts failed for %s: %s", symbol, type(exc).__name__)
            return None
        income = frames["income_stmt"] = with_total_revenue(frames["income_stmt"])
        rows: List[Dict[str, Optional[str]]] = []
        for column in [] if income is None else income.columns:
            row: Dict[str, Optional[str]] = {"fiscal_end": str(column)[:10], "currency": currencies.get(str(column)[:10])}
            for key, (frame_name, labels) in _ROW_LABELS.items():
                frame = frames[frame_name]
                value = None
                if frame is not None and column in frame.columns:
                    label = next((x for x in labels if x in frame.index), None)
                    value = _dec(frame.at[label, column]) if label else None
                if value is not None and key in ("capex", "dividends_paid"):
                    value = abs(value)  # Yahoo shows cash paid out as a negative number
                row[key] = None if value is None else str(value)
            if row["assets"] is not None and row["net_income"] is not None:
                rows.append(row)
        return rows

    @classmethod
    def _history(cls, raw: List[Dict[str, Optional[str]]]) -> AnnualHistory:
        """Years in the currency of the latest report; earlier ones in another currency cannot be compared with it."""
        currency = max(raw, key=lambda r: r["fiscal_end"] or "").get("currency")
        rows = [cls._amounts(r) for r in raw if r.get("currency") == currency]
        profit, is_adjusted = _operating_profit(rows)
        return AnnualHistory(
            tuple(AnnualRow(**{**{k: r.get(k) for k in _ROW_FIELDS}, "operating_income": p}) for r, p in zip(rows, profit)),  # type: ignore[arg-type]
            "yahoo",
            currency,
            operating_is_adjusted=is_adjusted,
        )

    @staticmethod
    def _amounts(raw: Dict[str, Optional[str]]) -> Dict[str, Any]:
        amounts: Dict[str, Any] = {k: Decimal(v) if v is not None else None for k, v in raw.items() if k not in ("currency", "fiscal_end")}
        return {**amounts, "fiscal_end": date.fromisoformat(raw["fiscal_end"] or "")}
