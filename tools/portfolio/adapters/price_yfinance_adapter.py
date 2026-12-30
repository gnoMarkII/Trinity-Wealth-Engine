import concurrent.futures
import time
from datetime import datetime, timedelta
from typing import Optional, Tuple, Literal, Dict

import yfinance as yf

from application.company_data.ports import CompanyDataUnavailableError
from core.company_data.models import Part
from core.data_health import check
from core.logger import get_logger
from core.portfolio.price_age import bangkok_day
from core.portfolio.security_identity import is_coop
from core.retry import with_retry
from tools.market.company_data.bootstrap import get_company_data
from tools.market.company_facts_source import read_company_facts
from tools.portfolio.domain.constants import (
    CASH_THB_SYMBOL,
    CASH_USD_SYMBOL,
    _FLOAT_EPS,
    FUNDAMENTALS_TTL_SECONDS,
)
from tools.portfolio.adapters.refresh_checks import date_price, note_price, refresh_fx
from tools.portfolio.domain.models import PortfolioState, Holding, _now_iso
from tools.portfolio.ports.price_port import MarketPricePort

log = get_logger(__name__)

_USDTHB_TICKER = "USDTHB=X"
_PRICE_FETCH_TIMEOUT = 6.0


def _yf_symbol(symbol: str, currency: str) -> str:
    """แปลง symbol -> ticker ที่ yfinance รู้จัก (THB -> เติม .BK, Gold -> GC=F)"""
    sym = (symbol or "").strip().upper()
    if sym in ("GOLD-99.99", "GOLD", "XAU", "GOLD99.99"):
        return "GC=F"
    if currency == "THB" and not symbol.endswith(".BK"):
        return f"{symbol}.BK"
    return symbol


def _last_trade_day(tk: yf.Ticker) -> Optional[str]:
    """The Bangkok day of the last trade. Yahoo sends it along with the price; no extra request."""
    try:
        day = bangkok_day(tk.history_metadata.get("regularMarketTime"))
    except Exception:
        return None
    return day.isoformat() if day else None


def _fetch_quote(yf_symbol: str) -> Tuple[Optional[float], Optional[str]]:
    try:
        tk = yf.Ticker(yf_symbol)
        fi = tk.fast_info
        last = getattr(fi, "last_price", None)
        if last is not None and float(last) > 0:
            return float(last), _last_trade_day(tk)
        hist = tk.history(period="1d")
        if not hist.empty:
            val = float(hist["Close"].iloc[-1])
            if val > 0:
                return val, _last_trade_day(tk)
    except Exception as e:
        log.warning("fetch price failed for %s: %s", yf_symbol, e)
    return None, None


def _fetch_last_price(yf_symbol: str) -> Optional[float]:
    return _fetch_quote(yf_symbol)[0]


def _fetch_fx_rate() -> Optional[float]:
    adapter = PriceYFinanceAdapter()
    rate, _ = adapter.fetch_fx_rate()
    return rate


# An answer from Yahoo without any of these, a value, a P/E or an EPS is only a label, not news about the company
_COMPANY_FIGURES = (
    "regularMarketPrice", "currentPrice",
    "payoutRatio", "dividendRate", "trailingAnnualDividendRate", "dividendYield", "trailingAnnualDividendYield",
)


class PriceYFinanceAdapter(MarketPricePort):
    """yfinance market price, FX rate, and fundamentals adapter with in-memory TTL caching."""

    def __init__(self, price_ttl_seconds: float = 60.0):
        self.price_ttl = price_ttl_seconds
        self._price_cache: Dict[str, Tuple[float, float]] = {}  # symbol -> (price, timestamp)

    def fetch_price(self, symbol: str, currency: Literal["THB", "USD"]) -> Optional[float]:
        return self.fetch_quote(symbol, currency)[0]

    def fetch_quote(self, symbol: str, currency: Literal["THB", "USD"]) -> Tuple[Optional[float], Optional[str]]:
        if currency not in ("THB", "USD"):
            raise ValueError(f"currency ต้องเป็น 'THB' หรือ 'USD' (got '{currency}')")
        if symbol.strip().upper().startswith("PVD_"):
            return None, None
        return _fetch_quote(_yf_symbol(symbol, currency))

    def fetch_fx_rate(
        self, date_str: Optional[str] = None, fallback_rate: Optional[float] = None
    ) -> Tuple[float, Literal["historical", "live", "fallback"]]:
        """Fetch USDTHB exchange rate.

        Date-matching policy for historical lookups:
        - When date_str is provided and earlier than today, look back up to 5 days using close.asof(target_dt).
        - This automatically matches weekend queries (e.g. Saturday/Sunday) to the previous trading day's close.
        - If historical or live fetch fails, returns (fallback_rate or 36.5, "fallback").
        - ISOLATION INVARIANT: Fallback rate is strictly for portfolio currency conversions and MUST NEVER
          be registered as a verified macro market observable.
        """
        default_fallback = fallback_rate if fallback_rate is not None and fallback_rate > 0 else 36.5
        today_str = datetime.now().strftime("%Y-%m-%d")

        if date_str and date_str.strip() and date_str.strip() < today_str:
            clean_date = date_str.strip()

            def _get_historical():
                try:
                    target_dt = datetime.strptime(clean_date, "%Y-%m-%d")
                except Exception:
                    return None
                start_dt = target_dt - timedelta(days=5)
                end_dt = target_dt + timedelta(days=1)
                df = yf.download(
                    _USDTHB_TICKER,
                    start=start_dt.strftime("%Y-%m-%d"),
                    end=end_dt.strftime("%Y-%m-%d"),
                    progress=False,
                )
                if df is not None and not df.empty:
                    close = df["Close"]
                    if hasattr(close, "columns"):
                        close = close.iloc[:, 0]
                    if hasattr(close.index, "tz") and close.index.tz is not None:
                        close.index = close.index.tz_localize(None)
                    val = close.asof(target_dt)
                    if val is not None:
                        val_float = float(val)
                        if val_float > 0 and val_float == val_float:
                            return round(val_float, 4)
                return None

            try:
                rate = with_retry(_get_historical)
                if rate is not None:
                    return rate, "historical"
            except Exception:
                pass
            log.warning("Historical USDTHB FX rate lookup for %s failed; using fallback %.4f", clean_date, default_fallback)
            return default_fallback, "fallback"

        try:
            live = _fetch_last_price(_USDTHB_TICKER)
            if live is not None and live > 0:
                return round(live, 4), "live"
        except Exception:
            pass

        log.warning("Live USDTHB FX rate fetch failed; using fallback %.4f (source=fallback)", default_fallback)
        return default_fallback, "fallback"

    def refresh_portfolio_prices(self, state: PortfolioState) -> Dict[str, str]:

        targets = []
        pvd_results: Dict[str, str] = {}
        for h in state.holdings:
            if h.asset_type == "PVD" or h.symbol.upper().startswith("PVD_"):
                valuation = h.pvd_valuation
                pvd_results[h.symbol] = (
                    f"Statement NAV {valuation.statement_nav} THB ({valuation.as_of_date.isoformat()})"
                    if valuation is not None else "Statement NAV unavailable"
                )
                continue
            if h.asset_type in ("Cash", "Fund") or is_coop(h.asset_type):
                continue
            if h.avg_cost_usd is not None:
                targets.append((h, h.symbol, "USD"))
            elif h.avg_cost_thb is not None:
                targets.append((h, h.symbol, "THB"))

        if not targets:
            state.price_refresh_info = pvd_results
            return pvd_results

        results: Dict[str, str] = dict(pvd_results)
        fetched_fx, fx_source = self.fetch_fx_rate()
        fx_rate, fx_label = refresh_fx(state, fetched_fx, fx_source)
        results["USDTHB"] = fx_label

        def _fetch_one(t: Tuple[Holding, str, str]) -> Tuple[Holding, Optional[float], str, Optional[str]]:
            holding, symbol, ccy = t
            price, source_day = self.fetch_quote(symbol, ccy)  # type: ignore
            return holding, price, ccy, source_day

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(targets), 8)) as ex:
            futs = {ex.submit(_fetch_one, t): t for t in targets}
            done, not_done = concurrent.futures.wait(futs.keys(), timeout=_PRICE_FETCH_TIMEOUT * len(targets))

            for f in done:
                try:
                    holding, price, ccy, source_day = f.result()
                    note_price(holding, price, ccy, source_day=source_day)
                    if price is not None and price > 0:
                        date_price(holding, price, ccy, source_day)
                        if ccy == "USD":
                            holding.current_price_usd = price
                            if fx_rate:
                                holding.current_price_thb = round(price * fx_rate, 2)
                        else:
                            holding.current_price_thb = price
                            if fx_rate:
                                holding.current_price_usd = round(price / fx_rate, 2)
                        if fx_rate:
                            holding.fx_rate = fx_rate
                        results[holding.symbol] = f"{price:.2f} {ccy}"
                    else:
                        results[holding.symbol] = "fetch failed (kept previous)"
                except Exception as e:
                    t = futs[f]
                    results[t[1]] = f"error: {e}"
                    note_price(t[0], None, t[2])

            for f in not_done:
                f.cancel()
                t = futs[f]
                note_price(t[0], None, t[2])
                results[t[1]] = "timeout (kept previous)"

        state.price_refresh_info = results
        return results

    def fetch_fundamentals(self, state: PortfolioState, force: bool = False) -> Dict[str, str]:
        now = time.time()
        results: Dict[str, str] = {}

        def _process_one(h: Holding):
            if h.asset_type in ("Cash", "Fund", "Gold", "PVD") or is_coop(h.asset_type) or h.symbol.upper().startswith("PVD_"):
                h.fundamentals_updated_at = now
                return
            if not force and h.fundamentals_updated_at is not None:
                if now - h.fundamentals_updated_at < FUNDAMENTALS_TTL_SECONDS:
                    results[h.symbol] = "cached (TTL valid)"
                    return

            ccy = "USD" if h.avg_cost_usd is not None else "THB"
            yf_sym = _yf_symbol(h.symbol, ccy)
            try:
                with check("portfolio.fundamentals", h.symbol) as answer:
                    company = get_company_data().get(yf_sym, Part.PROFILE)
                    info = answer.got(company.content)
                    if company.is_old:  # the holding has figures of an earlier day already, with their own time
                        raise CompanyDataUnavailableError(f"only data of {company.day}, kept previous")

                facts = read_company_facts(info, ccy)
                market_value, pe, eps = facts.market_value, facts.trailing_pe, facts.trailing_eps
                if (market_value, pe, eps) == (None, None, None) and all(info.get(name) is None for name in _COMPANY_FIGURES):
                    results[h.symbol] = "error: no company figures (kept previous)"
                    return

                payout = info.get("payoutRatio")
                div_rate = info.get("dividendRate") or info.get("trailingAnnualDividendRate")
                div_yield_raw = info.get("dividendYield")
                trailing_yield_raw = info.get("trailingAnnualDividendYield")
                long_name = info.get("longName") or info.get("shortName")

                if long_name and isinstance(long_name, str):
                    h.company_name = long_name
                # What Yahoo no longer gives is gone (a loss has no P/E), so nothing old is kept
                h.pe_ratio = float(pe) if pe is not None else None
                h.eps = float(eps) if eps is not None else None
                h.payout_ratio = None
                if payout is not None and payout > 0:
                    h.payout_ratio = float(payout * 100) if payout <= 1.0 else float(payout)
                h.market_cap_value = float(market_value.amount) if market_value is not None else None
                h.dividend_per_share = float(div_rate) if div_rate is not None and div_rate >= 0 else None

                div_yield_val = None
                if div_yield_raw is not None and div_yield_raw >= 0:
                    # Yahoo sends this one in percent already (0.74 = 0.74%), the trailing one as a fraction
                    div_yield_val = float(div_yield_raw)
                elif trailing_yield_raw is not None and trailing_yield_raw >= 0:
                    div_yield_val = float(trailing_yield_raw * 100)

                h.dividend_yield = round(div_yield_val, 2) if div_yield_val is not None else None

                h.fundamentals_updated_at = now
                results[h.symbol] = "ok"
            except Exception as e:
                log.warning("fetch fundamentals failed for %s: %s", h.symbol, e)
                results[h.symbol] = f"error: {e}"

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            list(ex.map(_process_one, state.holdings))

        return results
