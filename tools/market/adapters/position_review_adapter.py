"""YFinance Adapter for Position Review fundamentals and company profile.

Architecture Layer: tools/market/adapters/ (Layer 3 - Outbound Adapters)
Converts external yfinance API data into a clean dictionary conforming to application port.
"""
from datetime import date, datetime, timezone
import logging
from typing import Any, Dict
import pandas as pd
import yfinance as yf

from core.company_data.models import Part
from core.data_health import watched
from tools.market.company_data.bootstrap import get_company_data
from tools.market.company_facts_source import read_company_facts
from tools.market.terminal_v2.application.cache import ThreadSafeTTLCache

log = logging.getLogger(__name__)

_HISTORY_TTL_SECONDS = 6 * 3600.0
_EARNINGS_ROWS = 28  # five years plus the four quarters before them, with room for scheduled dates
_history_cache = ThreadSafeTTLCache(default_ttl_seconds=_HISTORY_TTL_SECONDS, max_entries=200)


@watched("equity.earnings_dates", item="ticker")
def _load_history(ticker: str) -> Dict[str, Any]:
    """Quarterly reported EPS by announcement date, and five years of closes not adjusted for dividends."""
    tk = yf.Ticker(ticker)
    earnings = tk.get_earnings_dates(limit=_EARNINGS_ROWS)
    prices = tk.history(period="5y", auto_adjust=False)
    if earnings is None or earnings.empty or prices.empty:
        raise ValueError(f"No earnings or price history for {ticker}")
    return {
        "reported_eps": [
            (stamp.date(), None if pd.isna(eps) else float(eps)) for stamp, eps in earnings["Reported EPS"].items()
        ],
        "unadjusted_closes": [(stamp.date(), float(close)) for stamp, close in prices["Close"].dropna().items()],
    }


class YFinancePositionReviewAdapter:
    """Outbound adapter for querying company profile, EPS, and forward estimates."""

    def get_stock_profile(self, ticker: str) -> Dict[str, Any]:
        """Fetches company metadata, EPS, P/E, revenue growth, and calendar events.

        Values Yahoo does not supply stay None; they are never replaced with placeholders.
        """
        clean_ticker = ticker.strip().upper()
        result: Dict[str, Any] = {
            "company_name": clean_ticker,
            "forward_eps": None,
            "trailing_pe": None,
            "forward_pe": None,
            "revenue_growth_pct": None,
            "upcoming_earnings_date": None,
            "reported_eps": None,
            "unadjusted_closes": None,
            "data_from": None,  # the day of the company data when newer could not be fetched
        }

        try:
            company = get_company_data().get(clean_ticker, Part.PROFILE)
            info = company.content
            if company.is_old:
                result["data_from"] = company.day
            result["company_name"] = info.get("shortName") or info.get("longName") or clean_ticker
            
            facts = read_company_facts(info)
            result["forward_eps"] = float(facts.forward_eps) if facts.forward_eps is not None else None
            if company.may_judge_price(datetime.now(timezone.utc)):
                result["trailing_pe"] = float(facts.trailing_pe) if facts.trailing_pe is not None else None
                result["forward_pe"] = float(facts.forward_pe) if facts.forward_pe is not None else None

            rev_g = info.get("revenueGrowth")
            if rev_g is not None:
                result["revenue_growth_pct"] = float(rev_g) * 100.0

            # Upcoming earnings date from calendar (ignore already-elapsed dates)
            cal = yf.Ticker(clean_ticker).calendar
            if cal is not None and not (hasattr(cal, "empty") and cal.empty):
                if isinstance(cal, dict) and "Earnings Date" in cal:
                    ed = cal["Earnings Date"]
                    if ed and len(ed) > 0:
                        today_d = date.today()
                        future_dates = []
                        for item in ed:
                            try:
                                item_str = str(item)[:10]
                                item_d = datetime.strptime(item_str, "%Y-%m-%d").date()
                                if item_d >= today_d:
                                    future_dates.append(item_str)
                            except Exception:
                                pass
                        if future_dates:
                            result["upcoming_earnings_date"] = min(future_dates)

            # Yahoo does not say which currency reported EPS is in, so it can only be compared with
            # the price when the company reports in the currency it trades in.
            if facts.one_currency:
                try:
                    result.update(_history_cache.get_or_set(clean_ticker, lambda: _load_history(clean_ticker)))
                except Exception as exc:
                    log.warning("Earnings history unavailable for %s: %s", clean_ticker, exc)
        except Exception as exc:
            log.warning("YFinancePositionReviewAdapter failed for %s: %s", clean_ticker, exc)

        return result
