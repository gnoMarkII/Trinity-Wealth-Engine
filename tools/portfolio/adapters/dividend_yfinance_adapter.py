"""Dividend adapter implementing DividendHistoryPort via yfinance."""
import logging
from datetime import datetime
from typing import Dict, List, Mapping, Optional
import pandas as pd
import yfinance as yf

from core.data_health import check
from tools.portfolio.ports.dividend_port import DividendHistoryPort

log = logging.getLogger(__name__)


# Listing exchange -> (yfinance ticker suffix, dividend currency). The ".BK" suffix is a
# yfinance convention and belongs only here, never in domain or service logic.
_MARKET_CONVENTIONS = {"TH": (".BK", "THB"), "US": ("", "USD")}


def _yf_ticker(symbol: str, market: str) -> str:
    suffix, _ = _MARKET_CONVENTIONS[market]
    return symbol if not suffix or symbol.endswith(suffix) else f"{symbol}{suffix}"


class DividendYFinanceAdapter(DividendHistoryPort):
    """Adapter fetching dividend history from yfinance."""

    requires_network: bool = True

    def fetch_dividend_history(
        self, symbols: List[str], markets: Optional[Mapping[str, str]] = None
    ) -> Dict[str, List[Dict]]:
        results: Dict[str, List[Dict]] = {}
        markets = markets or {}

        for sym in symbols:
            clean_sym = sym.strip().upper()
            market = str(markets.get(sym) or markets.get(clean_sym) or "").upper()
            if market not in _MARKET_CONVENTIONS:
                log.warning("[DIVIDEND] | %s skipped | no listing market given", clean_sym)
                results[clean_sym] = []
                continue
            yf_sym = _yf_ticker(clean_sym, market)
            currency = _MARKET_CONVENTIONS[market][1]
            try:
                ticker = yf.Ticker(yf_sym)
                with check("portfolio.dividends", clean_sym) as answer:
                    divs = answer.got(ticker.dividends)
                if divs is None or divs.empty:
                    results[clean_sym] = []
                    continue

                div_list = []
                for dt, amount in divs.items():
                    date_str = pd.Timestamp(dt).strftime("%Y-%m-%d")
                    div_list.append({
                        "date": date_str,
                        "amount": float(amount),
                        "currency": currency,
                    })
                div_list.sort(key=lambda x: x["date"])
                results[clean_sym] = div_list
            except Exception as e:
                # Left out of the results: "no answer" must not read as "never paid a dividend".
                log.warning("Failed to fetch dividend history for %s: %s", clean_sym, e)

        return results
