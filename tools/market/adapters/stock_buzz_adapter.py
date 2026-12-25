"""Counts of Reddit posts per ticker (ApeWisdom) and the tickers Yahoo's visitors look up now."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import logging
from typing import Any, Callable, Collection, Dict, List, Optional, Sequence

import requests
from yfinance.data import YfData

from application.equity.screener_ports import ScreenerDataError
from core.data_health import check
from core.equity_screener.buzz import ListedNow, Mentions
from core.portfolio.security_identity import share_class_key
from tools.market.yahoo_session import get_yahoo_session

log = logging.getLogger(__name__)

MENTIONS_URL = "https://apewisdom.io/api/v1.0/filter/all-stocks/page/{page}"
QUOTES_URL = "https://query1.finance.yahoo.com/v7/finance/quote"
TRENDING_URL = "https://query1.finance.yahoo.com/v1/finance/trending/US"
PAGES = 2  # a hundred names each, funds included
QUOTES_AT_ONCE = 100


def _get_json(url: str) -> Any:
    response = requests.get(url, timeout=15)
    response.raise_for_status()
    return response.json()


def _yahoo_json(url: str, params: Dict[str, Any]) -> Any:
    return YfData(session=get_yahoo_session()).get_raw_json(url, params=params)


def _dec(value: Any) -> Optional[Decimal]:
    if value is None:
        return None
    try:
        out = Decimal(str(value))
    except InvalidOperation:
        return None
    return out if out.is_finite() else None


class StockBuzzAdapter:
    """Implements StockBuzzPort."""

    def __init__(
        self,
        get_json: Callable[[str], Any] = _get_json,
        yahoo_json: Callable[[str, Dict[str, Any]], Any] = _yahoo_json,
    ) -> None:
        self._get_json = get_json
        self._yahoo_json = yahoo_json

    def fetch_mentions(self) -> List[Mentions]:
        try:
            with check("screener.mentions") as answer:
                rows = [row for page in range(1, PAGES + 1) for row in self._get_json(MENTIONS_URL.format(page=page))["results"]]
                counts = {
                    share_class_key(r["ticker"]): (int(r["mentions"]), None if r["mentions_24h_ago"] is None else int(r["mentions_24h_ago"]))
                    for r in rows
                }
                return answer.got([Mentions(symbol, now, before) for symbol, (now, before) in counts.items()])
        except Exception as exc:
            raise ScreenerDataError(f"counts of posts failed: {type(exc).__name__}") from exc

    def fetch_listed(self, symbols: Sequence[str]) -> Dict[str, ListedNow]:
        out: Dict[str, ListedNow] = {}
        try:
            with check("screener.buzz_quotes") as answer:
                for start in range(0, len(symbols), QUOTES_AT_ONCE):
                    part = ",".join(symbols[start : start + QUOTES_AT_ONCE])
                    for q in self._yahoo_json(QUOTES_URL, {"symbols": part})["quoteResponse"]["result"]:
                        out[q["symbol"]] = ListedNow(
                            name=q.get("longName") or q.get("shortName") or q["symbol"],
                            is_stock=q.get("quoteType") == "EQUITY",
                            price=_dec(q.get("regularMarketPrice")),
                            change_pct=_dec(q.get("regularMarketChangePercent")),
                        )
                return answer.got(out)
        except Exception as exc:
            raise ScreenerDataError(f"quotes failed: {type(exc).__name__}") from exc

    def fetch_trending(self) -> Optional[Collection[str]]:
        try:
            with check("screener.trending") as answer:
                quotes = self._yahoo_json(TRENDING_URL, {"count": 50})["finance"]["result"][0]["quotes"]
                return answer.got({q["symbol"] for q in quotes})
        except Exception as exc:
            log.warning("[STOCK_BUZZ] | Yahoo trending list not read | %s", type(exc).__name__)
            return None
