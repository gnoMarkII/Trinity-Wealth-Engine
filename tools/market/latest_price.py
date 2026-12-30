"""The price of now, for text that calls it today's price: company data is kept for hours, so its price is not."""
from __future__ import annotations

import logging
from typing import Optional

import yfinance as yf

from core.data_health import check
from tools.market.yahoo_session import get_yahoo_session

log = logging.getLogger(__name__)


def get_latest_price(provider_symbol: str) -> Optional[float]:
    try:
        with check("equity.price_history", provider_symbol) as answer:
            price = answer.got(yf.Ticker(provider_symbol, session=get_yahoo_session()).fast_info["lastPrice"])
        return float(price) if price and price > 0 else None
    except Exception as exc:
        log.warning("[PRICE] | %s | no latest price: %s", provider_symbol, exc)
        return None
