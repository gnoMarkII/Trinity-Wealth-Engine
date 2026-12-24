"""Stock split history from Yahoo Finance."""
import logging
from typing import Optional

import yfinance as yf

from core.data_health import check
from tools.market.financials.domain.fiscal_calendar import parse_period_date
from tools.market.financials.domain.stock_splits import StockSplit, parse_split
from tools.market.yahoo_session import get_yahoo_session

log = logging.getLogger(__name__)


def fetch_splits(symbol: str) -> Optional[list[StockSplit]]:
    """Return a US ticker's splits of the last ten years, or None when Yahoo could not be read."""
    symbol = symbol.replace(".", "-")  # BRK.B is BRK-B on Yahoo
    try:
        with check("equity.splits", symbol) as answer:
            history = answer.got(yf.Ticker(symbol, session=get_yahoo_session()).history(period="10y", auto_adjust=False))
        if history.empty:
            return None
        ratios = history["Stock Splits"]
        found = [
            parse_split(effective, float(ratio))
            for day, ratio in ratios[ratios != 0].items()
            if (effective := parse_period_date(day)) is not None
        ]
        return [split for split in found if split is not None]
    except Exception as exc:
        log.warning("Could not read stock splits of %s: %s", symbol, exc)
        return None
