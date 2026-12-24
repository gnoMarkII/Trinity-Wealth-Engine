"""Reporting currency of each statement from Yahoo Finance."""
import logging
import time
from typing import Optional

from core.data_health import check
from tools.market.yahoo_session import get_yahoo_session

log = logging.getLogger(__name__)

_URL = "https://query2.finance.yahoo.com/ws/fundamentals-timeseries/v1/finance/timeseries/{symbol}"
_SERIES = ("annualTotalAssets", "annualNetIncome", "quarterlyTotalAssets", "quarterlyNetIncome")
_SINCE = 1262304000  # 2010-01-01


def fetch_currencies(symbol: str, timeout: float = 20) -> Optional[dict[str, str]]:
    """Return {period end: currency}, or None when Yahoo could not be read.

    The quote's `financialCurrency` is not used: it is wrong for some companies that report in dollars.
    """
    try:
        with check("equity.currency", symbol) as answer:
            response = get_yahoo_session().get(
                _URL.format(symbol=symbol),
                params={"symbol": symbol, "type": ",".join(_SERIES), "period1": _SINCE, "period2": int(time.time())},
                timeout=timeout,
            )
            response.raise_for_status()
            return answer.got({
                point["asOfDate"]: point["currencyCode"]
                for series in response.json()["timeseries"]["result"]
                for name in _SERIES
                for point in series.get(name) or []
                if point and point.get("currencyCode")
            })
    except Exception as exc:
        log.warning("Could not read the reporting currency of %s: %s", symbol, exc)
        return None
