"""One browser-like Yahoo session for the process.

yfinance already keeps a single cookie and crumb per process, so opening a new session for
every symbol only repeats the TLS handshake. impersonate="chrome" is required: Yahoo answers
a plain session with YFRateLimitError on the first request.
"""
from functools import lru_cache
import time
from typing import Any, Dict, Mapping, Optional

import yfinance as yf

INFO_WAITS_SECONDS = (0.5, 1.0)  # before the second and the third try


@lru_cache(maxsize=1)
def get_yahoo_session() -> Optional[Any]:
    try:
        from curl_cffi import requests as c_requests

        return c_requests.Session(timeout=5.0, impersonate="chrome")
    except Exception:
        return None


def is_whole_info(info: Mapping[str, Any]) -> bool:
    """False when only the quote came: such an answer knows the symbol but no debt, cash or day of the newest accounts."""
    return "maxAge" in info or not info.get("quoteType")


def read_info(symbol: str, session: Optional[Any] = None) -> Dict[str, Any]:
    """Yahoo's data of one symbol, asked again while half of it is missing.

    It comes from two requests. When Yahoo refuses one, which happens when several stocks are read at once, yfinance
    leaves that half out without a word, or stops with a TypeError. The last answer is returned even if it is half.
    """
    for wait in (*INFO_WAITS_SECONDS, None):
        try:
            info = (yf.Ticker(symbol, session=session) if session is not None else yf.Ticker(symbol)).info or {}
        except TypeError:
            if wait is None:
                raise
        else:
            if wait is None or is_whole_info(info):
                return info
        time.sleep(wait)
    raise AssertionError("the last try returns or raises")
