"""One browser-like Yahoo session for the process.

yfinance already keeps a single cookie and crumb per process, so opening a new session for
every symbol only repeats the TLS handshake. impersonate="chrome" is required: Yahoo answers
a plain session with YFRateLimitError on the first request.
"""
from functools import lru_cache
from typing import Any, Optional


@lru_cache(maxsize=1)
def get_yahoo_session() -> Optional[Any]:
    try:
        from curl_cffi import requests as c_requests

        return c_requests.Session(timeout=5.0, impersonate="chrome")
    except Exception:
        return None
