"""Shared retry helper สำหรับ external API calls (yfinance, FRED, LLM APIs)

ใช้ pattern เดียวกับ main.py loop:
  - ตรวจ transient HTTP codes (429/500/502/503/504) + network errors
  - exponential backoff 2^attempt seconds
  - retry budget 3 attempts (re-raise after exhausted)

Exception coverage:
  - built-in TimeoutError / ConnectionError
  - requests.exceptions.{Timeout, ConnectionError, HTTPError}
  - curl_cffi.requests.exceptions.{Timeout, ConnectionError, HTTPError}  (yfinance ≥0.2.50)
  - httpx.{TimeoutException, ConnectError, HTTPStatusError}
  - google.genai.errors.APIError
  - yfinance.exceptions.YFRateLimitError
  - fallback: regex บน str(exc) สำหรับ exception ที่ถูก wrap/chain
"""
import asyncio
import re
import time
from typing import Any, Awaitable, Callable

# Pure stdlib exception matching by MRO class name (avoids coupling core/ to vendor HTTP/market SDKs)
_NETWORK_CLASS_NAMES = frozenset({
    "TimeoutError",
    "ConnectionError",
    "Timeout",
    "ReadTimeout",
    "ConnectTimeout",
    "TimeoutException",
    "ConnectError",
})
_HTTP_ERROR_CLASS_NAMES = frozenset({
    "HTTPError",
    "HTTPStatusError",
    "APIError",
})
_RATE_LIMIT_CLASS_NAMES = frozenset({
    "YFRateLimitError",
})

_MAX_RETRIES = 3
_TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}
_TRANSIENT_PATTERN = re.compile(
    r'(\b429\b|\b500\b|\b502\b|\b503\b|\b504\b'
    r'|rate.?limit|too.?many.?requests|timeout|temporarily|service.?unavailable)',
    re.IGNORECASE,
)


def _mro_names(exc: BaseException) -> set[str]:
    return {cls.__name__ for cls in type(exc).__mro__}


def _http_status(exc: Exception) -> int | None:
    """ดึง HTTP status code จาก exception — รองรับหลายรูปแบบ (.code, .status_code, .response.status_code)"""
    for attr in ("code", "status_code", "http_status"):
        v = getattr(exc, attr, None)
        if isinstance(v, int):
            return v
    resp = getattr(exc, "response", None)
    if resp is not None:
        return getattr(resp, "status_code", None)
    return None


def is_transient_error(exc: Exception) -> bool:
    """ตรวจว่า exception ควร retry หรือไม่ — ครอบทั้ง class-based check + regex fallback"""
    names = _mro_names(exc)
    if names & _RATE_LIMIT_CLASS_NAMES:
        return True
    if isinstance(exc, (TimeoutError, ConnectionError)) or (names & _NETWORK_CLASS_NAMES):
        return True
    if names & _HTTP_ERROR_CLASS_NAMES:
        code = _http_status(exc)
        if code in _TRANSIENT_HTTP_CODES:
            return True
        # บาง HTTPError ไม่มี response ผูก — fallback ไป regex บน message
    return bool(_TRANSIENT_PATTERN.search(str(exc)))


def with_retry(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """รัน fn พร้อม exponential backoff retry — re-raise ถ้า exhaust budget หรือ non-transient

    Args:
        fn: callable
        *args, **kwargs: forwarded ให้ fn
    """
    for attempt in range(_MAX_RETRIES):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if attempt < _MAX_RETRIES - 1 and is_transient_error(e):
                time.sleep(2 ** attempt)
                continue
            raise


async def with_retry_async(fn: Callable[..., Awaitable[Any]], *args: Any, **kwargs: Any) -> Any:
    """เหมือน with_retry แต่สำหรับ async callable — ใช้ asyncio.sleep แทน time.sleep

    ใช้ is_transient_error/_MAX_RETRIES ชุดเดียวกัน เพื่อไม่ให้เกณฑ์ transient error
    ระหว่าง sync/async call เพี้ยนจากกัน
    """
    for attempt in range(_MAX_RETRIES):
        try:
            return await fn(*args, **kwargs)
        except Exception as e:
            if attempt < _MAX_RETRIES - 1 and is_transient_error(e):
                await asyncio.sleep(2 ** attempt)
                continue
            raise
