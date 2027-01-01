from typing import Literal
import pandas as pd
import yfinance as yf
from core.data_health import watched
from core.logger import get_logger
from core.retry import with_retry as _with_retry

log = get_logger(__name__)

Market = Literal["TH", "US"]

def _currency_for(market: Market) -> str:
    """Derive currency code ของรายงานราคา/งบจาก market"""
    return "THB" if market == "TH" else "USD"

@watched("equity.news_yahoo", item="ticker")
def _yf_news(ticker: str) -> list:
    try:
        return yf.Ticker(ticker).news
    except Exception as exc:
        log.warning("Yahoo news page failed for %s, searching instead: %s", ticker, exc)
    found = _with_retry(lambda: yf.Search(ticker, max_results=0, news_count=20, raise_errors=True).news)
    # A search also matches words, so a short ticker brings news about something else.
    return [item for item in found if ticker.upper() in (item.get("relatedTickers") or ())]

def _fmt_number(value, fmt=".2f", suffix="") -> str:
    if value is None:
        return "N/A"
    try:
        v = float(value)
        if pd.isna(v):
            return "N/A"
        return f"{v:{fmt}}{suffix}"
    except (TypeError, ValueError):
        return "N/A"

def _fmt_large(value, currency_code: str = "USD") -> str:
    """แปลง marketCap เป็น B/M/T พร้อมระบุสกุล (default USD เพื่อ back-compat)"""
    if value is None:
        return "N/A"
    try:
        v = float(value)
        if pd.isna(v):
            return "N/A"
    except (TypeError, ValueError):
        return "N/A"
    if v >= 1e12:
        return f"{v / 1e12:.2f}T {currency_code}"
    if v >= 1e9:
        return f"{v / 1e9:.2f}B {currency_code}"
    if v >= 1e6:
        return f"{v / 1e6:.2f}M {currency_code}"
    return f"{v:.0f} {currency_code}"
