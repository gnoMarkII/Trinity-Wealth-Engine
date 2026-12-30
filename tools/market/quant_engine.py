"""Deterministic price-based Quant Engine — Beta/Volatility/MDD/RSI/MACD คำนวณ local ทั้งหมดจาก yfinance history

ฟังก์ชันในไฟล์นี้เป็น internal helper (ไม่ใช่ @tool) — ถูกเรียกจาก tools/market/equity_quant_tool.py
เท่านั้น เพื่อประกอบ QuantSignals แบบ deterministic ไม่มี LLM แทรกแซงค่าตัวเลข
"""
import time
from datetime import datetime, timezone, timedelta
from typing import Optional, Dict, List, Tuple, Literal, Any

import math
import numpy as np
import pandas as pd
import yfinance as yf
from langsmith import traceable
from pydantic import BaseModel

from core.data_health import check
from core.logger import get_logger
from core.retry import with_retry as _with_retry
from schemas.micro_quant_schemas import AtomicMarketSnapshot
from tools.market.company_facts_source import read_company_facts
from tools.market.financial_autopsy import FinancialAutopsyPeriod
from tools.market.market_calendar import get_last_completed_regular_session, get_us_market_session_info

log = get_logger(__name__)

_MIN_TRADING_DAYS = 45  # เกณฑ์เดียวกับ Correlation Quality Guard ของ Macro (5.7 Pillar 4)


class PriceSeriesQuality(BaseModel):
    trading_days: int
    is_valid: bool
    stale_reason: Optional[str] = None
    # Only set by compute_beta: Pearson correlation of stock vs benchmark daily returns.
    correlation: Optional[float] = None


# --- Shared price-history cache (ลด .history() call ซ้ำระหว่าง beta/vol/mdd/technical ของ ticker เดียวกัน) ---
_HISTORY_CACHE: Dict[Tuple[str, str], Tuple[pd.DataFrame, float]] = {}
_HISTORY_ERROR_CACHE: Dict[Tuple[str, str], float] = {}
_HISTORY_SUCCESS_TTL_SECONDS = 6 * 3600
_HISTORY_ERROR_TTL_SECONDS = 60.0


def _extract_col_series(df: Optional[pd.DataFrame], col_name: str) -> Optional[pd.Series]:
    """Extract a 1D column Series safely even when yfinance returns MultiIndex/duplicate columns."""
    if df is None or col_name not in df:
        return None
    col = df[col_name]
    if isinstance(col, pd.DataFrame):
        if col.shape[1] == 0:
            return None
        col = col.iloc[:, 0]
    return col


def _get_price_history(provider_symbol: str, period: str) -> pd.DataFrame:
    """ดึงราคาย้อนหลังพร้อม retry + cache TTL (success 6h / error 60s) ป้องกัน rate-limit จาก .history()"""
    key = (provider_symbol, period)
    now = time.time()

    if key in _HISTORY_CACHE:
        df, ts = _HISTORY_CACHE[key]
        if now - ts < _HISTORY_SUCCESS_TTL_SECONDS:
            return df
        del _HISTORY_CACHE[key]

    if key in _HISTORY_ERROR_CACHE:
        ts = _HISTORY_ERROR_CACHE[key]
        if now - ts < _HISTORY_ERROR_TTL_SECONDS:
            raise RuntimeError(f"cached failure for {provider_symbol} ({period})")
        del _HISTORY_ERROR_CACHE[key]

    try:
        with check("equity.price_history", provider_symbol) as answer:
            df = answer.got(_with_retry(lambda: yf.Ticker(provider_symbol).history(period=period, auto_adjust=False)))
    except Exception as e:
        log.warning("_get_price_history failed | %s (%s): %s", provider_symbol, period, e)
        _HISTORY_ERROR_CACHE[key] = now
        raise

    if df is not None and isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        level_0 = df.columns.get_level_values(0)
        level_1 = df.columns.get_level_values(1) if df.columns.nlevels > 1 else level_0
        df.columns = level_1 if ("Close" not in level_0 and "Close" in level_1) else level_0
        if df.columns.duplicated().any():
            df = df.loc[:, ~df.columns.duplicated(keep="first")]

    close_s = _extract_col_series(df, "Close")
    if df is not None and not df.empty and close_s is not None:
        valid_mask = close_s.notna() & (pd.to_numeric(close_s, errors="coerce") > 0)
        high_s = _extract_col_series(df, "High")
        low_s = _extract_col_series(df, "Low")
        vol_s = _extract_col_series(df, "Volume")
        if high_s is not None and low_s is not None:
            high_n = pd.to_numeric(high_s, errors="coerce")
            low_n = pd.to_numeric(low_s, errors="coerce")
            valid_mask = valid_mask & (high_n >= low_n) & (high_n > 0) & (low_n >= 0)
        if vol_s is not None:
            vol_n = pd.to_numeric(vol_s, errors="coerce")
            valid_mask = valid_mask & (vol_n >= 0)
        df = df[valid_mask]

    _HISTORY_CACHE[key] = (df, now)
    return df


def _select_return_price_series(df: pd.DataFrame) -> pd.Series:
    """Select appropriate price series for return/volatility/beta calculation.
    Prefers 'Adj Close' when available and strictly positive/finite to remove artificial jumps from splits/dividends;
    falls back to finite positive 'Close'."""
    adj_col = _extract_col_series(df, "Adj Close")
    if adj_col is not None:
        adj = pd.to_numeric(adj_col, errors="coerce")
        if len(adj) == len(df) and bool(np.isfinite(adj).all()) and bool((adj > 0).all()):
            return adj.astype(float)
    close_col = _extract_col_series(df, "Close")
    if close_col is None:
        return pd.Series(dtype=float)
    close = pd.to_numeric(close_col, errors="coerce")
    return close.where(np.isfinite(close) & (close > 0))


def _quality_from_df(df: Optional[pd.DataFrame]) -> PriceSeriesQuality:
    n = 0 if df is None else len(df)
    if n < _MIN_TRADING_DAYS:
        return PriceSeriesQuality(trading_days=n, is_valid=False, stale_reason="insufficient_trading_history")
    return PriceSeriesQuality(trading_days=n, is_valid=True)


def _fetch_error_quality() -> PriceSeriesQuality:
    return PriceSeriesQuality(trading_days=0, is_valid=False, stale_reason="fetch_error")


@traceable(run_type="tool")
def compute_beta(provider_symbol: str, benchmark: str = "^GSPC", period: str = "2y") -> Tuple[Optional[float], PriceSeriesQuality]:
    """คำนวณ Beta เทียบ benchmark จาก daily returns covariance/variance — ต้องมีวันทำการที่ overlap กันจริง ≥45 วัน"""
    try:
        stock_df = _get_price_history(provider_symbol, period)
        bench_df = _get_price_history(benchmark, period)
    except Exception:
        return None, _fetch_error_quality()

    if stock_df.empty or bench_df.empty or "Close" not in stock_df or "Close" not in bench_df:
        return None, PriceSeriesQuality(trading_days=0, is_valid=False, stale_reason="insufficient_trading_history")

    stock_ret = _select_return_price_series(stock_df).pct_change().dropna()
    bench_ret = _select_return_price_series(bench_df).pct_change().dropna()
    aligned = pd.concat([stock_ret, bench_ret], axis=1, join="inner")
    aligned.columns = ["stock", "bench"]
    overlapping_days = len(aligned)

    if overlapping_days < _MIN_TRADING_DAYS:
        return None, PriceSeriesQuality(trading_days=overlapping_days, is_valid=False, stale_reason="insufficient_trading_history")

    variance = aligned["bench"].var()
    if not variance or pd.isna(variance) or variance == 0:
        return None, PriceSeriesQuality(trading_days=overlapping_days, is_valid=False, stale_reason="zero_benchmark_variance")

    covariance = aligned["stock"].cov(aligned["bench"])
    beta = float(covariance / variance)
    corr = aligned["stock"].corr(aligned["bench"])
    correlation = round(float(corr), 3) if pd.notna(corr) else None
    return round(beta, 2), PriceSeriesQuality(trading_days=overlapping_days, is_valid=True, correlation=correlation)


@traceable(run_type="tool")
def compute_volatility(provider_symbol: str, period: str = "1y") -> Tuple[Optional[float], PriceSeriesQuality]:
    """Annualized Volatility (%) จาก std ของ daily returns * sqrt(252)"""
    try:
        df = _get_price_history(provider_symbol, period)
    except Exception:
        return None, _fetch_error_quality()

    quality = _quality_from_df(df)
    if not quality.is_valid or "Close" not in df or df["Close"].empty:
        return None, quality

    returns = _select_return_price_series(df).pct_change().dropna()
    if returns.empty:
        return None, PriceSeriesQuality(trading_days=quality.trading_days, is_valid=False, stale_reason="insufficient_trading_history")

    vol_pct = float(returns.std() * (252 ** 0.5) * 100)
    return round(vol_pct, 2), quality


@traceable(run_type="tool")
def compute_mdd(provider_symbol: str, period: str = "3y") -> Tuple[Optional[float], PriceSeriesQuality]:
    """Maximum Drawdown (%) จาก running peak-to-trough ของราคาปรับปันผล/แตกพาร์ (Adj Close)

    ใช้ราคาปิดดิบไม่ได้: วัน XD ราคาลดลงตามปันผลที่จ่ายออกไป ซึ่งไม่ใช่การขาดทุนของผู้ถือ
    """
    try:
        df = _get_price_history(provider_symbol, period)
    except Exception:
        return None, _fetch_error_quality()

    quality = _quality_from_df(df)
    if not quality.is_valid or "Close" not in df or df["Close"].empty:
        return None, quality

    close = _select_return_price_series(df)
    if close.empty:
        return None, quality
    running_max = close.cummax()
    drawdown = (close - running_max) / running_max
    mdd_pct = float(drawdown.min() * 100)
    return round(mdd_pct, 2), quality


@traceable(run_type="tool")
def compute_technical_indicators(provider_symbol: str, period: str = "1y") -> Tuple[Optional[dict], PriceSeriesQuality]:
    """RSI(14) + MACD(12,26,9) จากราคาปิดย้อนหลัง — คืน {rsi_14, macd, macd_signal_line, macd_signal}"""
    try:
        df = _get_price_history(provider_symbol, period)
    except Exception:
        return None, _fetch_error_quality()

    quality = _quality_from_df(df)
    if not quality.is_valid or "Close" not in df or df["Close"].empty:
        return None, quality

    close = df["Close"]

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    # Wilder's smoothing (alpha = 1/14): the RSI every charting platform shows. A 14-day simple
    # mean (Cutler's RSI) diverged by up to ~18 points on PTT/CPALL.
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))
    # avg_loss==0 ทำให้ rs หารด้วย NaN แล้วได้ NaN ทั้งที่ทางคณิตศาสตร์ RSI ต้องเป็นค่าปลายสุด
    # (ไม่มีวันขาดทุนเลยในช่วง 14 วัน = RSI 100, ราคาทรงตัวไม่ขยับเลย = RSI 50 เป็นกลาง)
    rsi = rsi.where(~((avg_loss == 0) & (avg_gain > 0)), 100.0)
    rsi = rsi.where(~((avg_loss == 0) & (avg_gain == 0)), 50.0)
    rsi_14 = float(rsi.iloc[-1]) if not rsi.empty and pd.notna(rsi.iloc[-1]) else None

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    macd_val = float(macd_line.iloc[-1]) if not macd_line.empty and pd.notna(macd_line.iloc[-1]) else None
    signal_val = float(signal_line.iloc[-1]) if not signal_line.empty and pd.notna(signal_line.iloc[-1]) else None

    if rsi_14 is None:
        return None, PriceSeriesQuality(trading_days=quality.trading_days, is_valid=False, stale_reason="insufficient_trading_history")

    macd_signal = None
    if macd_val is not None and signal_val is not None:
        macd_signal = "bullish" if macd_val > signal_val else "bearish"

    return {
        "rsi_14": round(rsi_14, 2),
        "macd": round(macd_val, 4) if macd_val is not None else None,
        "macd_signal_line": round(signal_val, 4) if signal_val is not None else None,
        "macd_signal": macd_signal,
    }, quality


def _fiscal_gap_days(date_a: str, date_b: str) -> Optional[int]:
    """หาจำนวนวันห่างระหว่าง fiscal_period_end 2 ค่า (string 'YYYY-MM-DD') — None ถ้า parse ไม่ได้"""
    try:
        return abs((datetime.fromisoformat(date_a) - datetime.fromisoformat(date_b)).days)
    except (TypeError, ValueError):
        return None


_YOY_GAP_MIN_DAYS = 300
_YOY_GAP_MAX_DAYS = 400


@traceable(run_type="parser")
def compute_growth_rates(periods: List[FinancialAutopsyPeriod]) -> Tuple[dict, List[str]]:
    """คำนวณ Revenue/Net Income YoY Growth จาก periods[0] (ล่าสุด) เทียบ periods[1] (ก่อนหน้า)

    Guard: ต้องมี ≥2 periods และห่างกันจริง 300-400 วัน ไม่งั้นไม่ใช่ 'YoY' ที่แท้จริง (อาจเป็น
    TTM/quarterly ปนมาจาก financial_autopsy's fiscal period clustering) — ไม่คำนวณถ้าไม่ผ่านเกณฑ์
    Guard: ค่า previous ≤ 0 ทำให้ % growth ไม่มีความหมาย (หารด้วยฐานติดลบ/ศูนย์) — ข้ามไป ไม่คำนวณ

    Returns:
        (result_dict, flags) — result_dict มี key revenue_growth_yoy_pct / net_income_growth_yoy_pct
        เป็น None เสมอถ้าคำนวณไม่ได้ ไม่มีการเดา/ประมาณค่าแทน
    """
    result = {"revenue_growth_yoy_pct": None, "net_income_growth_yoy_pct": None}

    if len(periods) < 2:
        return result, ["insufficient_periods:growth"]

    latest, previous = periods[0], periods[1]
    gap_days = _fiscal_gap_days(latest.fiscal_period_end, previous.fiscal_period_end)
    if gap_days is None or not (_YOY_GAP_MIN_DAYS <= gap_days <= _YOY_GAP_MAX_DAYS):
        return result, ["non_annual_period_gap:growth"]

    flags: List[str] = []

    if latest.total_revenue is not None and previous.total_revenue is not None:
        if previous.total_revenue > 0:
            result["revenue_growth_yoy_pct"] = round(
                (latest.total_revenue - previous.total_revenue) / previous.total_revenue * 100, 2
            )
        else:
            flags.append("base_year_negative:revenue_growth")

    if latest.net_income is not None and previous.net_income is not None:
        if previous.net_income > 0:
            result["net_income_growth_yoy_pct"] = round(
                (latest.net_income - previous.net_income) / previous.net_income * 100, 2
            )
        else:
            flags.append("base_year_negative:net_income_growth")

    return result, flags


_PRICE_PERCENTILE_MIN_DAYS = 250  # ~1 ปีเทรดจริง — เกณฑ์ขั้นต่ำให้คำนวณได้แม้ประวัติจะสั้นกว่า 5 ปีเต็ม


@traceable(run_type="tool")
def compute_price_percentile(provider_symbol: str, period: str = "5y") -> Tuple[Optional[float], Optional[float], PriceSeriesQuality]:
    """Percentile rank + Z-score ของราคาปิดล่าสุด เทียบ distribution ราคาปิดย้อนหลัง (period)

    หมายเหตุสำคัญ: นี่คือ Percentile ของ 'ราคา' ไม่ใช่ Valuation Multiple (P/E) — yfinance ไม่มี
    point-in-time fundamentals ให้คำนวณ Valuation Percentile ย้อนหลังได้จริง (ข้อจำกัดเดียวกับที่
    ทำให้ต้องเป็น Forward-tracking แทน Backtest ใน tools/market/quant_history.py)

    Atomic Pair Guard:
    1. แปลง Close เป็น numeric และตรวจ NaN / non-finite
    2. หาก latest close ใช้ไม่ได้ -> percentile=None, zscore=None, stale_reason="latest_close_unavailable"
    3. กรองค่า non-finite ออก และตรวจว่าต้องมีข้อมูลเหลือ ≥250 วัน
    4. ทั้ง percentile และ z-score ต้องได้ค่า finite พร้อมกัน หรือเป็น None พร้อมกันเสมอ
    """
    try:
        df = _get_price_history(provider_symbol, period)
    except Exception:
        return None, None, _fetch_error_quality()

    if df is None or "Close" not in df or df["Close"].empty:
        return None, None, PriceSeriesQuality(trading_days=0, is_valid=False, stale_reason="insufficient_trading_history")

    raw_close = pd.to_numeric(df["Close"], errors="coerce")
    if raw_close.empty:
        return None, None, PriceSeriesQuality(trading_days=0, is_valid=False, stale_reason="insufficient_trading_history")

    raw_latest = raw_close.iloc[-1]
    if pd.isna(raw_latest) or not math.isfinite(float(raw_latest)):
        return None, None, PriceSeriesQuality(
            trading_days=len(raw_close),
            is_valid=False,
            stale_reason="latest_close_unavailable",
        )

    # Clean internal non-finite values
    cleaned = raw_close.dropna()
    cleaned = cleaned[np.isfinite(cleaned)]
    trading_days = len(cleaned)

    if trading_days < _PRICE_PERCENTILE_MIN_DAYS:
        return None, None, PriceSeriesQuality(
            trading_days=trading_days,
            is_valid=False,
            stale_reason="insufficient_trading_history",
        )

    current_price = float(raw_latest)
    percentile_val = float((cleaned <= current_price).mean() * 100.0)

    std_val = float(cleaned.std())
    mean_val = float(cleaned.mean())
    zscore_val = 0.0 if std_val == 0 else float((current_price - mean_val) / std_val)

    if not (math.isfinite(percentile_val) and math.isfinite(zscore_val)):
        return None, None, PriceSeriesQuality(
            trading_days=trading_days,
            is_valid=False,
            stale_reason="calculation_failed",
        )

    return round(percentile_val, 2), round(zscore_val, 2), PriceSeriesQuality(trading_days=trading_days, is_valid=True)


from decimal import Decimal, ROUND_HALF_UP
from tools.market.market_calendar import (
    get_last_completed_regular_session,
    get_us_market_session_state,
    is_us_trading_day,
    NY_TZ,
)


def get_us_market_session_info(as_of_dt: datetime, actual_ohlcv_date_str: str) -> dict:
    """คำนวณ market session status, expected latest trading session date, และ missing trading sessions ตาม exchange calendar จริง"""
    try:
        if as_of_dt.tzinfo is not None:
            ny_dt = as_of_dt.astimezone(NY_TZ)
        else:
            ny_dt = as_of_dt.replace(tzinfo=timezone.utc).astimezone(NY_TZ)
    except Exception:
        ny_dt = datetime.now(NY_TZ)

    # 1. Market session status
    raw_session_state = get_us_market_session_state(ny_dt)
    if raw_session_state == "regular_open":
        market_session_status = "open"
    elif raw_session_state in ("pre_market", "after_hours", "closed"):
        market_session_status = raw_session_state
    else:
        market_session_status = "closed"

    # 2. Expected latest completed regular trading session
    candidate = get_last_completed_regular_session(ny_dt)
    expected_latest_session_date = candidate.strftime("%Y-%m-%d")

    if not actual_ohlcv_date_str:
        return {
            "market_session_status": market_session_status,
            "data_freshness_status": "unavailable",
            "expected_latest_session_date": expected_latest_session_date,
            "actual_latest_session_date": None,
            "missing_trading_sessions": 999,
        }

    # 3. Missing trading sessions
    missing_trading_sessions = 0
    try:
        actual_d = datetime.strptime(actual_ohlcv_date_str[:10], "%Y-%m-%d").date()
        if actual_d < candidate:
            cur = actual_d + timedelta(days=1)
            while cur <= candidate:
                if is_us_trading_day(cur):
                    missing_trading_sessions += 1
                cur += timedelta(days=1)
    except Exception:
        missing_trading_sessions = 0

    if missing_trading_sessions == 0:
        data_freshness_status = "fresh"
    elif missing_trading_sessions == 1:
        data_freshness_status = "stale_one_session"
    else:
        data_freshness_status = "stale_multiple_sessions"

    return {
        "market_session_status": market_session_status,
        "data_freshness_status": data_freshness_status,
        "expected_latest_session_date": expected_latest_session_date,
        "actual_latest_session_date": actual_ohlcv_date_str[:10],
        "missing_trading_sessions": missing_trading_sessions,
    }


@traceable(run_type="tool")
def create_atomic_market_snapshot(
    provider_symbol: str,
    df_1y: Optional[pd.DataFrame],
    info: Dict[str, Any],
    force_intraday_mode: bool = False,
    market: str = "US",
    quote_price: Optional[float] = None,
    **kwargs: Any,
) -> Tuple[AtomicMarketSnapshot, List[str]]:
    """สร้าง Point-in-Time Market Snapshot พร้อม Session Calibration และ Data Quality Guard

    `quote_price` is the price of now; without it the last bar stands for it, which moves while the market is open.
    `info` gives no price: company data is kept for hours.
    """
    from decimal import Decimal, ROUND_HALF_UP
    from schemas.micro_quant_schemas import PriceSource

    flags: List[str] = []
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()

    target_eod_date = get_last_completed_regular_session(now_dt)
    target_eod_str = target_eod_date.strftime("%Y-%m-%d")

    price_source: PriceSource = "ohlcv_close"
    is_provisional = False
    volume_confirmation: Literal["confirmed", "provisional", "unavailable"] = "confirmed"

    latest_ohlcv_close: Optional[float] = None
    latest_ohlcv_date: Optional[str] = None

    if df_1y is not None and not df_1y.empty and "Close" in df_1y:
        close_series = df_1y["Close"].dropna()
        if not close_series.empty:
            if quote_price is None:
                quote_price = float(close_series.iloc[-1])
            # Map index dates
            date_map = {}
            for idx, val in close_series.items():
                d_str = idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx)[:10]
                date_map[d_str] = float(val)

            if target_eod_str in date_map:
                latest_ohlcv_close = date_map[target_eod_str]
                latest_ohlcv_date = target_eod_str
                price_source = "ohlcv_close"
            else:
                # Target EOD bar missing from vendor -> pick most recent completed date <= target_eod_str
                past_dates = sorted([d for d in date_map.keys() if d <= target_eod_str])
                if past_dates:
                    latest_ohlcv_date = past_dates[-1]
                    latest_ohlcv_close = date_map[latest_ohlcv_date]
                    price_source = "stale_eod"
                    flags.append("stale_ohlcv:target_eod_missing")
                else:
                    latest_ohlcv_close = float(close_series.iloc[-1])
                    last_idx = close_series.index[-1]
                    latest_ohlcv_date = last_idx.strftime("%Y-%m-%d") if hasattr(last_idx, "strftime") else str(last_idx)[:10]
                    price_source = "stale_eod"
                    flags.append("stale_ohlcv:target_eod_missing")

    facts = read_company_facts(info, "THB" if market == "TH" else "USD")
    shares_out = facts.whole_company_shares

    if latest_ohlcv_close is None or latest_ohlcv_close <= 0.0:
        if quote_price is not None and float(quote_price) > 0.0:
            latest_ohlcv_close = float(quote_price)
            latest_ohlcv_date = target_eod_str
            flags.append("ohlcv_unavailable_fallback:market_data")
            price_source = "verified_live_quote"
        else:
            latest_ohlcv_close = None
            latest_ohlcv_date = None
            price_source = "unavailable"

    if force_intraday_mode:
        price_source = "intraday_snapshot"
        is_provisional = True
        volume_confirmation = "unavailable"
        analysis_price = float(quote_price or latest_ohlcv_close) if (quote_price or latest_ohlcv_close) else None
        analysis_price_as_of = now_dt.strftime("%Y-%m-%d")
    elif price_source == "unavailable":
        analysis_price = None
        analysis_price_as_of = None
        is_provisional = False
        volume_confirmation = "unavailable"
    else:
        # Strict EOD Anchor
        analysis_price = latest_ohlcv_close
        analysis_price_as_of = latest_ohlcv_date
        is_provisional = False

    # Calendar session analysis
    session_info = get_us_market_session_info(now_dt, latest_ohlcv_date)
    market_session_status = session_info["market_session_status"]
    data_freshness_status = session_info["data_freshness_status"]
    expected_session_date = session_info["expected_latest_session_date"]
    actual_session_date = session_info["actual_latest_session_date"]
    missing_sessions = session_info["missing_trading_sessions"]

    if price_source == "unavailable":
        data_freshness_status = "unavailable"
        market_session_status = "unavailable"

    # Check sync & stale status
    price_sync_status: Literal["synced", "quote_ohlcv_mismatch", "stale", "unavailable"] = "synced"
    if price_source == "unavailable":
        price_sync_status = "unavailable"
    elif data_freshness_status in ("stale_one_session", "stale_multiple_sessions") or price_source == "stale_eod":
        flags.append(f"stale_ohlcv:{data_freshness_status}")
        flags.append("stale_ohlcv:market_data")
        if missing_sessions >= 1 or price_source == "stale_eod":
            price_sync_status = "stale"

    if price_sync_status != "stale" and price_sync_status != "unavailable" and quote_price is not None and latest_ohlcv_close is not None and latest_ohlcv_close > 0:
        diff_pct = abs(float(quote_price) - latest_ohlcv_close) / latest_ohlcv_close
        if diff_pct > 0.0005:  # > 0.05% difference between live quote and EOD close
            price_sync_status = "quote_ohlcv_mismatch"
            flags.append("quote_ohlcv_mismatch:market_data")
    # Decimal-exact Market Cap calculation & raw price string
    if analysis_price is not None and analysis_price > 0:
        raw_analysis_price_str = f"{analysis_price:.4f}"
        if shares_out is not None:
            price_dec = Decimal(str(analysis_price))
            mcap_dec = (price_dec * shares_out).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            market_cap = float(mcap_dec)
            market_cap_str = str(mcap_dec)
            market_cap_cents = int((mcap_dec * Decimal("100")).to_integral_value())
        else:
            if facts.market_value is not None:
                mcap_dec = facts.market_value.amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                market_cap = float(mcap_dec)
                market_cap_str = str(mcap_dec)
                market_cap_cents = int((mcap_dec * Decimal("100")).to_integral_value())
            else:
                market_cap = None
                market_cap_str = None
                market_cap_cents = None
    else:
        raw_analysis_price_str = None
        market_cap = None
        market_cap_str = None
        market_cap_cents = None

    freshness_status: Literal["fresh", "stale", "session_synced", "out_of_session", "unavailable"] = "fresh"
    if price_source == "unavailable":
        freshness_status = "unavailable"
    elif price_sync_status == "stale" or data_freshness_status in ("stale_one_session", "stale_multiple_sessions") or price_source == "stale_eod":
        freshness_status = "stale"
    elif price_sync_status == "quote_ohlcv_mismatch":
        freshness_status = "out_of_session"

    snapshot = AtomicMarketSnapshot(
        analysis_price=round(analysis_price, 4) if analysis_price is not None else None,
        analysis_price_as_of=analysis_price_as_of,
        price_source=price_source,
        latest_ohlcv_close=round(latest_ohlcv_close, 4) if latest_ohlcv_close is not None else None,
        latest_ohlcv_date=latest_ohlcv_date,
        shares_outstanding=float(shares_out) if shares_out is not None else None,
        market_cap=market_cap,
        raw_analysis_price=raw_analysis_price_str,
        raw_analysis_price_str=raw_analysis_price_str,
        market_cap_str=market_cap_str,
        market_cap_cents=market_cap_cents,
        is_provisional=is_provisional,
        volume_confirmation=volume_confirmation,
        price_sync_status=price_sync_status,
        freshness_status=freshness_status,
        market_session_status=market_session_status,
        data_freshness_status=data_freshness_status,
        expected_latest_session_date=expected_session_date,
        actual_latest_session_date=actual_session_date,
        missing_trading_sessions=missing_sessions,
        retrieved_at=now_iso,
    )
    return snapshot, flags


def compute_amihud_illiquidity_20d_with_metadata(
    df: Optional[pd.DataFrame],
    *,
    currency: Optional[str] = None,
) -> Dict[str, Any]:
    """คำนวณ Amihud Illiquidity Ratio จาก 20 วันทำการล่าสุดพร้อมข้อมูล provenance:
    (1/N) * sum(|R_t| / (Close_t * Volume_t)) * 1e6
    กรองเฉพาะแถวที่มี Close > 0, Volume > 0 และค่าทั้งหมด finite เท่านั้น"""
    resolved_currency = currency or "local"
    base_meta: Dict[str, Any] = {
        "value": None,
        "return_price_basis": "unavailable",
        "window_days": 20,
        "valid_days": 0,
        "status": "unavailable",
        "currency": resolved_currency,
    }
    if df is None or df.empty or len(df) < 5 or "Close" not in df or "Volume" not in df:
        return base_meta

    used_adj = False
    adj_col = _extract_col_series(df, "Adj Close")
    if adj_col is not None:
        adj_check = pd.to_numeric(adj_col, errors="coerce")
        if len(adj_check) == len(df) and bool(np.isfinite(adj_check).all()) and bool((adj_check > 0).all()):
            used_adj = True

    return_series = _select_return_price_series(df)
    daily_returns = return_series.pct_change()
    close_col = _extract_col_series(df, "Close")
    volume_col = _extract_col_series(df, "Volume")
    if close_col is None or volume_col is None:
        return base_meta

    sub_df = pd.DataFrame({
        "ret": pd.to_numeric(daily_returns, errors="coerce").abs(),
        "close": pd.to_numeric(close_col, errors="coerce"),
        "volume": pd.to_numeric(volume_col, errors="coerce"),
    })
    sub_df = sub_df.replace([np.inf, -np.inf], np.nan).dropna()
    sub_df = sub_df[(sub_df["close"] > 0) & (sub_df["volume"] > 0)]

    basis = "adj_close" if used_adj else "close"
    if len(sub_df) < 5:
        return {
            **base_meta,
            "return_price_basis": basis,
            "valid_days": len(sub_df),
        }

    window = sub_df.tail(20)
    valid_days = len(window)
    dollar_volume = window["close"] * window["volume"]
    impact_ratios = window["ret"] / dollar_volume
    impact_ratios = impact_ratios.replace([np.inf, -np.inf], np.nan).dropna()
    if len(impact_ratios) < 5:
        return {
            **base_meta,
            "return_price_basis": basis,
            "valid_days": len(impact_ratios),
        }

    amihud_val = float(impact_ratios.mean() * 1e6)
    if not math.isfinite(amihud_val):
        return {
            **base_meta,
            "return_price_basis": basis,
            "valid_days": len(impact_ratios),
        }

    status = "available" if len(impact_ratios) >= 20 else "partial"
    return {
        "value": round(amihud_val, 6),
        "return_price_basis": basis,
        "window_days": 20,
        "valid_days": len(impact_ratios),
        "status": status,
        "currency": resolved_currency,
    }


def compute_amihud_illiquidity_20d(df: Optional[pd.DataFrame]) -> Optional[float]:
    """คำนวณ Amihud Illiquidity Ratio จาก 20 วันทำการล่าสุด:
    (1/N) * sum(|R_t| / (Close_t * Volume_t)) * 1e6
    คืนค่า None หากข้อมูลไม่พอ, volume เป็น 0 ทั้งหมด หรือไม่มีคอลัมน์ที่จำเป็น"""
    return compute_amihud_illiquidity_20d_with_metadata(df)["value"]

