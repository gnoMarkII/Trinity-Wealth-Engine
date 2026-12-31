"""Averages, the daily range, the stage of the trend, support and resistance."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass(frozen=True)
class Levels:
    price: float
    average_50: Optional[float]
    average_200: Optional[float]
    daily_range: float  # Wilder ATR of 14 days
    stage: str
    support: float
    resistance: float


def reward_to_risk(price: float, stop: float, target: float) -> Optional[float]:
    return round((target - price) / (price - stop), 2) if target > price and price > stop else None


def _average(close: pd.Series, days: int) -> Optional[float]:
    return float(close.rolling(days).mean().iloc[-1]) if len(close) >= days else None


def _daily_range(high: pd.Series, low: pd.Series, close: pd.Series, price: float) -> float:
    before = close.shift(1)
    true_range = pd.concat([high - low, (high - before).abs(), (low - before).abs()], axis=1).max(axis=1)
    averaged = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()  # Wilder ATR
    return float(averaged.iloc[-1]) if len(averaged.dropna()) > 0 else max(0.5, price * 0.02)


def _stage(price: float, average_50: Optional[float], average_200: Optional[float]) -> str:
    if average_50 is None:
        return "UNKNOWN"
    if average_200 is None:
        return "STAGE_2_MARKUP" if price > average_50 else "STAGE_4_MARKDOWN"
    if price > average_50 and average_50 > average_200:
        return "STAGE_2_MARKUP"
    if price < average_50 and average_50 < average_200:
        return "STAGE_4_MARKDOWN"
    if price < average_50 and average_50 > average_200:
        return "STAGE_3_DISTRIBUTION"
    return "STAGE_1_BASE"


def _support(lows: pd.Series, price: float, averages: tuple[Optional[float], ...], daily_range: float) -> float:
    below = lows[lows < price * 0.99]
    if not below.empty:
        return float(below.quantile(0.60))
    for average in averages:
        if average is not None and average < price:
            return average
    return float(lows.quantile(0.20)) if not lows.empty else price - (1.5 * daily_range)


def _resistance(highs: pd.Series, price: float, averages: tuple[Optional[float], ...], daily_range: float) -> float:
    above = highs[highs > price * 1.01]
    if not above.empty:
        return float(above.quantile(0.40))
    for average in averages:
        if average is not None and average > price:
            return average
    return float(highs.quantile(0.85)) if not highs.empty else price + (2.5 * daily_range)


def read_levels(prices: pd.DataFrame, current_price: Optional[float]) -> Levels:
    close, high, low = prices["Close"].dropna(), prices["High"].dropna(), prices["Low"].dropna()
    price = float(current_price) if current_price and current_price > 0 else float(close.iloc[-1])
    averages = _average(close, 50), _average(close, 200)
    daily_range = _daily_range(high, low, close, price)
    support = _support(low.tail(60), price, averages, daily_range)
    resistance = _resistance(high.tail(60), price, averages, daily_range)
    if resistance <= support:
        resistance = support + (1.5 * daily_range)
    return Levels(price, *averages, daily_range, _stage(price, *averages), support, resistance)
