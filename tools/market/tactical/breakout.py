"""Buying when the price leaves the resistance behind."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from tools.market.tactical.levels import Levels, reward_to_risk
from tools.market.tactical.volume import Volume


@dataclass(frozen=True)
class Breakout:
    trigger: float
    target: float
    stop: float
    max_price: float  # above it the move is already too far
    planned_reward_to_risk: Optional[float]
    reward_to_risk: Optional[float]  # at the price of today
    status: str
    is_confirmed_by_volume: Optional[bool]


def plan_breakout(levels: Levels, volume: Volume) -> Breakout:
    resistance, daily_range = levels.resistance, levels.daily_range
    trigger = round(resistance + (0.1 * daily_range), 2)
    target = round(resistance + (2.3 * daily_range), 2)
    stop = round(resistance - (1.0 * daily_range), 2)
    max_price = round(trigger + (0.5 * daily_range), 2)
    planned = round((target - trigger) / (trigger - stop), 2) if (trigger > stop) else None
    status, ratio, confirmed = _today(levels.price, trigger, target, stop, max_price, volume)
    return Breakout(trigger, target, stop, max_price, planned, ratio, status, confirmed)


def _today(
    price: float, trigger: float, target: float, stop: float, max_price: float, volume: Volume,
) -> Tuple[str, Optional[float], Optional[bool]]:
    if price < trigger:
        return "pre_trigger", None, False
    if trigger <= price <= max_price:
        confirmed, ratio = volume.is_confirmed(), reward_to_risk(price, stop, target)
        if ratio is None:
            return "expired", None, confirmed
        # Volume confirmation: if volume data is available, require confirmation; otherwise rely on R:R
        return "eligible" if ratio >= 1.50 and confirmed is not False else "chased", ratio, confirmed
    if price > max_price and price < target:
        return "chased", round((target - price) / (price - stop), 2), False
    return "expired", None, False
