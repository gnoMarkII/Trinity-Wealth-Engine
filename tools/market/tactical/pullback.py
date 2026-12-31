"""Buying a dip towards the support."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from tools.market.tactical.levels import Levels, reward_to_risk


@dataclass(frozen=True)
class Pullback:
    zone_min: float
    zone_max: float
    stop: float
    target: float
    is_in_zone: bool
    status: str
    reward_to_risk: Optional[float]  # at the price of today
    reward_to_risk_at_zone_max: Optional[float]
    reward_to_risk_at_zone_min: Optional[float]


def plan_pullback(levels: Levels) -> Pullback:
    price, support, daily_range = levels.price, levels.support, levels.daily_range
    zone_min = round(max(0.1, support - (0.5 * daily_range)), 2)
    zone_max = round(support + (1.0 * daily_range), 2)
    stop = round(max(0.01, support - (0.75 * daily_range)), 2)
    target = round(levels.resistance, 2)
    is_in_zone = zone_min <= price <= zone_max

    ratio = None
    if price <= stop:
        status = "below_stop"
    elif price >= target:
        status = "at_or_above_target"
    elif is_in_zone:
        status, ratio = "in_buy_zone", reward_to_risk(price, stop, target)
    elif zone_max < price < target:
        status, ratio = "between_zone_and_target", reward_to_risk(price, stop, target)
    else:
        status = "unavailable"
    return Pullback(
        zone_min, zone_max, stop, target, is_in_zone, status, ratio,
        reward_to_risk_at_zone_max=reward_to_risk(zone_max, stop, target),
        reward_to_risk_at_zone_min=reward_to_risk(zone_min, stop, target),
    )
