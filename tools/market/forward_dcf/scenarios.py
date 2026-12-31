"""The value of a share in bad, middle and good times."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Callable, Dict, Optional, Tuple

from schemas.micro_quant_schemas import DCFScenario
from tools.market.forward_dcf.growth import FirstYearGrowth, _faded_growth_index
from tools.market.forward_dcf.per_share import ONE, ZERO, OneShare
from tools.market.forward_dcf.rates import HUNDRED, CostOfCapital
from tools.market.reverse_dcf.projection import TV_DISCOUNT_YEARS_DEC

MILLION = Decimal("1000000")
TENTH = Decimal("0.1")
CENT = Decimal("0.01")


@dataclass(frozen=True)
class Value:
    """Per share."""

    cash_flows_today: Decimal  # the five years, at what they are worth today
    last_cash_flow: Decimal
    last_ebitda: Optional[Decimal]
    far_future: Decimal
    far_future_today: Decimal
    target: Decimal


def value_at(share: OneShare, year1_growth: Decimal, wacc: Decimal, terminal_growth: Decimal) -> Value:
    """``wacc`` has to be above ``terminal_growth``."""
    # Mid-Year Discounting Convention: (t - 0.5)
    index = _faded_growth_index(year1_growth, terminal_growth)
    cash_flows_today = sum(
        (
            (share.cash_flow * index[t - 1]) / ((ONE + wacc) ** (Decimal(t) - Decimal("0.5")))
            for t in range(1, 6)
        ),
        ZERO,
    )
    last_cash_flow = share.cash_flow * index[-1]
    far_future = (last_cash_flow * (ONE + terminal_growth)) / (wacc - terminal_growth)
    # Mid-year convention: the Gordon TV values flows that, like the explicit ones, arrive mid-year,
    # so it is discounted 4.5 years (an exit-multiple sale price would be discounted 5).
    far_future_today = far_future / ((ONE + wacc) ** TV_DISCOUNT_YEARS_DEC)
    return Value(
        cash_flows_today=cash_flows_today,
        last_cash_flow=last_cash_flow,
        last_ebitda=share.ebitda * index[-1] if share.ebitda is not None else None,
        far_future=far_future,
        far_future_today=far_future_today,
        target=cash_flows_today + far_future_today + share.net_cash,
    )


def _rounded(value: Decimal, step: Decimal) -> float:
    return float(value.quantize(step, rounding=ROUND_HALF_UP))


def _scenario(share: OneShare, value: Value) -> DCFScenario:
    target = max(ZERO, value.target.quantize(CENT, rounding=ROUND_HALF_UP))
    gain, ebitda = target - share.price, value.last_ebitda
    return DCFScenario(
        target_price=float(target),
        upside_pct=_rounded(gain / share.price * HUNDRED, TENTH),
        margin_of_safety_pct=_rounded(gain / target * HUNDRED, TENTH) if target > ZERO else 0.0,
        implied_exit_ebitda_multiple=_rounded(value.far_future / ebitda, TENTH) if (ebitda is not None and ebitda > ZERO) else None,
        terminal_ebitda=_rounded((ebitda * share.shares) / MILLION, CENT) if (ebitda is not None and share.shares > ZERO) else None,
    )


def run_forward_scenarios(share: OneShare, growth: FirstYearGrowth, capital: CostOfCapital) -> Tuple[Dict[str, DCFScenario], Value]:
    """Good, middle and bad times, and the middle one in full."""
    values = {
        name: value_at(share, Decimal(str(year1)), capital.wacc, capital.terminal_growth)
        for name, year1 in (("bull", growth.bull), ("base", growth.base), ("bear", growth.bear))
    }
    return {name: _scenario(share, value) for name, value in values.items()}, values["base"]


def target_by_rates(share: OneShare, base_growth: float) -> Callable[[float, float], float]:
    """For the grid that moves the cost of capital and the growth of the far future; it skips costs below the growth."""
    def target(wacc: float, terminal_growth: float) -> float:
        value = value_at(share, Decimal(str(base_growth)), Decimal(str(wacc)), Decimal(str(terminal_growth)))
        return float(max(ZERO, value.target))
    return target
