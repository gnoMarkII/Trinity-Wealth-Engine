"""Bad, middle and good years ahead, and the target price that follows from the middle ones."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from core.equity_analytics.valuation_bands import scenario_margin_shock
from schemas.micro_quant_schemas import ExplicitFCFProjection
from tools.market.reverse_dcf.base_year import BaseYear, CyclePlace, cost_shares
from tools.market.reverse_dcf.inputs import ValueInputs
from tools.market.reverse_dcf.projection import Projection
from tools.market.reverse_dcf.rates import Rates

GROWTH_WITHOUT_A_FORECAST = 0.08
MARGIN_OF_SAFETY_PCT = 15.0


@dataclass(frozen=True)
class Scenarios:
    """Values per share today."""

    bear: float
    base: float
    bull: float
    by_exit_multiple: Optional[float]
    at_peak_margin: Optional[float]  # if the margin did not go back to the middle of the cycle
    years: Dict[str, List[ExplicitFCFProjection]]
    years_worth_today: float
    later_worth_today: float


@dataclass(frozen=True)
class Target:
    """In 12 months, after the dividend."""

    price: float
    by_exit_multiple: Optional[float]
    upside_pct: float
    safe_entry_today: Optional[float]
    safe_price: Optional[float]
    margin_of_safety_pct: Optional[float]
    is_in_buy_zone: bool
    pullback_needed_pct: Optional[float]
    flags: Tuple[str, ...]


def expected_growth(given: ValueInputs) -> float:
    growth = given.forecast_revenue_growth_pct
    return growth / 100.0 if growth is not None else GROWTH_WITHOUT_A_FORECAST


def projection_of(given: ValueInputs, rates: Rates, base: BaseYear, place: CyclePlace) -> Projection:
    shares = cost_shares(given.historical_financials)
    return Projection(
        base_revenue=given.base_revenue,
        tax_rate=given.tax_rate,
        reinvestment_rate=base.reinvestment_rate,
        wacc_dec=rates.cost_of_capital_used,
        g_terminal=rates.terminal_growth,
        net_cash_debt=base.net_cash,
        shares_out=given.shares_outstanding,
        exit_multiple=_exit_multiple(given.sector),
        base_rd_pct=shares.research,
        base_sga_pct=shares.selling,
        base_da_pct=shares.depreciation,
        base_roic=place.return_on_capital,
        anchor_reinvestment_rate=base.reinvested_today,
        target_terminal_margin=place.margin_in_year_five,
    )


def _exit_multiple(sector: Optional[str]) -> float:
    sec = (sector or "").lower()
    if any(k in sec for k in ["tech", "software", "information technology", "cloud", "security", "saas"]):
        return 25.0
    if any(k in sec for k in ["health", "consumer", "pharma"]):
        return 18.0
    if any(k in sec for k in ["industr", "material", "energy", "utilit"]):
        return 12.0
    return 20.0


def run_scenarios(projection: Projection, growth: float, margin: float, *, show_peak: bool) -> Scenarios:
    """`show_peak`: also value the company with the margin of today, so that the reader sees how much rests on it."""
    value, years, years_worth, later_worth, by_exit = projection.run(growth, margin)
    shock = scenario_margin_shock(margin)
    bear, bear_years, *_ = projection.run(
        max(-0.10, growth - 0.04), max(0.01, margin - shock), scenario="bear", scenario_margin_shock_pts=shock,
    )
    bull, bull_years, *_ = projection.run(
        growth + 0.04, min(0.70, margin + shock), scenario="bull", scenario_margin_shock_pts=shock,
    )
    return Scenarios(
        bear=bear,
        base=value,
        bull=bull,
        by_exit_multiple=by_exit,
        at_peak_margin=projection.per_share(growth, margin, target_terminal_margin=None) if show_peak else None,
        years={"bear": bear_years, "base": years, "bull": bull_years},
        years_worth_today=years_worth,
        later_worth_today=later_worth,
    )


def in_a_year(value: float, cost_of_equity: float, dividend: float) -> float:
    return max(0.0, round((value * (1.0 + cost_of_equity)) - dividend, 2))


def find_target(value: float, by_exit_multiple: Optional[float], price: float, cost_of_equity: float, dividend: float) -> Target:
    target = in_a_year(value, cost_of_equity, dividend)
    left_over = 1.0 - (MARGIN_OF_SAFETY_PCT / 100.0)
    # MoS prices derive from the reported (rounded) intrinsic value so they reconcile for readers.
    entry = round(round(value, 2) * left_over, 2) if value > 0 else None
    in_buy_zone = bool((entry is not None) and (price <= entry))
    return Target(
        price=target,
        by_exit_multiple=in_a_year(by_exit_multiple, cost_of_equity, dividend) if by_exit_multiple is not None else None,
        upside_pct=round(((target - price) / price) * 100.0, 1),
        safe_entry_today=entry,
        safe_price=round(target * left_over, 2) if target > 0 else None,
        margin_of_safety_pct=round(((value - price) / value) * 100.0, 1) if value > 0 else None,
        is_in_buy_zone=in_buy_zone,
        pullback_needed_pct=round(((price - entry) / price) * 100.0, 1) if (entry and price > entry) else None,
        flags=("in_margin_of_safety_buy_zone:dcf",) if in_buy_zone else (),
    )
