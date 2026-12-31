"""The company today: its margin, what it puts back into the business, and where in its cycle it stands."""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from decimal import Decimal
from typing import List, Literal, Optional, Tuple

from core.equity_analytics.cash_earnings import actual_reinvestment_rate
from schemas.micro_quant_schemas import HistoricalFinancialItem
from tools.market.reverse_dcf.inputs import ValueInputs


@dataclass(frozen=True)
class BaseYear:
    """Fractions, except where a name says percent."""

    net_cash: float  # less than zero: debt
    margin: float  # the one projected: reported EBIT with the amortisation of what was bought
    amortization_pct: float
    reinvestment_rate: float  # used only when the return on capital is unknown
    return_on_capital: Optional[float]
    reinvested_today: Optional[float]
    flags: Tuple[str, ...]


@dataclass(frozen=True)
class CyclePlace:
    archetype: str
    rationale: str
    mid_cycle_margin_pct: Optional[float]
    is_normalized: bool
    margin_in_year_five: Optional[float]  # None: the margin is not pulled anywhere
    return_on_capital: Optional[float]
    flags: Tuple[str, ...]


@dataclass(frozen=True)
class CostShares:
    """Shares of revenue in the latest year of accounts."""

    research: Optional[float] = None
    selling: Optional[float] = None
    depreciation: Optional[float] = None


def find_base_year(given: ValueInputs) -> BaseYear:
    flags: List[str] = []
    minority_claim = given.minority_interest if (given.minority_interest and given.minority_interest > 0) else 0.0
    if minority_claim > 0:
        flags.append("minority_interest_deducted:dcf")
    # Operating margin for the projection: EBITA (reported EBIT plus acquired-intangible
    # amortisation, which no capex replaces); the reported EBIT margin is still what is displayed.
    addback_pct = _positive(given.acquired_amortization_pct) or 0.0
    if addback_pct > 0:
        flags.append("ebita_margin_basis:dcf")
    margin = max(0.01, min(0.70, (given.base_ebit_margin_pct + addback_pct) / 100.0))
    return_on_capital = _positive(given.base_roic_pct)
    if return_on_capital is None:
        flags.append("reinvestment_fixed_fallback:dcf")
    reinvested_today = _reinvested_today(given, margin)
    if reinvested_today is not None:
        flags.append("reinvestment_cash_anchored:dcf")
    return BaseYear(
        net_cash=given.cash_and_equivalents - given.total_debt - minority_claim,
        margin=margin,
        amortization_pct=addback_pct,
        reinvestment_rate=max(0.0, min(0.40, given.reinvestment_rate_pct / 100.0)),
        return_on_capital=min(1.0, return_on_capital / 100.0) if return_on_capital is not None else None,
        reinvested_today=reinvested_today,
        flags=tuple(flags),
    )


def _positive(figure: Optional[float]) -> Optional[float]:
    return figure if figure is not None and math.isfinite(figure) and figure > 0 else None


def _reinvested_today(given: ValueInputs, margin: float) -> Optional[float]:
    """What the company really reinvests: 1 - FCF after stock compensation / NOPAT on the same EBITA
    basis. It anchors year 1; without TTM FCF, g / ROIC alone applies."""
    if given.ttm_fcf_after_sbc is None or not math.isfinite(given.ttm_fcf_after_sbc):
        return None
    nopat = Decimal(str(given.base_revenue)) * Decimal(str(margin)) * (Decimal("1") - Decimal(str(given.tax_rate)))
    rate = actual_reinvestment_rate(nopat, Decimal(str(given.ttm_fcf_after_sbc)))
    return float(rate) if rate is not None else None


def cost_shares(history: Optional[List[HistoricalFinancialItem]]) -> CostShares:
    latest = history[-1] if history else None
    if latest is None or not latest.revenue or latest.revenue <= 0:
        return CostShares()
    research, selling, depreciation = latest.research_and_development, latest.selling_general_admin, getattr(latest, "depreciation", None)
    return CostShares(
        research=research / latest.revenue if research is not None else None,
        selling=selling / latest.revenue if selling is not None else None,
        depreciation=(
            max(0.02, min(0.25, abs(depreciation) / latest.revenue))
            if depreciation is not None and abs(depreciation) > 0 else None
        ),
    )


def place_in_cycle(given: ValueInputs, base: BaseYear, cost_of_capital: float) -> CyclePlace:
    flags: List[str] = []
    archetype, mid_cycle_margin_pct, is_normalized, rationale = classify_company_archetype_and_normalization(
        sector=given.sector,
        base_ebit_margin_pct=given.base_ebit_margin_pct,
        forecast_revenue_growth_pct=given.forecast_revenue_growth_pct,
        historical_financials=given.historical_financials,
        roe_pct=given.roe_pct,
        cycle_margin_pct=given.cycle_margin_pct,
    )
    return_on_capital = base.return_on_capital
    if archetype == "turnaround" and return_on_capital is not None and return_on_capital < cost_of_capital:
        # A trough-year ROIC (INTC 0.8 %) makes g / ROIC reinvest ~90 % of NOPAT forever. A
        # recovery is valued at least as value-neutral growth: reinvestment priced at WACC.
        return_on_capital = cost_of_capital
        flags.append("turnaround_roic_floored_at_wacc:dcf")
    margin_in_year_five = None
    if is_normalized and mid_cycle_margin_pct is not None:
        is_peak = given.base_ebit_margin_pct > mid_cycle_margin_pct
        flags.append("cyclical_peak_margin_normalized:dcf" if is_peak else "cyclical_trough_margin_normalized:dcf")
        margin_in_year_five = min(0.70, (mid_cycle_margin_pct + base.amortization_pct) / 100.0)
    return CyclePlace(
        archetype, rationale, mid_cycle_margin_pct, is_normalized, margin_in_year_five, return_on_capital, tuple(flags),
    )


def classify_company_archetype_and_normalization(
    sector: Optional[str],
    base_ebit_margin_pct: Optional[float],
    forecast_revenue_growth_pct: Optional[float],
    historical_financials: Optional[List[HistoricalFinancialItem]],
    roe_pct: Optional[float] = None,
    cycle_margin_pct: Optional[float] = None,
) -> Tuple[Literal["high_growth_tech", "mature_cash_cow", "cyclical", "turnaround", "general"], Optional[float], bool, str]:
    """จำแนก Company Archetype และคำนวณ Mid-Cycle Normalized Operating Margin ตามหลักเกณฑ์สถาบัน

    Returns:
        (company_archetype, normalized_mid_cycle_margin_pct, is_mid_cycle_normalized, rationale)
    """
    hist_items = historical_financials or []
    hist_margins = [h.ebit_margin_pct for h in hist_items if h.ebit_margin_pct is not None]
    hist_growths = [h.revenue_growth_pct for h in hist_items if h.revenue_growth_pct is not None]
    sec_lower = (sector or "").strip().lower()

    tech_keywords = ("tech", "software", "information technology", "cloud", "saas", "internet", "semiconductor", "cyber")
    is_tech_sector = any(k in sec_lower for k in tech_keywords)

    # 1. Cyclicality Test (Energy, Materials, Chemicals, Mining, Commodities, Shipping, Auto, Steel)
    cyclical_keywords = (
        "material", "energy", "mining", "chemical", "oil", "gas",
        "shipping", "steel", "auto", "cyclical", "commodity", "construction",
        "basic materials", "metals"
    )
    is_cyclical_sector = any(k in sec_lower for k in cyclical_keywords)
    margin_spread = (max(hist_margins) - min(hist_margins)) if len(hist_margins) >= 2 else 0.0
    # Volatility means the margin went both ways: a steady expansion (NFLX, LLY) is operating
    # leverage, not a cycle, and must not be pulled back to its historical median.
    has_margin_reversal = any(
        later < earlier - 1.0 for earlier, later in zip(hist_margins, hist_margins[1:])
    )
    has_high_margin_volatility = margin_spread >= 8.0 and has_margin_reversal

    if is_cyclical_sector or (has_high_margin_volatility and not is_tech_sector and len(hist_margins) >= 3):
        archetype = "cyclical"
        if len(hist_margins) >= 2:
            mid_cycle_margin = round(float(statistics.median(hist_margins)), 2)
        elif base_ebit_margin_pct is not None:
            mid_cycle_margin = round(base_ebit_margin_pct, 2)
        else:
            mid_cycle_margin = 15.0

        diff = (base_ebit_margin_pct - mid_cycle_margin) if base_ebit_margin_pct is not None else 0.0
        if abs(diff) >= 3.0:
            is_normalized = True
            if diff > 0:
                rationale = (
                    f"Cyclical profile (Sector: '{sector or 'N/A'}', Spread: {margin_spread:.1f}%). "
                    f"Current LTM margin ({base_ebit_margin_pct:.1f}%) is at cyclical peak vs mid-cycle median ({mid_cycle_margin:.1f}%). "
                    f"Projections normalize to mid-cycle."
                )
            else:
                rationale = (
                    f"Cyclical profile (Sector: '{sector or 'N/A'}', Spread: {margin_spread:.1f}%). "
                    f"Current LTM margin ({base_ebit_margin_pct:.1f}%) is at cyclical trough vs mid-cycle median ({mid_cycle_margin:.1f}%). "
                    f"Projections normalize to mid-cycle."
                )
        else:
            is_normalized = False
            rationale = (
                f"Cyclical profile (Sector: '{sector or 'N/A'}'). "
                f"Current margin ({base_ebit_margin_pct:.1f}%) is aligned with mid-cycle median ({mid_cycle_margin:.1f}%)."
            )
        return archetype, mid_cycle_margin, is_normalized, rationale

    # The peak of a cycle that has ended in a loss before (core/equity_analytics/cycle.py), in whatever sector
    if cycle_margin_pct is not None and base_ebit_margin_pct is not None:
        return "cyclical", round(cycle_margin_pct, 2), True, (
            f"Operating margin fell from a profit to a loss by 30 points or more within a year before. "
            f"Current margin ({base_ebit_margin_pct:.1f}%) is far above the median of the years ({cycle_margin_pct:.1f}%). "
            f"Projections normalize to the median."
        )

    # 2. Turnaround Test
    is_turnaround = (
        (base_ebit_margin_pct is not None and base_ebit_margin_pct < 3.0)
        or any(m < 0.0 for m in hist_margins)
        or any(g is not None and g < -15.0 for g in hist_growths)
    )
    if is_turnaround:
        return (
            "turnaround",
            None,
            False,
            "Depressed current margins (<3.0%) or historical operating losses indicate restructuring/recovery phase."
        )

    # 3. High-Growth Test: growth itself decides; a tech sector or R&D budget alone does not
    # (ROP, AAPL, ADBE grow at high single digits).
    avg_hist_growth = (sum(hist_growths) / len(hist_growths)) if hist_growths else 0.0
    has_high_growth = (forecast_revenue_growth_pct is not None and forecast_revenue_growth_pct >= 15.0) or avg_hist_growth >= 15.0

    if has_high_growth and (base_ebit_margin_pct is not None and base_ebit_margin_pct >= 3.0):
        growth_show = forecast_revenue_growth_pct if forecast_revenue_growth_pct is not None else avg_hist_growth
        return (
            "high_growth_tech",
            None,
            False,
            f"Rapid top-line expansion (Growth: {growth_show:.1f}%) indicates a high-growth archetype with operating leverage."
        )

    # 4. Mature Cash Cow Test
    growth_val = forecast_revenue_growth_pct if forecast_revenue_growth_pct is not None else avg_hist_growth
    # Mature franchises can shrink slightly in a year (KO consensus -0.7 %) without being turnarounds.
    if -3.0 <= growth_val <= 8.0 and (base_ebit_margin_pct is not None and base_ebit_margin_pct >= 12.0):
        return (
            "mature_cash_cow",
            None,
            False,
            f"Moderate revenue expansion ({growth_val:.1f}%) with robust operating margins ({base_ebit_margin_pct:.1f}%) and cash flow visibility."
        )

    # 5. General Corporate Profile
    return (
        "general",
        None,
        False,
        "Balanced corporate profile with steady historical financial metrics."
    )
