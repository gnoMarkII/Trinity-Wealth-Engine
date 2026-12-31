"""Five years of cash, year by year, and what they are worth per share today."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Dict, List, Literal, Optional, Tuple

from core.equity_analytics.cash_earnings import blend_reinvestment_rate
from core.equity_analytics.valuation_bands import SCENARIO_MARGIN_SHOCK_MAX
from schemas.micro_quant_schemas import ExplicitFCFProjection

# Gordon terminal value under the mid-year convention: discounted 4.5 years, not 5.
TV_DISCOUNT_YEARS = 4.5
TV_DISCOUNT_YEARS_DEC = Decimal("4.5")
MAX_REINVESTMENT_RATE = 0.90


def _growth_reinvestment_rate(growth: float, return_on_capital: float) -> float:
    """Reinvestment rate needed to fund growth at a given return on capital, bounded to [0, 0.90]."""
    if return_on_capital <= 0:
        return MAX_REINVESTMENT_RATE if growth > 0 else 0.0
    return max(0.0, min(MAX_REINVESTMENT_RATE, growth / return_on_capital))


def _growth_and_margin(
    t: int, revenue_growth: float, ebit_margin: float, g_terminal: float, scenario: str, target_terminal_margin: Optional[float],
    scenario_margin_shock_pts: float,
) -> Tuple[float, float]:
    """Year `t` of five: growth slows down to that of the far future, the margin drifts with the scenario."""
    # Staged Revenue Growth Fade: Y1-2 visibility -> Y3-4 fade -> Y5 convergence
    if t == 1:
        g_t = revenue_growth
    elif t == 2:
        g_t = revenue_growth
    elif t == 3:
        fade_step = (revenue_growth - g_terminal) / 3.0
        g_t = revenue_growth - fade_step
    elif t == 4:
        fade_step = (revenue_growth - g_terminal) / 3.0
        g_t = revenue_growth - (2.0 * fade_step)
    else: # t == 5
        g_t = max(g_terminal, revenue_growth - (2.5 * ((revenue_growth - g_terminal) / 3.0))) if revenue_growth > g_terminal else revenue_growth

    # Staged Margin Operating Leverage Fade (or Mid-Cycle Normalization Convergence)
    if target_terminal_margin is not None:
        weight_target = (t - 1) / 4.0
        # Target shift scales with the scenario shock (3 pts -> 2 pts, as before).
        target_shift = scenario_margin_shock_pts * 2.0 / 3.0
        if scenario == "bear":
            target_m = max(0.01, target_terminal_margin - target_shift)
        elif scenario == "bull":
            target_m = min(0.70, target_terminal_margin + target_shift)
        else:
            target_m = target_terminal_margin
        m_t = round(max(0.01, min(0.70, ((1.0 - weight_target) * ebit_margin) + (weight_target * target_m))), 4)
    elif scenario == "bear":
        # Yearly drift scales with the scenario shock (3 pts -> 50 / 60 bps a year).
        m_t = max(0.01, ebit_margin - ((t - 1) * scenario_margin_shock_pts / 6.0))
    elif scenario == "bull":
        m_t = min(0.70, ebit_margin + ((t - 1) * scenario_margin_shock_pts / 5.0))
    else:
        m_t = min(0.70, ebit_margin + ((t - 1) * 0.0025))
    return g_t, m_t


def _running_costs(t: int, revenue: float, ebit: float, scenario: str, base_rd_pct: Optional[float], base_sga_pct: Optional[float]) -> Dict[str, Optional[float]]:
    """Research, selling and gross profit of year `t`, shown beside the EBIT that they must add up to."""
    proj_rd = None
    proj_rd_pct = None
    proj_sga = None
    proj_sga_pct = None
    proj_gp = None
    proj_gp_pct = None

    if base_rd_pct is not None or base_sga_pct is not None:
        if base_rd_pct is not None:
            # R&D % of revenue economies of scale (-10 bps / year)
            fade_rd = max(0.0, base_rd_pct - ((t - 1) * 0.0010))
            proj_rd_pct = round(fade_rd * 100.0, 2)
            proj_rd = round(revenue * fade_rd, 2)

        if base_sga_pct is not None:
            # SG&A % operating leverage: bear expands (+30 bps), bull contracts (-40 bps), base contracts (-25 bps)
            if scenario == "bear":
                fade_sga = max(0.0, base_sga_pct + ((t - 1) * 0.0030))
            elif scenario == "bull":
                fade_sga = max(0.0, base_sga_pct - ((t - 1) * 0.0040))
            else:
                fade_sga = max(0.0, base_sga_pct - ((t - 1) * 0.0025))
            proj_sga_pct = round(fade_sga * 100.0, 2)
            proj_sga = round(revenue * fade_sga, 2)

        # Accounting Invariant: Gross Profit - (R&D + SG&A) == EBIT
        proj_gp = round(ebit + (proj_rd or 0.0) + (proj_sga or 0.0), 2)
        proj_gp_pct = round((proj_gp / revenue) * 100.0, 2) if revenue > 0 else None
    return {
        "projected_gross_profit": proj_gp,
        "projected_gross_margin_pct": proj_gp_pct,
        "projected_rd": proj_rd,
        "projected_rd_pct_of_rev": proj_rd_pct,
        "projected_sga": proj_sga,
        "projected_sga_pct_of_rev": proj_sga_pct,
    }


def _calculate_per_share_value(
    revenue_growth: float,
    ebit_margin: float,
    base_revenue: float,
    tax_rate: float,
    reinvestment_rate: float,
    wacc_dec: float,
    g_terminal: float,
    net_cash_debt: float,
    shares_out: float,
    exit_multiple: Optional[float] = None,
    staged_fade: bool = False,
    scenario: Literal["bear", "base", "bull"] = "base",
    base_rd_pct: Optional[float] = None,
    base_sga_pct: Optional[float] = None,
    target_terminal_margin: Optional[float] = None,
    base_da_pct: Optional[float] = None,
    base_roic: Optional[float] = None,
    anchor_reinvestment_rate: Optional[float] = None,
    scenario_margin_shock_pts: float = SCENARIO_MARGIN_SHOCK_MAX,
) -> Tuple[float, List[ExplicitFCFProjection], float, float, Optional[float]]:
    """Helper คำนวณ Intrinsic Value per share จาก Forecast 5 ปีเต็ม พร้อม Staged Fade, Reinvestment Breakdown, Functional OpEx, และ Dual TV"""
    projections: List[ExplicitFCFProjection] = []
    curr_rev = base_revenue
    prev_rev = base_revenue
    sum_pv = 0.0

    for t in range(1, 6):
        g_t, m_t = revenue_growth, ebit_margin
        if staged_fade:
            g_t, m_t = _growth_and_margin(
                t, revenue_growth, ebit_margin, g_terminal, scenario, target_terminal_margin, scenario_margin_shock_pts,
            )

        curr_rev = curr_rev * (1.0 + g_t)
        delta_rev = curr_rev - prev_rev
        prev_rev = curr_rev

        ebit = curr_rev * m_t
        nopat = ebit * (1.0 - tax_rate)

        # Reinvestment & Working Capital Breakdown (Institutional Standard)
        delta_nwc = round(max(0.0, delta_rev) * 0.02, 2)
        # Growth is not free: reinvestment rate = g / ROIC (fixed rate only when ROIC is unknown).
        rr_t = _growth_reinvestment_rate(g_t, base_roic) if base_roic else reinvestment_rate
        if anchor_reinvestment_rate is not None:
            # Year 1 reinvests what the company reinvests today (TTM, after stock compensation),
            # converging on g / ROIC by year 5; the terminal year below still pays g / RONIC.
            rr_t = float(blend_reinvestment_rate(
                Decimal(str(anchor_reinvestment_rate)), Decimal(str(rr_t)), t,
            ))
        tot_reinvest = round(nopat * rr_t, 2)
        net_capex = round(max(0.0, tot_reinvest - delta_nwc), 2)
        reinvest_currency = net_capex + delta_nwc

        effective_da_pct = base_da_pct if (base_da_pct is not None and base_da_pct > 0) else 0.04
        deprec = round(curr_rev * effective_da_pct, 2)
        capex = round(deprec + net_capex, 2)
        capex_ratio = round(capex / deprec, 2) if deprec > 0 else None
        if capex_ratio is not None:
            if capex_ratio >= 1.5:
                lifecycle_phase = "aggressive_expansion"
            elif capex_ratio >= 0.85:
                lifecycle_phase = "sustainable_maintenance"
            else:
                lifecycle_phase = "underinvestment_warning"
        else:
            lifecycle_phase = "unavailable"

        fcf = max(0.0, nopat - reinvest_currency)
        # Mid-Year Discounting Convention: (t - 0.5)
        df = (1.0 + wacc_dec) ** (-(t - 0.5))
        pv = fcf * df
        sum_pv += pv
        projections.append(
            ExplicitFCFProjection(
                year_index=t,
                projected_revenue=round(curr_rev, 2),
                projected_revenue_growth_pct=round(g_t * 100.0, 2),
                **_running_costs(t, curr_rev, ebit, scenario, base_rd_pct, base_sga_pct),
                projected_ebit=round(ebit, 2),
                projected_ebit_margin_pct=round(m_t * 100.0, 2),
                projected_nopat=round(nopat, 2),
                projected_depreciation=deprec,
                projected_capex=capex,
                projected_net_capex=net_capex,
                projected_delta_nwc=delta_nwc,
                projected_reinvestment_currency=reinvest_currency,
                projected_fcf=round(fcf, 2),
                discount_factor=round(df, 4),
                pv_fcf=round(pv, 2),
                capex_to_depreciation_ratio=capex_ratio,
                reinvestment_lifecycle_phase=lifecycle_phase,
            )
        )

    last_fcf = projections[-1].projected_fcf
    if base_roic and projections:
        # Terminal FCF = NOPAT x (1 + g) x (1 - g / RONIC); RONIC fades halfway from ROIC to WACC.
        ronic = (base_roic + wacc_dec) / 2.0
        terminal_rr = _growth_reinvestment_rate(g_terminal, ronic)
        last_fcf = max(0.0, projections[-1].projected_nopat * (1.0 - terminal_rr))
    last_ebitda = round(projections[-1].projected_ebit + projections[-1].projected_depreciation, 2) if projections else 0.0
    if wacc_dec > g_terminal and last_fcf > 0:
        tv_undisc = (last_fcf * (1.0 + g_terminal)) / (wacc_dec - g_terminal)
    else:
        tv_undisc = 0.0
    tv_pv = tv_undisc * ((1.0 + wacc_dec) ** -TV_DISCOUNT_YEARS)  # mid-year consistent
    ev = sum_pv + tv_pv
    eq_val = ev + net_cash_debt
    per_share = (eq_val / shares_out) if shares_out > 0 else 0.0

    per_share_exit = None
    if exit_multiple is not None and exit_multiple > 0:
        tv_exit_base = last_ebitda if last_ebitda > 0 else last_fcf
        if tv_exit_base > 0:
            tv_exit_undisc = tv_exit_base * exit_multiple
            tv_exit_pv = tv_exit_undisc * ((1.0 + wacc_dec) ** -5)
            ev_exit = sum_pv + tv_exit_pv + net_cash_debt
            per_share_exit = round((ev_exit / shares_out), 2) if shares_out > 0 else 0.0

    return per_share, projections, sum_pv, tv_pv, per_share_exit


@dataclass(frozen=True)
class Projection:
    """All that stays the same when growth, margin or scenario change."""

    base_revenue: float
    tax_rate: float
    reinvestment_rate: float
    wacc_dec: float
    g_terminal: float
    net_cash_debt: float
    shares_out: float
    exit_multiple: float
    base_rd_pct: Optional[float]
    base_sga_pct: Optional[float]
    base_da_pct: Optional[float]
    base_roic: Optional[float]
    anchor_reinvestment_rate: Optional[float]
    target_terminal_margin: Optional[float]

    def run(self, growth: float, margin: float, **other: Any) -> Tuple[float, List[ExplicitFCFProjection], float, float, Optional[float]]:
        """Value per share, the years, their value today, that of the time after them, value per share by exit multiple."""
        return _calculate_per_share_value(revenue_growth=growth, ebit_margin=margin, staged_fade=True, **{**vars(self), **other})

    def per_share(self, growth: float, margin: float, **other: Any) -> float:
        return self.run(growth, margin, **other)[0]
