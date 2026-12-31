"""What the target price becomes when an assumption moves: three grids of five by five."""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from typing import Callable, List, Literal, Tuple

from schemas.micro_quant_schemas import (
    MacroSensitivityCell,
    MacroSensitivityMatrix,
    OperatingSensitivityCell,
    OperatingSensitivityMatrix,
    SensitivityCell,
    SensitivityMatrix,
    SensitivityMatrixSet,
    SensitivitySummary,
)
from tools.market.reverse_dcf.base_year import BaseYear
from tools.market.reverse_dcf.projection import Projection
from tools.market.reverse_dcf.rates import Rates
from tools.market.reverse_dcf.scenarios import in_a_year


def move_the_assumptions(
    projection: Projection, rates: Rates, base: BaseYear, growth: float, price: float, dividend: float, tax_rate: float,
) -> Tuple[SensitivityMatrixSet, SensitivitySummary]:
    cost_of_equity = rates.cost_of_equity / 100.0
    capital, terminal, addback_pct = rates.cost_of_capital_used, rates.terminal_growth, base.amortization_pct

    def by_rates(w_d: float, g_d: float) -> float:
        if w_d <= (g_d + 0.005):
            return 0.0
        return in_a_year(projection.per_share(growth, base.margin, wacc_dec=w_d, g_terminal=g_d), cost_of_equity, dividend)

    def by_business(g_d: float, m_d: float) -> float:
        # The matrix axis is the reported EBIT margin; the projection runs on EBITA.
        if m_d <= 0.0:
            return 0.0
        return in_a_year(projection.per_share(g_d, min(0.70, m_d + addback_pct / 100.0)), cost_of_equity, dividend)

    def by_economy(w_d: float) -> float:
        if w_d <= (terminal + 0.005):
            return 0.0
        return in_a_year(projection.per_share(growth, base.margin, wacc_dec=w_d), cost_of_equity + (w_d - capital), dividend)

    valuation, summary = generate_dcf_sensitivity_matrix(
        base_wacc_pct=round(capital * 100.0, 2),
        base_g_pct=round(terminal * 100.0, 2),
        current_price=price,
        rf_pct=rates.risk_free,
        calc_target_price_fn=by_rates,
    )
    operating = generate_operating_sensitivity_matrix(
        base_growth_pct=round(growth * 100.0, 2),
        base_margin_pct=round(base.margin * 100.0 - addback_pct, 2),
        current_price=price,
        calc_target_price_fn=by_business,
    )
    macro = generate_macro_sensitivity_matrix(
        base_beta=rates.beta,  # same beta the WACC uses
        base_rf_pct=round(rates.risk_free, 2),
        erp_pct=round(rates.risk_premium, 2),
        current_price=price,
        terminal_growth_pct=round(terminal * 100.0, 2),
        calc_target_price_from_wacc_fn=by_economy,
        equity_weight=rates.equity_weight,
        debt_weight=rates.debt_weight,
        after_tax_kd_pct=round(rates.cost_of_debt * (1.0 - tax_rate), 2),
    )
    _add_what_matters_most(summary, operating, macro)
    return SensitivityMatrixSet(valuation=valuation, operating=operating, macro=macro), summary


def _add_what_matters_most(
    summary: SensitivitySummary, operating: OperatingSensitivityMatrix, macro: MacroSensitivityMatrix,
) -> None:
    """Growth or margin, and what a higher interest rate takes away. The middle cell of a grid is the base case."""
    base_tp = operating.grid[2][2].target_price
    step_g = operating.growth_values[3] - operating.growth_values[2]
    step_m = operating.margin_values[3] - operating.margin_values[2]
    delta_g = round((operating.grid[3][2].target_price - base_tp) / step_g, 2) if step_g > 0 else 0.0
    delta_m = round((operating.grid[2][3].target_price - base_tp) / step_m, 2) if step_m > 0 else 0.0
    summary.growth_delta_per_1pct = delta_g
    summary.margin_delta_per_1pct = delta_m
    if abs(delta_m) > abs(delta_g) * 1.2:
        summary.primary_operating_driver = "operating_leverage"
    elif abs(delta_g) > abs(delta_m) * 1.2:
        summary.primary_operating_driver = "revenue_growth"
    else:
        summary.primary_operating_driver = "balanced"

    base_macro_tp = macro.grid[2][2].target_price
    summary.macro_yield_shock_50bps_delta = round(macro.grid[2][3].target_price - base_macro_tp, 2)
    summary.macro_yield_shock_100bps_delta = round(macro.grid[2][4].target_price - base_macro_tp, 2)


def generate_dcf_sensitivity_matrix(
    base_wacc_pct: float,
    base_g_pct: float,
    current_price: float,
    rf_pct: float,
    calc_target_price_fn: Callable[[float, float], float],
) -> Tuple[SensitivityMatrix, SensitivitySummary]:
    """Generates a 5x5 sensitivity matrix around base WACC and terminal growth rate g.
    - WACC Axis: base_wacc - 1.0%, base_wacc - 0.5%, base_wacc, base_wacc + 0.5%, base_wacc + 1.0%
    - Growth Axis: base_g - 0.6%, base_g - 0.3%, base_g, base_g + 0.3%, base_g + 0.6%
    Guarantees g < min(WACC) - 0.5% and g <= min(2.5%, rf) for every cell to prevent singularity.
    """
    # 1. Determine WACC steps (5 steps symmetric around base_wacc_pct)
    q1 = Decimal("0.1")
    q2 = Decimal("0.01")
    d_zero = Decimal("0")
    d_hundred = Decimal("100")
    base_wacc_d = Decimal(str(base_wacc_pct))
    base_g_d = Decimal(str(base_g_pct))
    cur_price_d = Decimal(str(current_price))
    w_step = Decimal("0.50")
    w_steps_d = [max(Decimal("3.5"), base_wacc_d + (Decimal(i) * w_step)).quantize(q2, rounding=ROUND_HALF_UP) for i in range(-2, 3)]
    w_steps = [float(x) for x in w_steps_d]

    # 2. Determine Terminal Growth steps (5 steps symmetric around base_g_pct)
    g_step = Decimal("0.30")
    g_steps_d = [max(Decimal("0.5"), base_g_d + (Decimal(j) * g_step)).quantize(q2, rounding=ROUND_HALF_UP) for j in range(-2, 3)]
    g_steps = [float(x) for x in g_steps_d]

    grid: List[List[SensitivityCell]] = []
    all_prices: List[float] = []
    all_upsides: List[float] = []

    for w_idx, w_d_pct in enumerate(w_steps_d):
        row: List[SensitivityCell] = []
        w_dec = w_d_pct / d_hundred
        for g_idx, g_d_pct in enumerate(g_steps_d):
            g_dec = g_d_pct / d_hundred
            if w_dec <= (g_dec + Decimal("0.005")):
                tp_d = d_zero
            else:
                try:
                    tp_raw = calc_target_price_fn(float(w_dec), float(g_dec))
                    tp_d = Decimal(str(tp_raw)).quantize(q2, rounding=ROUND_HALF_UP)
                except Exception:
                    tp_d = d_zero

            upside_d = (
                ((tp_d - cur_price_d) / cur_price_d * d_hundred).quantize(q1, rounding=ROUND_HALF_UP)
                if cur_price_d > d_zero
                else d_zero
            )
            if tp_d <= d_zero:
                verdict: Literal["undervalued", "fairly_valued", "overvalued", "unavailable"] = "unavailable"
            elif upside_d > Decimal("15.0"):
                verdict = "undervalued"
            elif upside_d < Decimal("-15.0"):
                verdict = "overvalued"
            else:
                verdict = "fairly_valued"

            is_base = (w_idx == 2 and g_idx == 2) or (
                abs(w_d_pct - base_wacc_d) < Decimal("0.01") and abs(g_d_pct - base_g_d) < Decimal("0.01")
            )
            tp = float(tp_d)
            upside = float(upside_d)
            all_prices.append(tp)
            all_upsides.append(upside)

            row.append(
                SensitivityCell(
                    wacc_pct=float(w_d_pct),
                    terminal_growth_pct=float(g_d_pct),
                    target_price=tp,
                    upside_pct=upside,
                    verdict=verdict,
                    is_base=is_base,
                )
            )
        grid.append(row)

    valid_prices = [p for p in all_prices if p > 0]
    min_tp = min(valid_prices) if valid_prices else 0.0
    max_tp = max(valid_prices) if valid_prices else 0.0
    min_up = min(all_upsides) if all_upsides else 0.0
    max_up = max(all_upsides) if all_upsides else 0.0

    summary = SensitivitySummary(
        min_target_price=min_tp,
        max_target_price=max_tp,
        min_upside_pct=min_up,
        max_upside_pct=max_up,
        wacc_spread_pct=[w_steps[0], w_steps[-1]],
        growth_spread_pct=[g_steps[0], g_steps[-1]],
    )
    matrix = SensitivityMatrix(
        wacc_values=w_steps,
        terminal_growth_values=g_steps,
        grid=grid,
        current_price=current_price,
    )
    return matrix, summary


def generate_operating_sensitivity_matrix(
    base_growth_pct: float,
    base_margin_pct: float,
    current_price: float,
    calc_target_price_fn: Callable[[float, float], float],
) -> OperatingSensitivityMatrix:
    """Generates 5x5 Operating Sensitivity Matrix: Revenue Growth % vs EBIT Margin %

    Axes are symmetric around the base case assumptions.
    Center cell (row 2, col 2) is the base case anchor.
    """
    g_step = 2.0
    m_step = 2.0
    growth_steps = [round(base_growth_pct + (i * g_step), 2) for i in range(-2, 3)]
    margin_steps = [round(max(1.0, base_margin_pct + (j * m_step)), 2) for j in range(-2, 3)]

    grid: List[List[OperatingSensitivityCell]] = []
    for g_val in growth_steps:
        row: List[OperatingSensitivityCell] = []
        g_dec = g_val / 100.0
        for m_val in margin_steps:
            m_dec = m_val / 100.0
            if m_dec <= 0.0:
                tp = 0.0
                verdict: Literal["undervalued", "fairly_valued", "overvalued", "unavailable"] = "unavailable"
            else:
                try:
                    tp = round(calc_target_price_fn(g_dec, m_dec), 2)
                except Exception:
                    tp = 0.0
                upside = round(((tp - current_price) / current_price * 100.0), 1) if current_price > 0 else 0.0
                if tp <= 0:
                    verdict = "unavailable"
                elif upside > 15.0:
                    verdict = "undervalued"
                elif upside < -15.0:
                    verdict = "overvalued"
                else:
                    verdict = "fairly_valued"

            is_base = (abs(g_val - base_growth_pct) < 0.01 and abs(m_val - base_margin_pct) < 0.01)
            row.append(
                OperatingSensitivityCell(
                    revenue_growth_pct=g_val,
                    ebit_margin_pct=m_val,
                    target_price=tp,
                    upside_pct=round(((tp - current_price) / current_price * 100.0), 1) if current_price > 0 else 0.0,
                    verdict=verdict,
                    is_base=is_base,
                )
            )
        grid.append(row)

    return OperatingSensitivityMatrix(
        growth_values=growth_steps,
        margin_values=margin_steps,
        grid=grid,
        current_price=current_price,
    )


def generate_macro_sensitivity_matrix(
    base_beta: float,
    base_rf_pct: float,
    erp_pct: float,
    current_price: float,
    terminal_growth_pct: float,
    calc_target_price_from_wacc_fn: Callable[[float], float],
    equity_weight: float = 0.85,
    debt_weight: float = 0.15,
    after_tax_kd_pct: float = 3.5,
) -> MacroSensitivityMatrix:
    """Generates 5x5 Macro Shock Sensitivity Matrix: Beta vs 10Y Treasury Yield %

    Includes Singularity Guard: If effective WACC <= terminal_growth + 0.50%,
    cell is safely guarded with target_price=0.0 and verdict='unavailable'.
    """
    beta_steps = [round(max(0.1, base_beta + (i * 0.15)), 2) for i in range(-2, 3)]
    yield_steps = [round(max(0.5, base_rf_pct + (j * 0.50)), 2) for j in range(-2, 3)]

    grid: List[List[MacroSensitivityCell]] = []
    for b_val in beta_steps:
        row: List[MacroSensitivityCell] = []
        for y_val in yield_steps:
            # CAPM Ke
            ke_pct = y_val + (b_val * erp_pct)
            # Effective WACC
            wacc_pct = (ke_pct * equity_weight) + (after_tax_kd_pct * debt_weight)
            wacc_dec = round(wacc_pct, 2) / 100.0  # value at the reported precision, like the other grids
            g_dec = terminal_growth_pct / 100.0

            # Singularity Guard: WACC must exceed g by at least 0.50%
            if wacc_dec <= (g_dec + 0.005):
                tp = 0.0
                verdict: Literal["undervalued", "fairly_valued", "overvalued", "unavailable"] = "unavailable"
            else:
                try:
                    tp = round(calc_target_price_from_wacc_fn(wacc_dec), 2)
                except Exception:
                    tp = 0.0
                upside = round(((tp - current_price) / current_price * 100.0), 1) if current_price > 0 else 0.0
                if tp <= 0:
                    verdict = "unavailable"
                elif upside > 15.0:
                    verdict = "undervalued"
                elif upside < -15.0:
                    verdict = "overvalued"
                else:
                    verdict = "fairly_valued"

            is_base = (abs(b_val - base_beta) < 0.01 and abs(y_val - base_rf_pct) < 0.01)
            row.append(
                MacroSensitivityCell(
                    beta=b_val,
                    risk_free_rate_pct=y_val,
                    effective_wacc_pct=round(wacc_pct, 2),
                    target_price=tp,
                    upside_pct=round(((tp - current_price) / current_price * 100.0), 1) if current_price > 0 else 0.0,
                    verdict=verdict,
                    is_base=is_base,
                )
            )
        grid.append(row)

    return MacroSensitivityMatrix(
        beta_values=beta_steps,
        yield_values=yield_steps,
        grid=grid,
        current_price=current_price,
    )
