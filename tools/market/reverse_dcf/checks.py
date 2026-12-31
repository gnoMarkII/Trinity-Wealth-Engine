"""Does the value lean too much on the far future or on a high price at the end?"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple

from schemas.micro_quant_schemas import ValuationSanityAudit
from tools.market.reverse_dcf.projection import TV_DISCOUNT_YEARS
from tools.market.reverse_dcf.rates import Rates
from tools.market.reverse_dcf.scenarios import Scenarios


@dataclass(frozen=True)
class FarFuture:
    """The time after the five years, and the price at the end that it stands for."""

    value_then: float
    ebitda: float
    multiple_of_ebitda: Optional[float]
    multiple_of_cash: Optional[float]
    value_by_exit_multiple: Optional[float]
    growth_in_exit_multiple_pct: Optional[float]
    audit: ValuationSanityAudit
    flags: Tuple[str, ...]


def check_the_far_future(scenarios: Scenarios, rates: Rates, exit_multiple: float, sector: Optional[str]) -> FarFuture:
    last_year, capital = scenarios.years["base"][-1], rates.cost_of_capital_used
    cash = last_year.projected_fcf
    ebitda = round((last_year.projected_ebit + last_year.projected_depreciation), 2)
    value_then = round(scenarios.later_worth_today * ((1.0 + capital) ** TV_DISCOUNT_YEARS), 2)
    audit, flags = audit_valuation_sanity(
        sum_pv_fcf=scenarios.years_worth_today,
        tv_pv=scenarios.later_worth_today,
        tv_undisc=value_then,
        last_fcf=cash,
        wacc_pct=round(rates.cost_of_capital, 2),
        terminal_growth_pct=round(rates.terminal_growth * 100.0, 2),
        risk_free_rate_pct=rates.risk_free,
        sector=sector,
        last_ebitda=ebitda,
        capex_to_deprec_ratio=last_year.capex_to_depreciation_ratio,
    )
    sold_on = ebitda if ebitda > 0 else cash
    by_multiple = round(sold_on * exit_multiple, 2) if sold_on > 0 else None
    growth = None
    if by_multiple is not None and (by_multiple + cash) > 0:
        growth = round(((by_multiple * capital - cash) / (by_multiple + cash)) * 100.0, 2)
    return FarFuture(
        value_then=value_then,
        ebitda=ebitda,
        multiple_of_ebitda=round((value_then / ebitda), 1) if ebitda > 0 else None,
        multiple_of_cash=round((value_then / cash), 1) if cash > 0 else None,
        value_by_exit_multiple=by_multiple,
        growth_in_exit_multiple_pct=growth,
        audit=audit,
        flags=tuple(flags),
    )


def audit_valuation_sanity(
    sum_pv_fcf: float,
    tv_pv: float,
    tv_undisc: float,
    last_fcf: float,
    wacc_pct: float,
    terminal_growth_pct: float,
    risk_free_rate_pct: float,
    sector: Optional[str] = None,
    last_ebitda: Optional[float] = None,
    capex_to_deprec_ratio: Optional[float] = None,
) -> Tuple[ValuationSanityAudit, List[str]]:
    """Audits DCF valuation assumptions against institutional Wall Street standards:
    - Terminal Value % of Enterprise Value (40-75% healthy, >85% speculative)
    - Implied Exit EV/FCF multiple vs sector baseline
    - Terminal growth rate relative to risk-free rate cap
    """
    flags: List[str] = []
    warnings: List[str] = []

    ev = sum_pv_fcf + tv_pv
    tv_pct_of_ev = round((tv_pv / ev * 100.0), 1) if ev > 0 else 0.0

    implied_exit_fcf = round((tv_undisc / last_fcf), 1) if last_fcf > 0 else 0.0
    implied_exit_ebitda = round((tv_undisc / last_ebitda), 1) if (last_ebitda and last_ebitda > 0) else None

    # Benchmark sector multiple
    sec = (sector or "").lower()
    if any(k in sec for k in ["tech", "software", "information technology", "cloud", "security", "saas"]):
        benchmark_mult = 22.0
    elif any(k in sec for k in ["health", "consumer", "pharma"]):
        benchmark_mult = 16.0
    elif any(k in sec for k in ["industr", "material", "energy", "utilit"]):
        benchmark_mult = 12.0
    else:
        benchmark_mult = 18.0

    is_terminal_dependent = False
    if tv_pct_of_ev > 85.0:
        is_terminal_dependent = True
        reliability_tier: Literal["high", "moderate", "terminal_dependent", "unavailable"] = "terminal_dependent"
        flags.append("high_terminal_value_dependency:dcf")
        warnings.append(f"Terminal Value คิดเป็น {tv_pct_of_ev}% ของ Enterprise Value (พึ่งพากระแสเงินสดระยะยาวเกิน 85%)")
    elif tv_pct_of_ev > 75.0:
        reliability_tier = "moderate"
        warnings.append(f"Terminal Value คิดเป็น {tv_pct_of_ev}% ของ Enterprise Value (พึ่งพาระดับปานกลาง)")
    elif tv_pct_of_ev < 35.0:
        reliability_tier = "moderate"
        warnings.append(f"Terminal Value คิดเป็น {tv_pct_of_ev}% ของ Enterprise Value (สัดส่วนต่ำกว่าปกติ)")
    else:
        reliability_tier = "high"

    if implied_exit_fcf > (benchmark_mult * 1.5):
        flags.append("aggressive_implied_exit_multiple:dcf")
        warnings.append(f"Implied Exit Multiple ({implied_exit_fcf}x) สูงกว่าค่าเฉลี่ยอุตสาหกรรม ({benchmark_mult}x) เกิน 50%")

    if implied_exit_ebitda is not None:
        if implied_exit_ebitda > 25.0:
            flags.append("extreme_terminal_exit_ebitda:dcf")
            warnings.append(f"Implied Exit EV/EBITDA ({implied_exit_ebitda:.1f}x) สูงเกิน 25.0x บ่งชี้ว่า Terminal Value พึ่งพาสมมติฐานการขายกิจการที่แพงเกินจริง")
        elif implied_exit_ebitda < 4.0 and implied_exit_ebitda > 0:
            flags.append("depressed_terminal_exit_ebitda:dcf")
            warnings.append(f"Implied Exit EV/EBITDA ({implied_exit_ebitda:.1f}x) ต่ำกว่า 4.0x ซึ่งต่ำกว่าค่าเฉลี่ยวัฏจักรธุรกิจ")

    if capex_to_deprec_ratio is not None:
        if capex_to_deprec_ratio < 0.85:
            flags.append("capex_underinvestment_risk:dcf")
            warnings.append(f"CapEx / D&A Ratio ({capex_to_deprec_ratio:.2f}x) ต่ำกว่า 0.85x — ความเสี่ยงชะลอการลงทุนบำรุงรักษา FCF อาจดูสูงชั่วคราว")
        elif capex_to_deprec_ratio >= 1.5:
            warnings.append(f"CapEx / D&A Ratio ({capex_to_deprec_ratio:.2f}x) อยู่ในเกณฑ์เร่งขยายกำลังการผลิต (Aggressive Expansion Phase)")

    is_growth_capped = terminal_growth_pct >= risk_free_rate_pct
    if is_growth_capped:
        warnings.append(f"Terminal Growth ถูกตรึงไว้ที่ {terminal_growth_pct:.2f}% เพื่อไม่ให้เกิน Risk-Free Rate")

    # Score (0 - 100)
    score = 100
    if tv_pct_of_ev > 85.0:
        score -= 30
    elif tv_pct_of_ev > 75.0:
        score -= 15
    if implied_exit_fcf > (benchmark_mult * 1.5):
        score -= 20
    if implied_exit_ebitda is not None and implied_exit_ebitda > 25.0:
        score -= 15
    if (wacc_pct - terminal_growth_pct) < 1.0:
        score -= 15
    score = max(20, min(100, score))

    audit = ValuationSanityAudit(
        terminal_value_pct_of_ev=tv_pct_of_ev,
        implied_exit_fcf_multiple=implied_exit_fcf,
        implied_exit_ebitda_multiple=implied_exit_ebitda,
        benchmark_sector_multiple=benchmark_mult,
        model_reliability_tier=reliability_tier,
        reliability_score=score,
        is_terminal_dependent=is_terminal_dependent,
        is_growth_capped=is_growth_capped,
        sanity_warnings=warnings,
    )
    return audit, flags
