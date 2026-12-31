"""DCF / Multi-Valuation Fair Value Engine — Real WACC, CAPM, and Single Source Macro Observables.

Baseline Source Citations (For Fallbacks):
1. Thai 10Y Bond Yield: ~2.75% (Bank of Thailand / ThaiBMA Q2 2026 Baseline)
2. Thailand Country Risk Premium (CRP): 2.07% (Damodaran country table, Jan 2026, Moody's Baa1)
"""
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from typing import Optional, Dict, List, Tuple, Literal
import math

from langsmith import traceable

from core.logger import get_logger
from schemas.macro_schemas import MarketObservable
from schemas.micro_quant_schemas import (
    DCFResult,
    DCFScenario,
    HistoricalFinancialItem,
    ReverseDCFResult,
)
from core.equity_analytics.valuation_bands import upside_verdict
from core.equity_analytics.bank_value import Lender
from core.equity_analytics.country_risk import THAILAND
from tools.macro.valuation import _find_dgs10_in_observables, VALUATION_RICH_ERP_THRESHOLD
from tools.market.reverse_dcf.base_year import find_base_year, place_in_cycle
from tools.market.reverse_dcf.checks import audit_valuation_sanity, check_the_far_future
from tools.market.reverse_dcf.guards import not_valued_on_cash, rates_make_no_sense
from tools.market.reverse_dcf.implied import what_the_price_asks_for
from tools.market.reverse_dcf.inputs import ValueInputs
from tools.market.reverse_dcf.other_values import is_dcf_excluded_sector
from tools.market.reverse_dcf.projection import TV_DISCOUNT_YEARS_DEC
from tools.market.reverse_dcf.rates import (
    _erp_lineage_flags,
    _extract_obs_erp,
    _th_risk_free_observable,
    calculate_synthetic_credit_rating,
    cost_of_equity_beta,
    find_rates,
    marginal_cost_of_debt,
)
from tools.market.reverse_dcf.result import value_result
from tools.market.reverse_dcf.scenarios import expected_growth, find_target, projection_of, run_scenarios
from tools.market.reverse_dcf.sensitivity import generate_dcf_sensitivity_matrix, move_the_assumptions
# Not used here: others ask this module for them.
from tools.market.reverse_dcf.base_year import classify_company_archetype_and_normalization  # noqa: F401
from tools.market.reverse_dcf.other_values import compute_sector_alternative_valuation  # noqa: F401
from tools.market.reverse_dcf.projection import (  # noqa: F401
    TV_DISCOUNT_YEARS,
    _calculate_per_share_value,
    _growth_reinvestment_rate,
)
from tools.market.reverse_dcf.rates import blume_adjusted_beta, capm_erp_pct  # noqa: F401

log = get_logger(__name__)


def _fed_model_gap_pct(macro_registry: Dict[str, MarketObservable]) -> Optional[float]:
    """Fed-model yield gap (1/Forward P/E − 10Y), used only as a market-richness signal."""
    obs = macro_registry.get("obs_erp_gspc")
    if not obs or not getattr(obs, "is_valid", True):
        return None
    try:
        val = float(obs.value)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def validate_macro_observables_freshness(
    macro_registry: Dict[str, MarketObservable],
    as_of_dt: Optional[datetime] = None,
) -> Tuple[bool, List[str]]:
    """Validates macro observable publication dates against trading calendars and source cadences."""
    now_dt = as_of_dt or datetime.now(timezone.utc)
    invalidation_flags: List[str] = []

    # 1. US 10Y Treasury (SIFMA calendar: 5 publication days max, published_at <= as_of)
    # Check all candidate 10Y observables and take the freshest (newest by date)
    dgs10_candidates = [
        obs for obs in macro_registry.values()
        if obs and getattr(obs, "is_valid", True) and (
            "10y" in obs.observable_id.lower() or "dgs10" in obs.observable_id.lower()
            or "10y" in obs.indicator.lower() or "dgs10" in obs.indicator.lower()
        ) and not (
            "spread" in obs.indicator.lower() or "breakeven" in obs.indicator.lower()
            or "t10y2y" in obs.observable_id.lower() or "t10yie" in obs.observable_id.lower()
            or "dfii10" in obs.observable_id.lower()
        )
    ]
    if dgs10_candidates:
        def _get_obs_date(obs: MarketObservable) -> datetime.date:
            d_str = getattr(obs, "observed_at", None) or getattr(obs, "as_of_date", None)
            if d_str:
                try:
                    return datetime.strptime(d_str[:10], "%Y-%m-%d").date()
                except Exception:
                    pass
            return datetime(2000, 1, 1).date()

        dgs10_candidates.sort(key=_get_obs_date, reverse=True)
        dgs10_obs = dgs10_candidates[0]
        pub_d = _get_obs_date(dgs10_obs)
        if pub_d > now_dt.date():
            invalidation_flags.append("macro_publication_future_leak:us_10y")
        elif (now_dt.date() - pub_d).days > 7:  # > 5 trading days
            invalidation_flags.append("macro_stale_publication:us_10y")

    # 2. ERP Cadence check
    erp_obs = next((obs for obs in macro_registry.values() if obs and "erp" in obs.observable_id.lower()), None)
    if erp_obs and getattr(erp_obs, "is_valid", True):
        pub_date_str = getattr(erp_obs, "observed_at", None) or getattr(erp_obs, "as_of_date", None)
        cadence = (erp_obs.metadata.get("publication_cadence") if (hasattr(erp_obs, "metadata") and erp_obs.metadata) else None) or getattr(erp_obs, "publication_cadence", "monthly")
        cadence = str(cadence).lower()
        max_days = 35 if cadence == "monthly" else (105 if cadence == "quarterly" else 380)
        if pub_date_str:
            try:
                pub_d = datetime.strptime(pub_date_str[:10], "%Y-%m-%d").date()
                if (now_dt.date() - pub_d).days > max_days:
                    invalidation_flags.append("macro_stale_publication:erp")
            except Exception:
                pass

    is_fresh = len(invalidation_flags) == 0
    return is_fresh, invalidation_flags


MAX_YEAR1_GROWTH = 0.20


def _faded_growth_index(year1_growth: Decimal, terminal_growth: Decimal) -> List[Decimal]:
    """Cumulative growth index for years 1..5: years 1-2 at the year-1 rate, then a linear fade
    so that year 5 grows at the terminal rate (no 5-year plateau at a near-term rate)."""
    step = (year1_growth - terminal_growth) / Decimal("3")
    rates = [
        year1_growth,
        year1_growth,
        year1_growth - step,
        year1_growth - (Decimal("2") * step),
        terminal_growth,
    ]
    index: List[Decimal] = []
    level = Decimal("1")
    for r in rates:
        level = level * (Decimal("1") + r)
        index.append(level)
    return index


@traceable(run_type="parser")
def compute_dcf_valuation(
    ticker: str,
    market: str,
    current_price: float,
    beta: Optional[float],
    fcf_per_share: float,
    market_cap: float,
    total_debt: float,
    interest_expense: Optional[float],
    tax_rate: float,
    fcf_cagr_3y: Optional[float],
    macro_registry: Dict[str, MarketObservable],
    forward_eps: Optional[float] = None,
    trailing_eps: Optional[float] = None,
    is_us_domestic: bool = True,
    cash_and_equivalents: float = 0.0,
    ebit: Optional[float] = None,
    consensus_revenue_growth_pct: Optional[float] = None,
    cost_of_equity_beta_override: Optional[float] = None,
    minority_interest: float = 0.0,
    sector: Optional[str] = None,
    depreciation: Optional[float] = None,
    interest_period_ebit: Optional[float] = None,
) -> Tuple[Optional[DCFResult], List[str]]:
    """คำนวณ DCF Multi-Scenario (Bull/Base/Bear) ด้วย Real WACC, Observable Refs, และ Tax Policy Guards"""
    flags: List[str] = []
    observable_refs: List[str] = []

    # 1. Guards: excluded sector, negative FCF or missing beta
    if is_dcf_excluded_sector(sector, ticker):
        flags.append("sector_excluded_from_dcf:dcf")
        return None, flags

    if fcf_per_share <= 0:
        flags.append("negative_fcf_dcf_unavailable:dcf")
        return None, flags

    if beta is None and cost_of_equity_beta_override is None:
        flags.append("beta_unavailable_dcf_unavailable:dcf")
        return None, flags

    if current_price <= 0:
        return None, flags

    # Macro Freshness Guard
    is_fresh, freshness_flags = validate_macro_observables_freshness(macro_registry)
    if not is_fresh:
        flags.extend(freshness_flags)

    # 2. Dynamic Observable Refs Resolution & Market CAPM
    if market == "TH":
        th_rf_obs = _th_risk_free_observable(macro_registry)
        if th_rf_obs and getattr(th_rf_obs, "is_valid", True):
            try:
                risk_free_rate = float(th_rf_obs.value)
                observable_refs.append(th_rf_obs.observable_id)
            except ValueError:
                risk_free_rate = 2.75
                flags.append("hardcoded_th_risk_free:dcf")
        else:
            risk_free_rate = 2.75  # Primary Operational Path
            flags.append("hardcoded_th_risk_free:dcf")

        th_crp_obs = macro_registry.get("obs_th_crp")
        if th_crp_obs and getattr(th_crp_obs, "is_valid", True):
            try:
                crp = float(th_crp_obs.value)
                observable_refs.append(th_crp_obs.observable_id)
            except ValueError:
                crp = float(THAILAND.risk_premium_pct)
                flags.append("hardcoded_country_risk_premium:dcf")
        else:
            crp = float(THAILAND.risk_premium_pct)
            flags.append("hardcoded_country_risk_premium:dcf")

        us_erp, erp_id = _extract_obs_erp(macro_registry)
        if erp_id:
            observable_refs.append(erp_id)
        erp_pct = us_erp + crp
    else:
        # US Market: Use shared _find_dgs10_in_observables with exclusions
        dgs10_val, dgs10_id = _find_dgs10_in_observables(list(macro_registry.values()))
        if dgs10_val is not None:
            risk_free_rate = dgs10_val
            if dgs10_id:
                observable_refs.append(dgs10_id)
        else:
            risk_free_rate = 4.25
            flags.append("hardcoded_us_risk_free:dcf")

        us_erp, erp_id = _extract_obs_erp(macro_registry)
        if erp_id:
            observable_refs.append(erp_id)
        erp_pct = us_erp

    flags.extend(_erp_lineage_flags(erp_id, macro_registry))
    # Market richness comes from the Fed-model gap, not from the CAPM premium.
    fed_gap = _fed_model_gap_pct(macro_registry)
    if fed_gap is not None and fed_gap < (VALUATION_RICH_ERP_THRESHOLD * 100.0):
        flags.append("rich_market_valuation_low_erp:dcf")

    # Upfront Domain Validation for Decimal fractions
    rf_dec = Decimal(str(risk_free_rate)) / Decimal("100")
    erp_dec = Decimal(str(erp_pct)) / Decimal("100")
    
    # Tax Policy application: normalize statutory 21% fallback only for US domestic
    if tax_rate is None or tax_rate <= 0:
        if market == "US" and is_us_domestic:
            tax_rate_dec = Decimal("0.21")
            flags.append("tax_policy:US_FEDERAL_STATUTORY_21PCT")
        else:
            tax_rate_dec = Decimal("0.20")
    else:
        tax_rate_dec = Decimal(str(tax_rate)) if tax_rate <= 1.0 else (Decimal(str(tax_rate)) / Decimal("100"))
    
    beta_dec, beta_flags = cost_of_equity_beta(beta, cost_of_equity_beta_override)
    flags.extend(beta_flags)

    domain_errors: List[str] = []
    if not (Decimal("0.0") <= rf_dec <= Decimal("0.20")):
        domain_errors.append("rate_out_of_domain:rf")
    if not (Decimal("-0.10") <= erp_dec <= Decimal("0.20")):
        domain_errors.append("rate_out_of_domain:erp")
    if not (Decimal("0.0") <= tax_rate_dec <= Decimal("0.60")):
        domain_errors.append("rate_out_of_domain:tax_rate")

    if domain_errors:
        flags.extend(["invalid_rate_scale:dcf"] + domain_errors)
        return DCFResult(
            wacc_pct=None,
            cost_of_equity_pct=None,
            cost_of_debt_pct=None,
            risk_free_rate_pct=float(rf_dec * 100),
            erp_pct=float(erp_dec * 100),
            observable_refs=observable_refs,
            scenarios={},
            valuation_verdict="unavailable",
            is_actionable=False,
            actionability_reason=domain_errors[0],
            invalidation_reasons=["invalid_rate_scale:dcf"] + domain_errors,
        ), flags

    # 3. Cost of Equity (Ke) & Cost of Debt (Kd) in Decimal fractions
    ke_dec = rf_dec + (beta_dec * erp_dec)
    ke = float(ke_dec * 100)

    # Damodaran Synthetic Rating & Cost of Debt Benchmark
    approx_ebit = (fcf_per_share * (market_cap / current_price)) if (current_price > 0 and fcf_per_share > 0) else None
    effective_ebit = next((e for e in (interest_period_ebit, ebit, approx_ebit) if e is not None), None)
    synth_rating, icr_ratio, credit_spread_bps, benchmark_kd = calculate_synthetic_credit_rating(
        ebit=effective_ebit,
        interest_expense=interest_expense,
        total_debt=total_debt,
        risk_free_rate_pct=risk_free_rate,
    )

    if total_debt > 0 and interest_expense is not None and interest_expense != 0:
        raw_kd = (abs(interest_expense) / total_debt) * 100.0
        kd, kd_floored = marginal_cost_of_debt(raw_kd, benchmark_kd)
        if not (2.0 <= raw_kd <= 15.0):
            flags.append("kd_clamped:dcf")
        elif kd_floored:
            flags.append("kd_floored_to_marginal:dcf")
    else:
        kd = benchmark_kd

    kd_dec = Decimal(str(kd)) / Decimal("100")

    # 4. Capital Structure Weighting (Real WACC)
    v = market_cap + total_debt if (market_cap is not None and market_cap > 0) else total_debt
    e_weight_dec = Decimal(str(market_cap / v)) if (market_cap and v > 0) else Decimal("1.0")
    d_weight_dec = Decimal(str(total_debt / v)) if (total_debt and v > 0) else Decimal("0.0")

    wacc_dec = (e_weight_dec * ke_dec) + (d_weight_dec * kd_dec * (Decimal("1.0") - tax_rate_dec))
    wacc_pct = round(float(wacc_dec * 100), 2)
    # Discount at the reported (2 dp) WACC so scenarios and sensitivity grids reconcile exactly.
    wacc_dec = Decimal(str(wacc_pct)) / Decimal("100")

    # 5. Projection & Gordon Growth Model
    g_terminal_dec = min(Decimal("0.025"), rf_dec)
    g_terminal = float(g_terminal_dec)

    # Invalidation checking (Multi-Reason)
    invalidation_reasons: List[str] = []
    if erp_dec <= Decimal("0.0"):
        invalidation_reasons.append("erp_non_positive")
    if wacc_dec <= (g_terminal_dec + Decimal("0.005")):
        invalidation_reasons.append("wacc_terminal_spread_insufficient")
    if ke_dec < rf_dec:
        invalidation_reasons.append("cost_of_equity_below_risk_free")
    if not is_fresh:
        invalidation_reasons.append("macro_inputs_stale_or_misaligned")

    if wacc_dec <= g_terminal_dec:
        flags.append("wacc_below_terminal_growth:dcf")

    if invalidation_reasons:
        for r in invalidation_reasons:
            flags.append(f"invalidation:{r}")
        return DCFResult(
            wacc_pct=wacc_pct,
            cost_of_equity_pct=round(ke, 2),
            cost_of_debt_pct=round(kd, 2),
            risk_free_rate_pct=risk_free_rate,
            erp_pct=erp_pct,
            observable_refs=observable_refs,
            scenarios={},  # UNIVERSAL TARGET SUPPRESSION: No distorted targets when invalid
            valuation_verdict="unavailable",
            is_actionable=False,
            actionability_reason=invalidation_reasons[0],
            invalidation_reasons=invalidation_reasons,
        ), flags

    # 5.1 Base (year-1) Growth Rate. Analyst revenue consensus first: a forward/trailing EPS
    # ratio explodes whenever trailing EPS is depressed by one-offs.
    if consensus_revenue_growth_pct is not None and math.isfinite(consensus_revenue_growth_pct):
        base_g = max(-0.10, min(MAX_YEAR1_GROWTH, consensus_revenue_growth_pct / 100.0))
        flags.append("revenue_consensus_base_growth:dcf")
    elif (
        forward_eps is not None and trailing_eps is not None
        and trailing_eps != 0
        and abs(trailing_eps) > 0.01
    ):
        yoy_eps_growth = (forward_eps - trailing_eps) / abs(trailing_eps)
        base_g = max(-0.10, min(MAX_YEAR1_GROWTH, yoy_eps_growth))
        flags.append("eps_proxy_base_growth:dcf")
    else:
        base_g = 0.05
        flags.append("generic_base_growth_assumption:dcf")

    # 5.2 Bull Growth Rate (guaranteed > base_g)
    fcf_cagr_cand = (fcf_cagr_3y / 100.0) if (fcf_cagr_3y is not None and fcf_cagr_3y > 0) else None
    if fcf_cagr_cand is not None:
        bull_g = max(base_g + 0.03, min(MAX_YEAR1_GROWTH + 0.05, max(base_g * 1.25, fcf_cagr_cand)))
    else:
        bull_g = max(base_g + 0.03, base_g * 1.25 if base_g > 0 else base_g + 0.05)

    # 5.3 Bear Growth Rate (guaranteed < base_g)
    if base_g > 0:
        bear_g = max(-0.15, min(base_g - 0.03, base_g * 0.50))
    else:
        bear_g = max(-0.25, base_g - 0.05)

    # Explicit runtime guard to guarantee growth ordering
    if not (bear_g <= base_g <= bull_g):
        bear_g = min(bear_g, base_g - 0.02)
        bull_g = max(bull_g, base_g + 0.02)

    # Net cash per share adjustment for Equity Value (Cash - Debt) — Deterministic Decimal math
    d_zero = Decimal("0")
    d_one = Decimal("1")
    d_hundred = Decimal("100")
    d_million = Decimal("1000000")
    q1 = Decimal("0.1")
    q2 = Decimal("0.01")

    cur_price_dec = Decimal(str(current_price))
    mcap_dec = Decimal(str(market_cap))
    cash_dec = Decimal(str(cash_and_equivalents))
    debt_dec = Decimal(str(total_debt))
    fcf_ps_dec = Decimal(str(fcf_per_share))

    shares_out_dec = (mcap_dec / cur_price_dec) if (cur_price_dec > d_zero and mcap_dec > d_zero) else d_zero
    # Consolidated FCF includes the minority holders' share of subsidiaries: their claim is
    # deducted in the bridge like debt (book value; Damodaran's fallback when no market value).
    minority_dec = Decimal(str(minority_interest)) if (minority_interest and minority_interest > 0) else d_zero
    if minority_dec > d_zero:
        flags.append("minority_interest_deducted:dcf")
    net_cash_ps_dec = d_zero
    if shares_out_dec > d_zero and (cash_dec > d_zero or debt_dec > d_zero or minority_dec > d_zero):
        net_cash_ps_dec = (cash_dec - debt_dec - minority_dec) / shares_out_dec

    # Reported FCF is levered (after interest). Discounting at WACC and then subtracting debt
    # counts the debt twice, so add back after-tax interest to get FCFF before the bridge.
    if debt_dec > d_zero and shares_out_dec > d_zero:
        if interest_expense is not None and math.isfinite(interest_expense) and interest_expense != 0:
            after_tax_interest_ps = (
                Decimal(str(abs(interest_expense))) * (d_one - tax_rate_dec)
            ) / shares_out_dec
            fcf_ps_dec = fcf_ps_dec + after_tax_interest_ps
        else:
            flags.append("fcff_interest_unavailable:dcf")

    scenarios: Dict[str, DCFScenario] = {}
    # EBITDA from the statements (EBIT + D&A of the same period). Without both, exit multiples are
    # not reported rather than derived from FCF with an invented gross-up.
    ebitda_ps_dec: Optional[Decimal] = None
    if (
        ebit is not None and depreciation is not None and math.isfinite(ebit) and math.isfinite(depreciation)
        and shares_out_dec > d_zero and (ebit + abs(depreciation)) > 0
    ):
        ebitda_ps_dec = (Decimal(str(ebit)) + Decimal(str(abs(depreciation)))) / shares_out_dec
    else:
        flags.append("exit_multiple_unavailable:dcf")

    base_pv_fcf_dec = d_zero
    base_fcf_5_dec = d_zero
    base_ebitda_5_dec: Optional[Decimal] = None
    base_tv_undisc_dec = d_zero
    base_tv_pv_dec = d_zero
    base_tp_dec: Optional[Decimal] = None

    bull_g_dec = Decimal(str(bull_g))
    base_g_dec = Decimal(str(base_g))
    bear_g_dec = Decimal(str(bear_g))

    for key, g_dec in [("bull", bull_g_dec), ("base", base_g_dec), ("bear", bear_g_dec)]:
        # Mid-Year Discounting Convention: (t - 0.5)
        growth_index = _faded_growth_index(g_dec, g_terminal_dec)
        pv_fcf_dec = sum(
            (
                (fcf_ps_dec * growth_index[t - 1]) / ((d_one + wacc_dec) ** (Decimal(t) - Decimal("0.5")))
                for t in range(1, 6)
            ),
            d_zero,
        )
        fcf_5_dec = fcf_ps_dec * growth_index[-1]
        ebitda_5_dec = ebitda_ps_dec * growth_index[-1] if ebitda_ps_dec is not None else None

        if wacc_dec > g_terminal_dec:
            terminal_val_dec = (fcf_5_dec * (d_one + g_terminal_dec)) / (wacc_dec - g_terminal_dec)
        else:
            terminal_val_dec = d_zero

        # Mid-year convention: the Gordon TV values flows that, like the explicit ones, arrive mid-year,
        # so it is discounted 4.5 years (an exit-multiple sale price would be discounted 5).
        pv_terminal_dec = terminal_val_dec / ((d_one + wacc_dec) ** TV_DISCOUNT_YEARS_DEC)
        raw_tp_dec = pv_fcf_dec + pv_terminal_dec + net_cash_ps_dec
        target_price_dec = max(d_zero, raw_tp_dec.quantize(q2, rounding=ROUND_HALF_UP))
        upside_dec = (((target_price_dec - cur_price_dec) / cur_price_dec) * d_hundred).quantize(q1, rounding=ROUND_HALF_UP)
        mos_dec = (
            (((target_price_dec - cur_price_dec) / target_price_dec) * d_hundred).quantize(q1, rounding=ROUND_HALF_UP)
            if target_price_dec > d_zero
            else d_zero
        )
        implied_exit_ebitda = (
            float((terminal_val_dec / ebitda_5_dec).quantize(q1, rounding=ROUND_HALF_UP))
            if (ebitda_5_dec is not None and ebitda_5_dec > d_zero)
            else None
        )
        tot_ebitda_5 = (
            float(((ebitda_5_dec * shares_out_dec) / d_million).quantize(q2, rounding=ROUND_HALF_UP))
            if (ebitda_5_dec is not None and shares_out_dec > d_zero)
            else None
        )
        scenarios[key] = DCFScenario(
            target_price=float(target_price_dec),
            upside_pct=float(upside_dec),
            margin_of_safety_pct=float(mos_dec),
            implied_exit_ebitda_multiple=implied_exit_ebitda,
            terminal_ebitda=tot_ebitda_5,
        )
        if key == "base":
            base_pv_fcf_dec = pv_fcf_dec
            base_fcf_5_dec = fcf_5_dec
            base_ebitda_5_dec = ebitda_5_dec
            base_tv_undisc_dec = terminal_val_dec
            base_tv_pv_dec = pv_terminal_dec
            base_tp_dec = target_price_dec

    # 6. Verdict: same ±15 % upside band as the reverse DCF and the scenario verdicts (policy v2.1.0).
    #    The 20 % margin-of-safety buy zone is a separate entry signal, not the verdict.
    if base_tp_dec is not None and cur_price_dec > 0:
        base_upside_dec = (base_tp_dec - cur_price_dec) / cur_price_dec * Decimal("100")
        verdict = upside_verdict(float(base_upside_dec))
    else:
        verdict = "unavailable"

    # 7. Valuation Sanity Audit & 5x5 Sensitivity Matrix (Institutional Standard)
    g_terminal_pct = float((g_terminal_dec * d_hundred).quantize(q2, rounding=ROUND_HALF_UP))
    sanity_audit, audit_flags = audit_valuation_sanity(
        sum_pv_fcf=float(base_pv_fcf_dec),
        tv_pv=float(base_tv_pv_dec),
        tv_undisc=float(base_tv_undisc_dec),
        last_fcf=float(base_fcf_5_dec),
        wacc_pct=wacc_pct,
        terminal_growth_pct=g_terminal_pct,
        risk_free_rate_pct=risk_free_rate,
        last_ebitda=float(base_ebitda_5_dec) if base_ebitda_5_dec is not None else None,
    )
    flags.extend(audit_flags)

    def _calc_generic_tp(w_d: float, g_d: float) -> float:
        w_cell = Decimal(str(w_d))
        g_cell = Decimal(str(g_d))
        if w_cell <= g_cell:
            return 0.0
        cell_index = _faded_growth_index(base_g_dec, g_cell)
        pf = sum(
            (
                (fcf_ps_dec * cell_index[t - 1]) / ((d_one + w_cell) ** (Decimal(t) - Decimal("0.5")))
                for t in range(1, 6)
            ),
            d_zero,
        )
        f5 = fcf_ps_dec * cell_index[-1]
        tv = (f5 * (d_one + g_cell)) / (w_cell - g_cell)
        ptv = tv / ((d_one + w_cell) ** TV_DISCOUNT_YEARS_DEC)
        return float(max(d_zero, pf + ptv + net_cash_ps_dec))

    sens_matrix, sens_summary = generate_dcf_sensitivity_matrix(
        base_wacc_pct=wacc_pct,
        base_g_pct=g_terminal_pct,
        current_price=current_price,
        rf_pct=risk_free_rate,
        calc_target_price_fn=_calc_generic_tp,
    )

    result = DCFResult(
        wacc_pct=wacc_pct,
        cost_of_equity_pct=float(Decimal(str(ke)).quantize(q2, rounding=ROUND_HALF_UP)),
        cost_of_debt_pct=float(Decimal(str(kd)).quantize(q2, rounding=ROUND_HALF_UP)),
        risk_free_rate_pct=risk_free_rate,
        erp_pct=erp_pct,
        observable_refs=observable_refs,
        scenarios=scenarios,
        valuation_verdict=verdict,
        is_actionable=True,
        actionability_reason=None,
        invalidation_reasons=[],
        valuation_sanity_audit=sanity_audit,
        sensitivity_matrix=sens_matrix,
        sensitivity_summary=sens_summary,
        discounting_convention="mid_year",
        synthetic_credit_rating=synth_rating,
        interest_coverage_ratio=icr_ratio,
        credit_spread_bps=credit_spread_bps,
        benchmark_cost_of_debt_pct=benchmark_kd,
        terminal_ebitda=(
            float(((base_ebitda_5_dec * shares_out_dec) / d_million).quantize(q2, rounding=ROUND_HALF_UP))
            if (base_ebitda_5_dec is not None and shares_out_dec > d_zero)
            else None
        ),
        implied_exit_ebitda_multiple=sanity_audit.implied_exit_ebitda_multiple,
        implied_exit_fcf_multiple=sanity_audit.implied_exit_fcf_multiple,
    )
    return result, flags


def compute_institutional_reverse_dcf(
    ticker: str,
    market: str,
    current_price: float,
    shares_outstanding: float,
    base_revenue: float,
    base_ebit_margin_pct: Optional[float] = None,
    tax_rate: float = 0.21,
    reinvestment_rate_pct: float = 10.0,
    beta: Optional[float] = None,
    total_debt: float = 0.0,
    cash_and_equivalents: float = 0.0,
    interest_expense: Optional[float] = None,
    interest_period_ebit: Optional[float] = None,
    macro_registry: Optional[Dict[str, MarketObservable]] = None,
    sector: Optional[str] = None,
    forecast_revenue_growth_pct: Optional[float] = None,
    expected_dividend_per_share: float = 0.0,
    ebit_margin_fiscal_period: Optional[str] = None,
    ebit_margin_period_type: Optional[Literal["annual", "quarterly", "ttm", "unknown"]] = None,
    ebit_margin_source_tier: Optional[Literal["filing_authoritative", "primary_best_effort", "fallback", "unknown"]] = None,
    consensus_target_price: Optional[float] = None,
    consensus_target_high: Optional[float] = None,
    consensus_target_low: Optional[float] = None,
    analyst_count: Optional[int] = None,
    base_revenue_period_type: Optional[Literal["annual", "quarterly", "ttm", "unknown"]] = None,
    roe_pct: Optional[float] = None,
    book_value_per_share: Optional[float] = None,
    lender: Optional[Lender] = None,
    dividend_yield_pct: Optional[float] = None,
    historical_financials: Optional[List[HistoricalFinancialItem]] = None,
    base_roic_pct: Optional[float] = None,
    cost_of_equity_beta_override: Optional[float] = None,
    minority_interest: float = 0.0,
    acquired_amortization_pct: Optional[float] = None,
    ttm_fcf_after_sbc: Optional[float] = None,
    cycle_margin_pct: Optional[float] = None,
) -> Tuple[ReverseDCFResult, List[str]]:
    """คำนวณ Explicit 5-Year Forward DCF และ Bounded Reverse DCF Solver พร้อม Sector Exclusion และ Robust Margin Guards"""
    given = ValueInputs(**locals())  # first of all, while the arguments are the only names here
    no_value = not_valued_on_cash(given)
    if no_value:
        return no_value
    rates, base = find_rates(given), find_base_year(given)
    no_value = rates_make_no_sense(given, rates, base)
    if no_value:
        return no_value

    place = place_in_cycle(given, base, rates.cost_of_capital_used)
    projection, growth = projection_of(given, rates, base, place), expected_growth(given)
    scenarios = run_scenarios(
        projection, growth, base.margin, show_peak=cycle_margin_pct is not None and place.is_normalized,
    )
    target = find_target(
        scenarios.base, scenarios.by_exit_multiple, current_price, rates.cost_of_equity / 100.0, expected_dividend_per_share,
    )
    implied = what_the_price_asks_for(projection, current_price, growth, base.margin)
    far = check_the_far_future(scenarios, rates, projection.exit_multiple, sector)
    grids, summary = move_the_assumptions(
        projection, rates, base, growth, current_price, expected_dividend_per_share, tax_rate,
    )
    result = value_result(
        given, rates, base, place, projection.exit_multiple, scenarios, target, implied, far, grids, summary,
    )
    return result, [*rates.flags, *base.flags, *place.flags, *target.flags, *implied.flags, *far.flags]


def derive_dcf_result(reverse: Optional[ReverseDCFResult]) -> Optional[DCFResult]:
    """Forward DCF view built from the reverse DCF's own engine (one model, one set of inputs).

    The scenarios are the reverse DCF's bear / base / bull values today, so "fair value today"
    and the 12-month target no longer come from two models that disagree. Returns None when the
    reverse DCF produced no valuation; callers then fall back to the FCF-growth model.
    """
    if reverse is None or reverse.status != "available":
        return None
    params = reverse.fixed_parameters or {}
    common = dict(
        wacc_pct=reverse.effective_wacc_pct if reverse.effective_wacc_pct is not None else params.get("wacc_pct"),
        cost_of_equity_pct=params.get("cost_of_equity_pct"),
        cost_of_debt_pct=params.get("cost_of_debt_pct"),
        risk_free_rate_pct=params.get("risk_free_rate_pct"),
        erp_pct=params.get("erp_pct"),
        observable_refs=list(params.get("observable_refs") or []),
        synthetic_credit_rating=reverse.synthetic_credit_rating,
        interest_coverage_ratio=reverse.interest_coverage_ratio,
        credit_spread_bps=reverse.credit_spread_bps,
        benchmark_cost_of_debt_pct=reverse.benchmark_cost_of_debt_pct,
        discounting_convention=reverse.discounting_convention,
    )
    values = params.get("scenario_intrinsic_today") or {}
    price = reverse.current_stock_price
    if reverse.is_actionable and (not values or common["risk_free_rate_pct"] is None):
        return None  # incomplete reverse output (no engine values): nothing to derive from
    if not reverse.is_actionable or not price or price <= 0:
        return DCFResult(
            **common,
            scenarios={},
            valuation_verdict="unavailable",
            is_actionable=False,
            actionability_reason=reverse.actionability_reason or "reverse_dcf_not_actionable",
            invalidation_reasons=["reverse_dcf_not_actionable"],
        )

    price_dec = Decimal(str(price))
    q1, q2 = Decimal("0.1"), Decimal("0.01")
    scenarios: Dict[str, DCFScenario] = {}
    for key in ("bear", "base", "bull"):
        if values.get(key) is None:
            continue
        tp = max(Decimal("0"), Decimal(str(values[key])).quantize(q2, rounding=ROUND_HALF_UP))
        upside = ((tp - price_dec) / price_dec * Decimal("100")).quantize(q1, rounding=ROUND_HALF_UP)
        mos = ((tp - price_dec) / tp * Decimal("100")).quantize(q1, rounding=ROUND_HALF_UP) if tp > 0 else Decimal("0")
        is_base = key == "base"
        scenarios[key] = DCFScenario(
            target_price=float(tp),
            upside_pct=float(upside),
            margin_of_safety_pct=float(mos),
            implied_exit_ebitda_multiple=reverse.implied_exit_ebitda_multiple if is_base else None,
            terminal_ebitda=reverse.terminal_ebitda if is_base else None,
        )

    base = scenarios.get("base")
    if base is None or base.upside_pct is None:
        verdict: Literal["undervalued", "fairly_valued", "overvalued", "unavailable"] = "unavailable"
    else:
        verdict = upside_verdict(base.upside_pct)

    return DCFResult(
        **common,
        scenarios=scenarios,
        valuation_verdict=verdict,
        is_actionable=True,
        valuation_sanity_audit=reverse.valuation_sanity_audit,
        sensitivity_matrix=reverse.sensitivity_matrix,
        sensitivity_summary=reverse.sensitivity_summary,
        terminal_ebitda=reverse.terminal_ebitda,
        implied_exit_ebitda_multiple=reverse.implied_exit_ebitda_multiple,
        implied_exit_fcf_multiple=reverse.implied_exit_fcf_multiple,
        implied_perpetual_growth_from_exit_pct=reverse.implied_perpetual_growth_from_exit_pct,
    )
