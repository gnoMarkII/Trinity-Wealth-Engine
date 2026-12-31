"""DCF / Multi-Valuation Fair Value Engine — Real WACC, CAPM, and Single Source Macro Observables.

Baseline Source Citations (For Fallbacks):
1. Thai 10Y Bond Yield: ~2.75% (Bank of Thailand / ThaiBMA Q2 2026 Baseline)
2. Thailand Country Risk Premium (CRP): 2.07% (Damodaran country table, Jan 2026, Moody's Baa1)
"""
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from typing import Optional, Dict, List, Tuple, Literal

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
from tools.market.forward_dcf.growth import first_year_growth
from tools.market.forward_dcf.inputs import ForwardInputs
from tools.market.forward_dcf.per_share import of_one_share
from tools.market.forward_dcf.rates import as_fractions, find_cost_of_capital, find_market_rates
from tools.market.forward_dcf.result import forward_result, rates_not_to_use, rates_out_of_domain
from tools.market.forward_dcf.scenarios import run_forward_scenarios
from tools.market.reverse_dcf.base_year import find_base_year, place_in_cycle
from tools.market.reverse_dcf.checks import check_the_far_future
from tools.market.reverse_dcf.guards import not_valued_on_cash, rates_make_no_sense
from tools.market.reverse_dcf.implied import what_the_price_asks_for
from tools.market.reverse_dcf.inputs import ValueInputs
from tools.market.reverse_dcf.other_values import is_dcf_excluded_sector
from tools.market.reverse_dcf.rates import find_rates
from tools.market.reverse_dcf.result import value_result
from tools.market.reverse_dcf.scenarios import expected_growth, find_target, projection_of, run_scenarios
from tools.market.reverse_dcf.sensitivity import move_the_assumptions
# Not used here: others ask this module for them.
from tools.market.forward_dcf.growth import _faded_growth_index  # noqa: F401
from tools.market.reverse_dcf.base_year import classify_company_archetype_and_normalization  # noqa: F401
from tools.market.reverse_dcf.checks import audit_valuation_sanity  # noqa: F401
from tools.market.reverse_dcf.other_values import compute_sector_alternative_valuation  # noqa: F401
from tools.market.reverse_dcf.projection import (  # noqa: F401
    TV_DISCOUNT_YEARS,
    _calculate_per_share_value,
    _growth_reinvestment_rate,
)
from tools.market.reverse_dcf.rates import (  # noqa: F401
    _erp_lineage_flags,
    _extract_obs_erp,
    _th_risk_free_observable,
    blume_adjusted_beta,
    calculate_synthetic_credit_rating,
    capm_erp_pct,
    cost_of_equity_beta,
    marginal_cost_of_debt,
)
from tools.market.reverse_dcf.sensitivity import generate_dcf_sensitivity_matrix  # noqa: F401

log = get_logger(__name__)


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
    given = ForwardInputs(**locals())  # first of all, while the arguments are the only names here
    # Guards: excluded sector, negative FCF or missing beta
    if is_dcf_excluded_sector(sector, ticker):
        return None, ["sector_excluded_from_dcf:dcf"]
    if fcf_per_share <= 0:
        return None, ["negative_fcf_dcf_unavailable:dcf"]
    if beta is None and cost_of_equity_beta_override is None:
        return None, ["beta_unavailable_dcf_unavailable:dcf"]
    if current_price <= 0:
        return None, []

    is_fresh, freshness_flags = validate_macro_observables_freshness(macro_registry)
    rates = find_market_rates(given)
    fractions = as_fractions(given, rates)
    flags = [*freshness_flags, *rates.flags, *fractions.flags]
    domain_errors = fractions.out_of_domain()
    if domain_errors:
        return rates_out_of_domain(rates, fractions, domain_errors), [*flags, "invalid_rate_scale:dcf", *domain_errors]

    capital = find_cost_of_capital(given, rates, fractions)
    flags.extend(capital.flags)
    reasons = capital.reasons_not_to_use(fractions, is_fresh)
    if reasons:
        return rates_not_to_use(rates, capital, reasons), [*flags, *(f"invalidation:{reason}" for reason in reasons)]

    growth, share = first_year_growth(given), of_one_share(given, fractions)
    scenarios, base = run_forward_scenarios(share, growth, capital)
    result, audit_flags = forward_result(given, rates, capital, share, growth, scenarios, base)
    return result, [*flags, growth.flag, *share.flags, *audit_flags]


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
