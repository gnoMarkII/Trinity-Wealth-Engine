"""Taxonomy and classification registry for equity data quality flags.

Architecture Layer: tools/market/
Dependencies: Standard Library only. Complies with AST dependency rules.

Classifies each data quality flag into canonical categories:
- ISSUE: Actionable defect, calculation exception, or data inconsistency requiring attention.
- DATA_GAP: Market or financial statement data legitimately missing from data providers.
- ASSUMPTION: Transparent model assumptions, legal disclosures (e.g. 10b5-1), or default proxy variables.
- INFO: Informational status, healthy thresholds, or positive valuation confirmations.
"""
from enum import Enum
from typing import Dict


class EquityFlagCategory(str, Enum):
    ISSUE = "ISSUE"
    DATA_GAP = "DATA_GAP"
    ASSUMPTION = "ASSUMPTION"
    INFO = "INFO"


EQUITY_FLAG_CATEGORIES: Dict[str, EquityFlagCategory] = {
    # ── ASSUMPTION: Valuation assumptions, disclosures, proxies ──────
    "10b51_unfiltered:insider_signal": EquityFlagCategory.ASSUMPTION,
    "eps_proxy_base_growth:dcf": EquityFlagCategory.ASSUMPTION,
    "revenue_consensus_base_growth:dcf": EquityFlagCategory.ASSUMPTION,
    "generic_base_growth_assumption:dcf": EquityFlagCategory.ASSUMPTION,
    "hardcoded_us_risk_free:dcf": EquityFlagCategory.ASSUMPTION,
    "hardcoded_th_risk_free:dcf": EquityFlagCategory.ASSUMPTION,
    "hardcoded_country_risk_premium:dcf": EquityFlagCategory.ASSUMPTION,
    "financial_currency_unreported:fundamentals": EquityFlagCategory.ASSUMPTION,
    "erp_policy_constant:dcf": EquityFlagCategory.ASSUMPTION,
    "bottom_up_beta:dcf": EquityFlagCategory.ASSUMPTION,
    "reinvestment_fixed_fallback:dcf": EquityFlagCategory.ASSUMPTION,
    "hardcoded_cost_of_debt:dcf": EquityFlagCategory.ASSUMPTION,
    "tax_policy:US_FEDERAL_STATUTORY_21PCT": EquityFlagCategory.ASSUMPTION,
    "tax_policy:normalized_statutory": EquityFlagCategory.ASSUMPTION,
    "rich_market_valuation_low_erp:dcf": EquityFlagCategory.ASSUMPTION,
    "operating_margin_proxy:dcf": EquityFlagCategory.ASSUMPTION,
    "cyclical_peak_margin_normalized:dcf": EquityFlagCategory.ASSUMPTION,
    "cyclical_trough_margin_normalized:dcf": EquityFlagCategory.ASSUMPTION,

    # ── INFO: Informational states, bounds, buy zone confirmations ────
    "in_margin_of_safety_buy_zone:dcf": EquityFlagCategory.INFO,
    "currency_converted:fundamentals": EquityFlagCategory.INFO,
    "share_count_partly_confirmed:market_data": EquityFlagCategory.INFO,
    "book_value_from_accounts:market_data": EquityFlagCategory.INFO,
    "book_value_from_newest_accounts:market_data": EquityFlagCategory.INFO,
    "lender_roe_from_quote:market_data": EquityFlagCategory.INFO,
    "kd_clamped:dcf": EquityFlagCategory.INFO,
    "kd_floored_to_marginal:dcf": EquityFlagCategory.INFO,
    "beta_low_correlation:beta": EquityFlagCategory.INFO,
    "fcf_metrics_not_applicable:financials": EquityFlagCategory.INFO,
    "minority_interest_deducted:dcf": EquityFlagCategory.INFO,
    "roic_operating_capital_reinvestment:dcf": EquityFlagCategory.INFO,
    "reinvestment_cash_anchored:dcf": EquityFlagCategory.INFO,
    "ebita_margin_basis:dcf": EquityFlagCategory.INFO,
    "amortization_addback_rejected_no_goodwill:dcf": EquityFlagCategory.INFO,
    "turnaround_roic_floored_at_wacc:dcf": EquityFlagCategory.INFO,
    "dcf_unified_with_reverse:dcf": EquityFlagCategory.INFO,
    "generic_fcf_growth_fallback:dcf": EquityFlagCategory.ASSUMPTION,
    "reinvestment_on_regulatory_equity:dcf": EquityFlagCategory.INFO,
    "regulatory_equity_roe_unavailable:dcf": EquityFlagCategory.ASSUMPTION,
    "sbc_unavailable_treated_as_zero:dcf": EquityFlagCategory.ASSUMPTION,
    "th_dcf_disabled:dcf": EquityFlagCategory.INFO,
    "th_alt_valuation_disabled:dcf": EquityFlagCategory.INFO,
    "partial_session_bar_excluded:volume": EquityFlagCategory.INFO,
    "sloan_not_applicable:financials": EquityFlagCategory.INFO,
    "beta_assumed_market:dcf": EquityFlagCategory.ASSUMPTION,
    "exit_multiple_unavailable:dcf": EquityFlagCategory.DATA_GAP,
    "beta_benchmark_proxy:beta": EquityFlagCategory.ASSUMPTION,
    "fundamental_pillar_unavailable:scorecard": EquityFlagCategory.DATA_GAP,
    "expectations_pillar_unavailable:scorecard": EquityFlagCategory.DATA_GAP,
    "blume_adjusted_beta:dcf": EquityFlagCategory.INFO,  # standard default methodology
    "high_leverage_risk:solvency": EquityFlagCategory.INFO,
    "unsustainable_payout:dividend": EquityFlagCategory.INFO,
    "implied_growth_below_lower_bound:dcf": EquityFlagCategory.INFO,
    "implied_growth_above_upper_bound:dcf": EquityFlagCategory.INFO,
    "high_terminal_value_dependency:dcf": EquityFlagCategory.INFO,
    "aggressive_implied_exit_multiple:dcf": EquityFlagCategory.INFO,
    "extreme_terminal_exit_ebitda:dcf": EquityFlagCategory.INFO,
    "depressed_terminal_exit_ebitda:dcf": EquityFlagCategory.INFO,
    "valuation_not_actionable:scorecard": EquityFlagCategory.INFO,
    "price_above_dcf_range:scorecard": EquityFlagCategory.INFO,
    "management_credibility_penalty:scorecard": EquityFlagCategory.INFO,
    "management_credibility_low_confidence:scorecard": EquityFlagCategory.INFO,
    "valuation_capped_price_below_dcf_range:scorecard": EquityFlagCategory.ASSUMPTION,
    "valuation_capped_values_disagree:scorecard": EquityFlagCategory.ASSUMPTION,
    "valuation_capped_value_far_above_price:scorecard": EquityFlagCategory.ASSUMPTION,
    "valuation_capped_unusual_return:scorecard": EquityFlagCategory.ASSUMPTION,
    "valuation_scored_on_careful_value:scorecard": EquityFlagCategory.ASSUMPTION,
    "country_risk_table_old:dcf": EquityFlagCategory.ASSUMPTION,
    "non_actionable_dcf:valuation": EquityFlagCategory.INFO,
    "macro_regime_headwind:scorecard": EquityFlagCategory.INFO,

    # ── DATA_GAP: Legitimate data unavailable from upstream providers ──
    "negative_fcf_dcf_unavailable:dcf": EquityFlagCategory.DATA_GAP,
    "currency_mismatch_fx_unavailable:fundamentals": EquityFlagCategory.DATA_GAP,
    "statement_currency_unknown:fundamentals": EquityFlagCategory.DATA_GAP,
    "currency_basis_unusable:dcf": EquityFlagCategory.DATA_GAP,
    "currency_basis_unusable:reverse_dcf": EquityFlagCategory.DATA_GAP,
    "share_count_unchecked:market_data": EquityFlagCategory.DATA_GAP,
    "share_count_conflict:dcf": EquityFlagCategory.DATA_GAP,
    "share_count_conflict:reverse_dcf": EquityFlagCategory.DATA_GAP,
    "company_data_half:profile": EquityFlagCategory.DATA_GAP,
    "company_data_too_old:valuation": EquityFlagCategory.DATA_GAP,
    "company_data_too_old:dcf": EquityFlagCategory.DATA_GAP,
    "company_data_too_old:reverse_dcf": EquityFlagCategory.DATA_GAP,
    "erp_policy_stale:dcf": EquityFlagCategory.DATA_GAP,
    "erp_observable_stale:dcf": EquityFlagCategory.DATA_GAP,
    "industry_beta_unmapped:dcf": EquityFlagCategory.DATA_GAP,
    "industry_beta_stale:dcf": EquityFlagCategory.DATA_GAP,
    "fcff_interest_unavailable:dcf": EquityFlagCategory.DATA_GAP,
    "revenue_consensus_unavailable:growth": EquityFlagCategory.DATA_GAP,
    "beta_unavailable_dcf_unavailable:dcf": EquityFlagCategory.DATA_GAP,
    "insider_date_unavailable:insider_signal": EquityFlagCategory.DATA_GAP,
    "macro_stale_publication:us_10y": EquityFlagCategory.DATA_GAP,
    "macro_stale_publication:erp": EquityFlagCategory.DATA_GAP,
    "macro_publication_future_leak:us_10y": EquityFlagCategory.DATA_GAP,
    "stale_ohlcv:target_eod_missing": EquityFlagCategory.DATA_GAP,
    "stale_ohlcv:stale_one_session": EquityFlagCategory.DATA_GAP,
    "stale_ohlcv:market_data": EquityFlagCategory.DATA_GAP,
    "missing_growth_data:growth": EquityFlagCategory.DATA_GAP,
    "missing_dividend_data:dividend": EquityFlagCategory.DATA_GAP,
    "missing_solvency_data:solvency": EquityFlagCategory.DATA_GAP,
    "missing_liquidity_data:liquidity": EquityFlagCategory.DATA_GAP,
    "missing_operating_margin:dcf": EquityFlagCategory.DATA_GAP,
    "unknown_financial_source_tier:dcf": EquityFlagCategory.DATA_GAP,
    "unknown_financial_period_type:dcf": EquityFlagCategory.DATA_GAP,
    "negative_earnings:pe_undefined": EquityFlagCategory.DATA_GAP,
    "invalidation:macro_inputs_stale_or_misaligned": EquityFlagCategory.DATA_GAP,
    "non_actionable_macro_anomaly:reverse_dcf": EquityFlagCategory.DATA_GAP,
    "quote_ohlcv_mismatch:market_data": EquityFlagCategory.DATA_GAP,

    "missing_earnings_call_transcript": EquityFlagCategory.INFO,
    "unverified_candidate_quote_dropped": EquityFlagCategory.INFO,
    "prompt_injection_quote_dropped:earnings_guidance": EquityFlagCategory.INFO,
    "immature_financial_disclosure:signal_audit": EquityFlagCategory.DATA_GAP,

    # ── ISSUE: True defects, execution failures, or math invalidations ─
    "execution_exception": EquityFlagCategory.ISSUE,
    "share_count_conflict:market_data": EquityFlagCategory.ISSUE,
    "prompt_injection_detected:earnings_guidance": EquityFlagCategory.ISSUE,
    "wacc_below_terminal_growth:dcf": EquityFlagCategory.ISSUE,
    "wacc_below_terminal_growth:reverse_dcf": EquityFlagCategory.ISSUE,
}


def categorize_equity_flag(flag: str) -> EquityFlagCategory:
    """Classify an equity data quality flag into its canonical category."""
    clean = str(flag or "").strip()
    if clean in EQUITY_FLAG_CATEGORIES:
        return EQUITY_FLAG_CATEGORIES[clean]

    if clean.startswith("company_data_old:"):  # ends with the part and its day
        return EquityFlagCategory.DATA_GAP

    if clean.startswith("accounts_from_sec:"):  # ends with the last day of the accounts and the day of the report
        return EquityFlagCategory.INFO

    # These two end with the last day of the gain's period and amounts in million
    if clean.startswith("one_off_gain_left_out:"):
        return EquityFlagCategory.ASSUMPTION
    if clean.startswith("one_off_gain_unclear:"):
        return EquityFlagCategory.ISSUE

    if clean.startswith("impossible_figure:"):  # ends with the name of the figure
        return EquityFlagCategory.ISSUE

    if clean.startswith("lends_like_a_bank:"):  # ends with the interest and the counted debt in million
        return EquityFlagCategory.ASSUMPTION

    # These end with the period the call should cover, the age of the call, and the figure left out
    if clean.startswith(("transcript_lags_reported_period:", "stale_earnings_transcript:")):
        return EquityFlagCategory.DATA_GAP
    if clean.startswith("unverified_guidance_metric_dropped:"):
        return EquityFlagCategory.INFO

    # Heuristic fallback for dynamic or composite flag keys
    clean_lower = clean.lower()
    if any(k in clean_lower for k in ("exception", "error", "mismatch")):
        return EquityFlagCategory.ISSUE
    if any(k in clean_lower for k in ("unavailable", "missing", "stale", "invalidation")):
        return EquityFlagCategory.DATA_GAP
    if any(k in clean_lower for k in ("assumption", "proxy", "hardcoded", "policy")):
        return EquityFlagCategory.ASSUMPTION

    return EquityFlagCategory.INFO

