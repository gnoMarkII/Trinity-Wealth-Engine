"""What a figure has to be before an AI may read it: possible, needed, and of a unit that is told."""
from __future__ import annotations

from decimal import Decimal
import math
import re
from typing import Any, Iterator, Mapping, Optional

_PER_SHARE = "money per share, never %"
_MONEY = "money, the whole amount and not in millions, never %"
_TIMES = "times (x), never % and never money"
_PERCENT = "%"
_POINTS = "points of a score, never % and never money"
_PLAIN = "plain number, never % and never money"
_OF_TEN = "points out of 10, where the other scores are out of 100"
_OF_NINE = "points out of 9"
_PART_OF_ONE = "a part of 1, not yet a %"
_BESIDE = "the unit is in the words beside it"

UNITS: dict[str, tuple[str, ...]] = {
    _PER_SHARE: (
        "alternative_intrinsic_value", "atr_14", "base", "bear", "book_value_per_share", "breakout_stop_loss", "bull",
        "buy_zone_max", "buy_zone_min", "consensus_target_high", "consensus_target_low", "dcf_fair_value", "growth_delta_per_1pct",
        "insider_buy_range_max", "insider_buy_range_min", "intrinsic_value_at_peak_margin", "intrinsic_value_exit_multiple",
        "intrinsic_value_today", "invalidation_stop_loss", "key_resistance_level", "key_support_level", "latest_ohlcv_close",
        "macro_yield_shock_100bps_delta", "macro_yield_shock_50bps_delta", "margin_delta_per_1pct", "sma_200", "sma_50",
        "rdcf_intrinsic_value_today", "value_high", "value_low", "value_on_average_roe",
    ),
    _MONEY: (
        "adtv_local_currency", "base_revenue", "capex", "depreciation", "ebit", "enterprise_value", "equity_value",
        "exit_multiple_tv_undiscounted", "fcf", "general_and_administrative", "gross_profit", "market_cap", "net_cash",
        "net_debt", "projected_capex", "projected_delta_nwc", "projected_depreciation", "projected_ebit", "projected_fcf",
        "projected_gross_profit", "projected_net_capex", "projected_nopat", "projected_rd",
        "projected_reinvestment_currency", "projected_revenue", "projected_sga",
        "pv_fcf", "research_and_development", "revenue", "sales_and_marketing", "selling_general_admin", "sum_pv_5y_fcf",
        "terminal_ebitda", "terminal_value_pv", "terminal_value_undiscounted",
    ),
    _TIMES: (
        "asset_turnover", "breakout_current_rr", "breakout_planned_rr", "buy_zone_rr_max", "buy_zone_rr_min",
        "equity_multiplier", "ev_ebitda", "exit_multiple_used", "forward_pe", "interest_coverage", "net_debt_ebitda",
        "ocf_to_net_income",
    ),
    _PERCENT: ("fcf_cagr_3y",),
    _POINTS: (
        "dividend", "expectations", "fundamental", "growth", "insider", "momentum", "quality", "setup", "stage", "value",
    ),
    _PLAIN: (
        "amihud_illiquidity_20d", "beta", "breakout_volume_baseline", "discount_factor", "eps_revision_net_30d",
        "missing_trading_sessions", "price_percentile_5y", "price_zscore_5y", "shares_outstanding", "year_index",
    ),
    _OF_TEN: (
        "business_conviction_score", "core_conviction_score", "execution_readiness_score", "investment_conviction_score",
    ),
    _OF_NINE: ("f_score", "piotroski_f_score"),
    _PART_OF_ONE: ("raw_sloan_accrual_ratio", "sloan_accrual_ratio"),
    _BESIDE: ("numeric_value", "threshold_value"),
}
_UNIT_OF = {name: unit for unit, names in UNITS.items() for name in names}
# Words that mean other things elsewhere in the data are told together with the part they stand in.
_COMMON_WORDS = frozenset(("base", "bear", "bull", *UNITS[_POINTS]))
_UNIT_IN_NAME = re.compile(r"(?:_pct|_pct_of_\w+|_bps|_usd|_count|_count_90d|_score|_multiple|_ratio|_months|_days)$|_price(?:_|$)|_pct_")
# One word means something else here than elsewhere, and what is around it says the unit.
_TOLD_BY_THE_PARENT = ("kpis", "base_weight_normalized_pct", "weights_used")

# Not read by the writer: the same figure again in cents or as text, where it came from, checks of the system itself,
# and the forecast of each scenario, whose prices are told elsewhere.
_LEFT_OUT = frozenset((
    "evidence_snapshot", "sensitivity_matrix", "sensitivity_matrices", "explicit_forecast_5y_scenarios", "observable_refs",
    "retrieved_at", "source_ref", "falsifier_id", "closure_error", "internal_closure_error", "rounding_reconciliation_delta",
    "pillar_contributions_sum", "char_start", "char_end",
))
_SAME_FIGURE_AGAIN = re.compile(r"_(?:cents|usd_str)$|^(?:market_cap|raw_analysis_price)_str$")

# The first pattern that fits counts. A figure outside its range cannot be true, however odd the company is.
_POSSIBLE: tuple[tuple[re.Pattern[str], float, float], ...] = tuple((re.compile(p), low, high) for p, low, high in (
    (r"^core_conviction_score$|^(?:business|investment)_conviction_score$|^execution_readiness_score$", 0, 10),
    (r"^(?:piotroski_)?f_score$", 0, 9),
    (r"_score$|^price_percentile_5y$", 0, 100),
    (r"_count(?:_90d)?$|^shares_outstanding$|^market_cap$|^atr_14$|^discount_factor$|^missing_trading_sessions$", 0, math.inf),
    (r"^(?:analysis_price|current_price|current_stock_price|latest_ohlcv_close|raw_analysis_price|sma_50|sma_200)$", 1e-9, math.inf),
    (r"interest_coverage", -1e5, 1e5),
    (r"^(?:wacc|cost_of_equity|cost_of_debt|benchmark_cost_of_debt|synthetic_cost_of_debt)_pct$", 0, 60),
    (r"^risk_free_rate_pct$", -5, 40),
    (r"^(?:insider_ownership|dividend_yield)_pct$", 0, 100),
    (r"^(?:institutional_ownership|short_interest)_pct$", 0, 300),
    (r"^mdd_pct$", -100, 0),
    (r"gross_margin_pct$", -1e4, 100),
    (r"(?:^|_)upside(?:_12m)?_pct$", -100, 1e5),
    (r"^(?:pe_ratio|forward_pe|pb_ratio|ev_ebitda)$", -1e5, 1e5),
    (r"^(?:current_ratio|payout_ratio_pct|asset_turnover|volatility_pct)$", 0, 1e5),
    (r"^beta$", -10, 15),
    (r"_pct$|_ratio$|(?<!intrinsic_value_exit)_multiple$", -1e6, 1e6),
))


def unit_of(name: str, parent: str = "") -> Optional[str]:
    """The unit of a figure that its name does not say; an empty text when it says it itself. None: nobody says it."""
    if parent in _TOLD_BY_THE_PARENT:
        return ""
    return _UNIT_OF.get(name) or ("" if _UNIT_IN_NAME.search(name) else None)


def is_possible(name: str, value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        return True
    if not math.isfinite(value):
        return False
    for pattern, low, high in _POSSIBLE:
        if pattern.search(name):
            return low <= value <= high
    return True


def impossible_figures(data: Any) -> list[str]:
    """The names of the figures that cannot be true, each once."""
    return list(dict.fromkeys(name for name, _, value in _figures(data) if not is_possible(name, value)))


def units_told(data: Any) -> dict[str, list[str]]:
    """Unit -> the figures of that unit, for those in the data whose name does not say it."""
    told: dict[str, set[str]] = {}
    for name, parent, _ in _figures(data):
        if unit := unit_of(name, parent):
            told.setdefault(unit, set()).add(f"{parent}.{name}" if name in _COMMON_WORDS and parent else name)
    return {unit: sorted(told[unit]) for unit in UNITS if unit in told}


def is_needed(name: str) -> bool:
    return name not in _LEFT_OUT and not _SAME_FIGURE_AGAIN.search(name)


def _figures(data: Any, name: str = "", parent: str = "") -> Iterator[tuple[str, str, Any]]:
    if isinstance(data, Mapping):
        for key, value in data.items():
            if is_needed(str(key)):
                yield from _figures(value, str(key), name)
    elif isinstance(data, (list, tuple)):
        for value in data:
            yield from _figures(value, name, parent)
    elif isinstance(data, (int, float, Decimal)) and not isinstance(data, bool):
        yield name, parent, data
