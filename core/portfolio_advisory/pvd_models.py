"""Pure Domain Models for PVD Allocation Advisor.

Architecture Layer: core/portfolio_advisory/ (Pure Domain)
Strict Pure Python — dataclasses, Decimal, Literal/Enum only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, List, Literal, Optional, Tuple

from core.portfolio.fund_performance_models import DividendDataQuality, ReturnBasis
from core.portfolio_advisory.pvd_presets import FxHedgeMode


PvdSelectionMode = Literal["include", "lock", "exclude"]
PvdScopeMode = Literal["total_wealth", "standalone"]
PvdStrategyMode = Literal["macro_tilted", "strategic_core", "risk_parity"]
PvdRiskProfileMode = Literal["axis", "conservative", "balanced", "growth", "aggressive"]
PvdActionCode = Literal[
    "KEEP",
    "INCREASE",
    "REDUCE",
    "NEW_ADD",
    "SWITCH_OUT_EXCLUDED",
    "EXCLUDED",
    "LOCKED",
]


@dataclass(frozen=True)
class PvdFundSpec:
    """User-configured selectable PVD fund from bank menu."""
    fund_code: str
    display_name: str
    proxy_symbol: Optional[str] = None
    asset_class: str = "EQUITY_GLOBAL"
    region: str = "Global"
    fx_hedged: str = FxHedgeMode.UNKNOWN
    selection_mode: PvdSelectionMode = "include"
    locked_weight_pct: Optional[Decimal] = None
    min_weight_pct: Decimal = Decimal("0")
    max_weight_pct: Decimal = Decimal("100")
    exclude_reason: Optional[str] = None
    expense_ratio_pct: Optional[Decimal] = None
    risk_level: Optional[int] = None
    equity_ratio_override: Optional[Decimal] = None


@dataclass(frozen=True)
class PvdFundMetrics:
    """Enriched deterministic look-through & NAV risk metrics for a selectable fund."""
    fund_code: str
    current_weight_pct: Decimal = Decimal("0")
    current_value_thb: Decimal = Decimal("0")
    annualized_vol_pct: Decimal = Decimal("14.5")
    is_vol_estimated: bool = True
    max_drawdown_pct: Optional[Decimal] = None
    return_1y_pct: Optional[Decimal] = None
    return_multi_year_pct: Optional[Decimal] = None
    sector_weights_pct: Dict[str, Decimal] = field(default_factory=dict)
    top_stock_weights_pct: Dict[str, Decimal] = field(default_factory=dict)
    asset_allocation_pct: Dict[str, Decimal] = field(default_factory=dict)
    has_look_through: bool = False
    nav_observations: int = 0
    # None means no return history was available, so the return metrics above are empty.
    return_basis: Optional[ReturnBasis] = None
    dividend_data_quality: DividendDataQuality = "UNAVAILABLE"
    dividend_note: Optional[str] = None


@dataclass(frozen=True)
class AiFundSignal:
    """Bounded qualitative signal produced by the AI Signal Analyst.

    Pure domain enforces hard bounds [-5.0, +5.0] on conviction_tilt_pct so
    unvalidated LLM output can never override deterministic risk budgets.
    """
    fund_code: str
    conviction_tilt_pct: Decimal = Decimal("0")
    fx_alignment: Literal["favorable", "neutral", "unfavorable"] = "neutral"
    rationale: str = ""
    risk_flags: List[str] = field(default_factory=list)
    evidence_refs: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class PvdOptimizationInput:
    """Complete deterministic input snapshot for PVD allocation evaluation."""
    portfolio_id: str
    pvd_total_nav_thb: Decimal
    monthly_contribution_thb: Decimal
    funds: List[PvdFundSpec]
    metrics_by_code: Dict[str, PvdFundMetrics]
    pairwise_correlations: Dict[Tuple[str, str], Decimal] = field(default_factory=dict)
    scope: PvdScopeMode = "total_wealth"
    strategy: PvdStrategyMode = "macro_tilted"
    risk_profile: PvdRiskProfileMode = "axis"
    axis_asset_targets: Optional[Dict[str, Decimal]] = None
    step_size_pct: Decimal = Decimal("1")
    min_active_weight_pct: Decimal = Decimal("5")
    max_active_funds: Optional[int] = 5
    use_macro_tilt: bool = True
    min_switch_drift_pct: Decimal = Decimal("5")
    external_nav_thb: Decimal = Decimal("0")
    external_asset_class_weights_pct: Dict[str, Decimal] = field(default_factory=dict)
    external_sector_weights_pct: Dict[str, Decimal] = field(default_factory=dict)
    external_stock_weights_pct: Dict[str, Decimal] = field(default_factory=dict)
    macro_regime: Optional[str] = None
    macro_leading_sectors: List[str] = field(default_factory=list)
    macro_lagging_sectors: List[str] = field(default_factory=list)
    macro_region_scores: Dict[str, Decimal] = field(default_factory=dict)
    macro_fx_view: Optional[str] = None  # thb_weakening | thb_strengthening | neutral
    ai_signals: Dict[str, AiFundSignal] = field(default_factory=dict)


@dataclass(frozen=True)
class PvdWeightAttribution:
    """Deterministic Tier-1 weight explanation showing how target weight was formed."""
    saa_base_pct: Decimal
    macro_tilt_pct: Decimal
    ai_tilt_pct: Decimal
    overlap_adjustment_pct: Decimal
    risk_parity_adjustment_pct: Decimal
    final_weight_pct: Decimal
    summary_reason: str


@dataclass(frozen=True)
class PvdFundRecommendation:
    """Per-fund recommendation row ready for bank web entry & presentation."""
    fund_code: str
    display_name: str
    proxy_symbol: Optional[str]
    asset_class: str
    region: str
    fx_hedged: str
    selection_mode: PvdSelectionMode
    current_weight_pct: Decimal
    current_value_thb: Decimal
    recommended_weight_pct: Decimal
    monthly_dca_weight_pct: Decimal
    delta_weight_pct: Decimal
    delta_value_thb: Decimal
    monthly_dca_amount_thb: Decimal
    action_code: PvdActionCode
    annualized_vol_pct: Decimal
    is_vol_estimated: bool
    risk_contribution_pct: Optional[Decimal]
    attribution: PvdWeightAttribution
    ai_signal: Optional[AiFundSignal] = None
    return_basis: Optional[ReturnBasis] = None
    dividend_data_quality: DividendDataQuality = "UNAVAILABLE"
    dividend_note: Optional[str] = None


@dataclass(frozen=True)
class PvdExposureSnapshot:
    """Look-through & portfolio risk snapshot (Before vs After)."""
    scope: PvdScopeMode
    total_evaluated_nav_thb: Decimal
    pvd_volatility_pct: Decimal
    hhi: Decimal
    effective_funds_count: Decimal
    equity_pct: Decimal
    fixed_income_pct: Decimal
    gold_pct: Decimal
    sector_weights_pct: Dict[str, Decimal] = field(default_factory=dict)
    top_stock_weights_pct: Dict[str, Decimal] = field(default_factory=dict)
    crowded_sectors: List[str] = field(default_factory=list)
    risk_contributions_pct: Dict[str, Decimal] = field(default_factory=dict)


@dataclass(frozen=True)
class PvdOptimizationResult:
    """Complete deterministic output of the PVD allocation optimizer."""
    portfolio_id: str
    state_hash: str
    is_valid: bool
    blocking_errors: List[str]
    warnings: List[str]
    recommendations: List[PvdFundRecommendation]
    existing_weights_pct: Dict[str, Decimal]
    monthly_dca_weights_pct: Dict[str, Decimal]
    active_share_pct: Decimal
    switch_recommended: bool
    switch_reason: str
    before_exposure: PvdExposureSnapshot
    after_exposure: PvdExposureSnapshot
    ai_signals_applied: bool = False
