"""Pydantic DTO Schemas for PVD Allocation Advisor API & Sidecar Cache."""
from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class PvdSelectableFundDTO(BaseModel):
    fund_code: str
    display_name: str
    proxy_symbol: Optional[str] = None
    asset_class: str = "EQUITY_GLOBAL"
    region: str = "Global"
    fx_hedged: Literal["hedged", "unhedged", "thb", "unknown"] = "unknown"
    selection_mode: Literal["include", "lock", "exclude"] = "include"
    locked_weight_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    min_weight_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    max_weight_pct: float = Field(default=100.0, ge=0.0, le=100.0)
    exclude_reason: Optional[str] = None
    expense_ratio_pct: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    risk_level: Optional[int] = Field(default=None, ge=1, le=8)
    equity_ratio_override: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class PvdPlanConstraintsDTO(BaseModel):
    step_size_pct: float = Field(default=1.0, gt=0.0, le=50.0)
    default_scope: Literal["total_wealth", "standalone"] = "total_wealth"
    default_strategy: Literal["macro_tilted", "strategic_core", "risk_parity"] = "macro_tilted"
    risk_profile: Literal["axis", "conservative", "balanced", "growth", "aggressive"] = "axis"
    included_portfolio_ids: Optional[List[str]] = None
    min_active_weight_pct: float = Field(default=5.0, ge=0.0, le=50.0)
    max_active_funds: Optional[int] = Field(default=5, ge=1, le=30)
    use_macro_tilt: bool = True
    switch_quota_per_year: Optional[int] = Field(default=None, ge=0, le=50)
    min_switch_drift_pct: float = Field(default=5.0, ge=0.0, le=100.0)
    monthly_contribution_thb: float = Field(default=0.0, ge=0.0)


class PvdPlanConfigDTO(BaseModel):
    schema_version: int = 1
    plan_name: str = ""
    updated_at: Optional[str] = None
    funds: List[PvdSelectableFundDTO] = Field(default_factory=list)
    constraints: PvdPlanConstraintsDTO = Field(default_factory=PvdPlanConstraintsDTO)


class PvdFundSearchItemDTO(BaseModel):
    symbol: str
    name: str
    fund_id: str
    inferred_asset_class: str
    inferred_region: str
    inferred_fx_hedged: Literal["hedged", "unhedged", "thb", "unknown"]
    inferred_equity_ratio: Optional[float] = None


class PvdBulkParseRequestDTO(BaseModel):
    raw_text: str = Field(..., min_length=1, max_length=20000)


class PvdBulkParseResponseDTO(BaseModel):
    parsed_funds: List[PvdSelectableFundDTO] = Field(default_factory=list)
    unmatched_lines: List[str] = Field(default_factory=list)


class PvdSeedRequestDTO(BaseModel):
    preset: Literal["statement", "bblam_sinsa", "both"] = "both"
    overwrite: bool = False


class PvdRecommendRequestDTO(BaseModel):
    scope: Optional[Literal["total_wealth", "standalone"]] = None
    strategy: Optional[Literal["macro_tilted", "strategic_core", "risk_parity"]] = None
    risk_profile: Optional[Literal["axis", "conservative", "balanced", "growth", "aggressive"]] = None
    included_portfolio_ids: Optional[List[str]] = None
    step_size_pct: Optional[float] = Field(default=None, gt=0.0, le=50.0)
    min_active_weight_pct: Optional[float] = Field(default=None, ge=0.0, le=50.0)
    max_active_funds: Optional[int] = Field(default=None, ge=1, le=30)
    use_macro_tilt: Optional[bool] = None
    monthly_contribution_thb: Optional[float] = Field(default=None, ge=0.0)
    custom_weights_pct: Optional[Dict[str, float]] = None
    force_refresh_ai: bool = False


class AiFundSignalDTO(BaseModel):
    fund_code: str
    conviction_tilt_pct: float = Field(default=0.0, ge=-5.0, le=5.0)
    fx_alignment: Literal["favorable", "neutral", "unfavorable"] = "neutral"
    rationale: str = ""
    risk_flags: List[str] = Field(default_factory=list)
    evidence_refs: List[str] = Field(default_factory=list)


class PvdWeightAttributionDTO(BaseModel):
    saa_base_pct: float
    macro_tilt_pct: float
    ai_tilt_pct: float
    overlap_adjustment_pct: float
    risk_parity_adjustment_pct: float
    final_weight_pct: float
    summary_reason: str


class PvdFundRecommendationDTO(BaseModel):
    fund_code: str
    display_name: str
    proxy_symbol: Optional[str] = None
    asset_class: str
    region: str
    fx_hedged: str
    selection_mode: Literal["include", "lock", "exclude"]
    current_weight_pct: float
    current_value_thb: float
    recommended_weight_pct: float
    monthly_dca_weight_pct: float
    delta_weight_pct: float
    delta_value_thb: float
    monthly_dca_amount_thb: float
    action_code: str
    annualized_vol_pct: float
    is_vol_estimated: bool
    risk_contribution_pct: Optional[float] = None
    attribution: PvdWeightAttributionDTO
    ai_signal: Optional[AiFundSignalDTO] = None
    return_basis: Optional[Literal["TOTAL_RETURN", "NAV_PRICE_ONLY"]] = None
    dividend_data_quality: Literal["COMPLETE", "PARTIAL", "UNAVAILABLE"] = "UNAVAILABLE"
    dividend_note: Optional[str] = None


class PvdExposureSnapshotDTO(BaseModel):
    scope: Literal["total_wealth", "standalone"]
    total_evaluated_nav_thb: float
    pvd_volatility_pct: float
    hhi: float
    effective_funds_count: float
    equity_pct: float
    fixed_income_pct: float
    gold_pct: float
    sector_weights_pct: Dict[str, float] = Field(default_factory=dict)
    top_stock_weights_pct: Dict[str, float] = Field(default_factory=dict)
    crowded_sectors: List[str] = Field(default_factory=list)
    risk_contributions_pct: Dict[str, float] = Field(default_factory=dict)


class PvdDataReadinessDTO(BaseModel):
    has_investor_axis: bool = False
    has_macro_strategy: bool = False
    macro_regime: Optional[str] = None
    has_sector_rotation: bool = False
    external_portfolios_count: int = 0
    funds_with_look_through_count: int = 0
    funds_with_nav_history_count: int = 0
    equity_sidecars_matched_count: int = 0
    theses_matched_count: int = 0


class PvdExternalPortfolioMetaDTO(BaseModel):
    portfolio_id: str
    name: str
    nav_thb: float
    included: bool = True


class PvdRecommendationResponseDTO(BaseModel):
    portfolio_id: str
    mode: Literal["quant", "ai_assisted", "what_if"]
    evaluated_at: str
    state_hash: str
    is_valid: bool
    blocking_errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    data_readiness: PvdDataReadinessDTO
    available_external_portfolios: List[PvdExternalPortfolioMetaDTO] = Field(default_factory=list)
    active_share_pct: float
    switch_recommended: bool
    switch_reason: str
    recommendations: List[PvdFundRecommendationDTO] = Field(default_factory=list)
    existing_weights_pct: Dict[str, float] = Field(default_factory=dict)
    monthly_dca_weights_pct: Dict[str, float] = Field(default_factory=dict)
    quant_baseline_weights_pct: Optional[Dict[str, float]] = None
    before_exposure: PvdExposureSnapshotDTO
    after_exposure: PvdExposureSnapshotDTO
    ai_signals: Dict[str, AiFundSignalDTO] = Field(default_factory=dict)
    ai_summary: Optional[str] = None


class PvdAiSidecarRecord(BaseModel):
    portfolio_id: str
    state_hash: str
    generated_at: str
    ai_summary: str = ""
    signals: Dict[str, AiFundSignalDTO] = Field(default_factory=dict)
