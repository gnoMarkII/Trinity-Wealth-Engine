"""Pydantic contracts for persisted Bank PVD Fund Menu & Plan Constraints.

Stored inside `PortfolioState.pvd_plan_config` via `PortfolioUnitOfWork`
(no SQLite schema changes required).
"""
from __future__ import annotations

from decimal import Decimal
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PvdSelectableFundConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    fund_code: str
    display_name: str
    proxy_symbol: Optional[str] = None
    asset_class: str = "EQUITY_GLOBAL"
    region: str = "Global"
    fx_hedged: Literal["hedged", "unhedged", "thb", "unknown"] = "unknown"
    selection_mode: Literal["include", "lock", "exclude"] = "include"
    locked_weight_pct: Optional[Decimal] = Field(default=None, ge=Decimal("0"), le=Decimal("100"))
    min_weight_pct: Decimal = Field(default=Decimal("0"), ge=Decimal("0"), le=Decimal("100"))
    max_weight_pct: Decimal = Field(default=Decimal("100"), ge=Decimal("0"), le=Decimal("100"))
    exclude_reason: Optional[str] = None
    expense_ratio_pct: Optional[Decimal] = Field(default=None, ge=Decimal("0"), le=Decimal("10"))
    risk_level: Optional[int] = Field(default=None, ge=1, le=8)
    equity_ratio_override: Optional[Decimal] = Field(default=None, ge=Decimal("0"), le=Decimal("1"))

    @field_validator("fund_code", mode="before")
    @classmethod
    def _normalize_fund_code(cls, v: object) -> str:
        clean = str(v or "").strip().upper()
        if not clean:
            raise ValueError("fund_code must not be empty")
        return clean

    @field_validator("proxy_symbol", mode="before")
    @classmethod
    def _normalize_proxy_symbol(cls, v: object) -> Optional[str]:
        if v is None:
            return None
        clean = str(v).strip().upper()
        return clean or None


class PvdPlanConstraintsConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    step_size_pct: Decimal = Field(default=Decimal("1"), gt=Decimal("0"), le=Decimal("50"))
    default_scope: Literal["total_wealth", "standalone"] = "total_wealth"
    default_strategy: Literal["macro_tilted", "strategic_core", "risk_parity"] = "macro_tilted"
    risk_profile: Literal["axis", "conservative", "balanced", "growth", "aggressive"] = "axis"
    included_portfolio_ids: Optional[List[str]] = None
    min_active_weight_pct: Decimal = Field(default=Decimal("5"), ge=Decimal("0"), le=Decimal("50"))
    max_active_funds: Optional[int] = Field(default=5, ge=1, le=30)
    use_macro_tilt: bool = True
    switch_quota_per_year: Optional[int] = Field(default=None, ge=0, le=50)
    min_switch_drift_pct: Decimal = Field(default=Decimal("5"), ge=Decimal("0"), le=Decimal("100"))
    monthly_contribution_thb: Decimal = Field(default=Decimal("0"), ge=Decimal("0"))


class PvdPlanConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: int = 1
    plan_name: str = ""
    updated_at: Optional[str] = None
    funds: List[PvdSelectableFundConfig] = Field(default_factory=list)
    constraints: PvdPlanConstraintsConfig = Field(default_factory=PvdPlanConstraintsConfig)
