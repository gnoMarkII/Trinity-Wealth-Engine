"""Application service for persisting Bank PVD Fund Menu & Plan Constraints.

Stores `pvd_plan_config` inside `PortfolioState` via `PortfolioUnitOfWork`
(no SQLite schema changes required).
"""
from __future__ import annotations

from typing import Dict, List, Literal

from core.portfolio_advisory.pvd_presets import (
    BBLAM_SINSA_PRESET,
    BBLAM_SINSA_PRESET_BY_CODE,
    infer_asset_class_and_region,
    infer_fx_hedge_mode,
)
from tools.portfolio.domain.errors import PortfolioNotFoundError
from tools.portfolio.domain.ledger_change import LedgerChange
from tools.portfolio.domain.models import _now_iso
from tools.portfolio.domain.pvd_plan_models import (
    PvdPlanConfig,
    PvdSelectableFundConfig,
)
from tools.portfolio.domain.validator import validate_portfolio_id
from tools.portfolio.ports.repository_port import PortfolioRepositoryPort


def _holding_to_selectable_fund(symbol: str, company_name: str | None) -> PvdSelectableFundConfig:
    code = symbol.strip().upper()
    preset = BBLAM_SINSA_PRESET_BY_CODE.get(code)
    if preset is not None:
        return PvdSelectableFundConfig(
            fund_code=preset.fund_code,
            display_name=preset.display_name,
            proxy_symbol=preset.proxy_symbol,
            asset_class=preset.asset_class,
            region=preset.region,
            fx_hedged=preset.fx_hedged,  # type: ignore[arg-type]
            selection_mode="include",
            risk_level=preset.risk_level,
        )

    display = (company_name or "").strip() or code
    asset_class, region, eq_ratio = infer_asset_class_and_region(f"{code} {display}")
    fx_hedged = infer_fx_hedge_mode(code, display, None, asset_class)
    return PvdSelectableFundConfig(
        fund_code=code,
        display_name=display,
        proxy_symbol=None,
        asset_class=asset_class,
        region=region,
        fx_hedged=fx_hedged,  # type: ignore[arg-type]
        selection_mode="include",
        equity_ratio_override=eq_ratio,
    )


class PvdPlanService:
    """Manages per-portfolio Bank PVD Fund Menu & Constraints through PortfolioUnitOfWork."""

    def __init__(self, repo: PortfolioRepositoryPort) -> None:
        self.repo = repo

    def get_plan_config(self, portfolio_id: str = "default") -> PvdPlanConfig:
        pid = validate_portfolio_id(portfolio_id)
        if not self.repo.portfolio_exists(pid):
            raise PortfolioNotFoundError(f"ไม่พบพอร์ตไอดี '{pid}' ในระบบ")
        state = self.repo.load_state(pid)
        if state.pvd_plan_config is not None:
            return state.pvd_plan_config
        return PvdPlanConfig()

    def save_plan_config(self, config: PvdPlanConfig, portfolio_id: str = "default") -> PvdPlanConfig:
        pid = validate_portfolio_id(portfolio_id)
        if not self.repo.portfolio_exists(pid):
            raise PortfolioNotFoundError(f"ไม่พบพอร์ตไอดี '{pid}' ในระบบ")

        # Deduplicate fund codes preserving order
        deduped: Dict[str, PvdSelectableFundConfig] = {}
        for item in config.funds:
            deduped[item.fund_code] = item

        normalized = PvdPlanConfig(
            schema_version=config.schema_version,
            plan_name=config.plan_name.strip(),
            updated_at=_now_iso(),
            funds=list(deduped.values()),
            constraints=config.constraints,
        )

        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            state.pvd_plan_config = normalized
            uow.commit(state, LedgerChange(kind="unchanged"))
        return normalized

    def seed_plan_config(
        self,
        portfolio_id: str = "default",
        preset: Literal["statement", "bblam_sinsa", "both"] = "both",
        overwrite: bool = False,
    ) -> PvdPlanConfig:
        pid = validate_portfolio_id(portfolio_id)
        if not self.repo.portfolio_exists(pid):
            raise PortfolioNotFoundError(f"ไม่พบพอร์ตไอดี '{pid}' ในระบบ")

        with self.repo.unit_of_work(pid) as uow:
            state = uow.load_state()
            existing_cfg = state.pvd_plan_config or PvdPlanConfig()
            by_code: Dict[str, PvdSelectableFundConfig] = (
                {} if overwrite else {f.fund_code: f for f in existing_cfg.funds}
            )
            ordered_codes: List[str] = list(by_code.keys())

            if preset in ("statement", "both"):
                for h in state.holdings:
                    sym = (h.symbol or "").strip().upper()
                    is_pvd = (h.asset_type or "").strip().upper() == "PVD" or sym.startswith("PVD_")
                    if not is_pvd or getattr(h, "status", "active") == "archived":
                        continue
                    if sym not in by_code:
                        by_code[sym] = _holding_to_selectable_fund(sym, h.company_name)
                        ordered_codes.append(sym)

            if preset in ("bblam_sinsa", "both"):
                for p in BBLAM_SINSA_PRESET:
                    if p.fund_code not in by_code:
                        by_code[p.fund_code] = PvdSelectableFundConfig(
                            fund_code=p.fund_code,
                            display_name=p.display_name,
                            proxy_symbol=p.proxy_symbol,
                            asset_class=p.asset_class,
                            region=p.region,
                            fx_hedged=p.fx_hedged,  # type: ignore[arg-type]
                            selection_mode="include",
                            risk_level=p.risk_level,
                        )
                        ordered_codes.append(p.fund_code)

            updated = PvdPlanConfig(
                schema_version=existing_cfg.schema_version,
                plan_name=existing_cfg.plan_name or ("BBLAM SINSA PVD" if preset in ("bblam_sinsa", "both") else ""),
                updated_at=_now_iso(),
                funds=[by_code[c] for c in ordered_codes],
                constraints=existing_cfg.constraints,
            )
            state.pvd_plan_config = updated
            uow.commit(state, LedgerChange(kind="unchanged"))
        return updated
