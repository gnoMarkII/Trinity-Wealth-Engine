"""PVD Allocation Advisor Application Service.

Architecture Layer: application/portfolio/ (Use Cases & Orchestration)
Adheres strictly to Hexagonal Architecture (AST rules):
- Depends exclusively on protocol ports, pure core domain modules, and DTO schemas.
- Never imports concrete adapters or performs direct filesystem I/O.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import logging
from typing import Any, Dict, List, Literal, Optional, Tuple

from application.portfolio.advisory_ports import MacroContextReaderPort
from application.portfolio.pvd_ports import (
    PvdAiSignalAnalystPort,
    PvdFundDataPort,
    PvdInvestorAxisReaderPort,
    PvdMultiPortfolioReaderPort,
    PvdPlanConfigPort,
    PvdResearchIntelReaderPort,
    PvdSidecarPort,
)
from core.equity_analytics.analysis_view import AnalysisView
from core.portfolio.fund_performance_calculator import build_fund_return_series
from core.portfolio.fund_performance_models import FundFacts, FundReturnSeries
from core.portfolio.look_through_calculator import LookThroughCalculator
from core.portfolio.look_through_models import (
    FundConstituentHolding,
    FundConstituentSector,
    FundConstituentsDomain,
)
from core.portfolio.sector_taxonomy import COOP_SECTOR
from core.portfolio_advisory.pvd_allocator import (
    build_dividend_warnings,
    compute_nav_risk_metrics,
    describe_dividend_gap,
    evaluate_custom_pvd_weights,
    optimize_pvd_allocation,
    trim_fund_return_series,
)
from core.portfolio_advisory.pvd_models import (
    AiFundSignal,
    PvdExposureSnapshot,
    PvdFundMetrics,
    PvdFundSpec,
    PvdOptimizationInput,
    PvdOptimizationResult,
)
from core.portfolio_advisory.pvd_presets import (
    BBLAM_SINSA_PRESET_BY_CODE,
    DEFAULT_ASSET_CLASS_EXPENSE_RATIO_PCT,
    DEFAULT_ASSET_CLASS_VOL_PCT,
    KNOWN_PVD_EXPENSE_RATIO_PCT,
    expand_pvd_search_queries,
    infer_asset_class_and_region,
    infer_fx_hedge_mode,
    match_known_pvd_subfunds,
    parse_bulk_fund_lines,
)
from schemas.pvd_allocation_schemas import (
    AiFundSignalDTO,
    PvdAiSidecarRecord,
    PvdBulkParseResponseDTO,
    PvdDataReadinessDTO,
    PvdExposureSnapshotDTO,
    PvdExternalPortfolioMetaDTO,
    PvdFundRecommendationDTO,
    PvdFundSearchItemDTO,
    PvdPlanConfigDTO,
    PvdPlanConstraintsDTO,
    PvdRecommendationResponseDTO,
    PvdRecommendRequestDTO,
    PvdSelectableFundDTO,
    PvdWeightAttributionDTO,
)
from tools.portfolio.domain.pvd_plan_models import (
    PvdPlanConfig,
    PvdPlanConstraintsConfig,
    PvdSelectableFundConfig,
)
from core.portfolio.security_identity import with_thai_suffix

log = logging.getLogger(__name__)

_RETURN_LOOKBACK_DAYS = 756
_FUND_FETCH_WORKERS = 4


def _to_dec(val: Any, default: Decimal = Decimal("0")) -> Decimal:
    if val is None or isinstance(val, bool):
        return default
    try:
        d = Decimal(str(val))
        return d if d.is_finite() else default
    except Exception:
        return default


def _config_to_dto(cfg: PvdPlanConfig) -> PvdPlanConfigDTO:
    return PvdPlanConfigDTO(
        schema_version=cfg.schema_version,
        plan_name=cfg.plan_name,
        updated_at=cfg.updated_at,
        funds=[
            PvdSelectableFundDTO(
                fund_code=f.fund_code,
                display_name=f.display_name,
                proxy_symbol=f.proxy_symbol,
                asset_class=f.asset_class,
                region=f.region,
                fx_hedged=f.fx_hedged,
                selection_mode=f.selection_mode,
                locked_weight_pct=float(f.locked_weight_pct) if f.locked_weight_pct is not None else None,
                min_weight_pct=float(f.min_weight_pct),
                max_weight_pct=float(f.max_weight_pct),
                exclude_reason=f.exclude_reason,
                expense_ratio_pct=float(f.expense_ratio_pct) if f.expense_ratio_pct is not None else None,
                risk_level=f.risk_level,
                equity_ratio_override=float(f.equity_ratio_override) if f.equity_ratio_override is not None else None,
            )
            for f in cfg.funds
        ],
        constraints=PvdPlanConstraintsDTO(
            step_size_pct=float(cfg.constraints.step_size_pct),
            default_scope=cfg.constraints.default_scope,
            default_strategy=cfg.constraints.default_strategy,
            risk_profile=cfg.constraints.risk_profile,
            included_portfolio_ids=cfg.constraints.included_portfolio_ids,
            min_active_weight_pct=float(cfg.constraints.min_active_weight_pct),
            max_active_funds=cfg.constraints.max_active_funds,
            use_macro_tilt=cfg.constraints.use_macro_tilt,
            switch_quota_per_year=cfg.constraints.switch_quota_per_year,
            min_switch_drift_pct=float(cfg.constraints.min_switch_drift_pct),
            monthly_contribution_thb=float(cfg.constraints.monthly_contribution_thb),
        ),
    )


def _dto_to_config(dto: PvdPlanConfigDTO) -> PvdPlanConfig:
    return PvdPlanConfig(
        schema_version=dto.schema_version,
        plan_name=dto.plan_name,
        updated_at=dto.updated_at,
        funds=[
            PvdSelectableFundConfig(
                fund_code=f.fund_code,
                display_name=f.display_name,
                proxy_symbol=f.proxy_symbol,
                asset_class=f.asset_class,
                region=f.region,
                fx_hedged=f.fx_hedged,
                selection_mode=f.selection_mode,
                locked_weight_pct=_to_dec(f.locked_weight_pct) if f.locked_weight_pct is not None else None,
                min_weight_pct=_to_dec(f.min_weight_pct, Decimal("0")),
                max_weight_pct=_to_dec(f.max_weight_pct, Decimal("100")),
                exclude_reason=f.exclude_reason,
                expense_ratio_pct=_to_dec(f.expense_ratio_pct) if f.expense_ratio_pct is not None else None,
                risk_level=f.risk_level,
                equity_ratio_override=_to_dec(f.equity_ratio_override) if f.equity_ratio_override is not None else None,
            )
            for f in dto.funds
        ],
        constraints=PvdPlanConstraintsConfig(
            step_size_pct=_to_dec(dto.constraints.step_size_pct, Decimal("1")),
            default_scope=dto.constraints.default_scope,
            default_strategy=dto.constraints.default_strategy,
            risk_profile=dto.constraints.risk_profile,
            included_portfolio_ids=dto.constraints.included_portfolio_ids,
            min_active_weight_pct=_to_dec(dto.constraints.min_active_weight_pct, Decimal("5")),
            max_active_funds=dto.constraints.max_active_funds,
            use_macro_tilt=dto.constraints.use_macro_tilt,
            switch_quota_per_year=dto.constraints.switch_quota_per_year,
            min_switch_drift_pct=_to_dec(dto.constraints.min_switch_drift_pct, Decimal("5")),
            monthly_contribution_thb=_to_dec(dto.constraints.monthly_contribution_thb, Decimal("0")),
        ),
    )


def _exposure_to_dto(exp: PvdExposureSnapshot) -> PvdExposureSnapshotDTO:
    return PvdExposureSnapshotDTO(
        scope=exp.scope,
        total_evaluated_nav_thb=float(exp.total_evaluated_nav_thb),
        pvd_volatility_pct=float(exp.pvd_volatility_pct),
        hhi=float(exp.hhi),
        effective_funds_count=float(exp.effective_funds_count),
        equity_pct=float(exp.equity_pct),
        fixed_income_pct=float(exp.fixed_income_pct),
        gold_pct=float(exp.gold_pct),
        sector_weights_pct={k: float(v) for k, v in exp.sector_weights_pct.items()},
        top_stock_weights_pct={k: float(v) for k, v in exp.top_stock_weights_pct.items()},
        crowded_sectors=list(exp.crowded_sectors),
        risk_contributions_pct={k: float(v) for k, v in exp.risk_contributions_pct.items()},
    )


def _to_domain_constituents(raw: Any) -> FundConstituentsDomain:
    return FundConstituentsDomain(
        fund_id=getattr(raw, "fund_id", ""),
        symbol=getattr(raw, "symbol", ""),
        as_of_date=getattr(raw, "as_of_date", ""),
        master_fund_name=getattr(raw, "master_fund_name", None),
        master_fund_ticker=getattr(raw, "master_fund_ticker", None),
        top_holdings=[
            FundConstituentHolding(
                name=getattr(h, "name", ""),
                percent=_to_dec(getattr(h, "percent", 0)),
                ticker=getattr(h, "ticker", None),
                asset_type=getattr(h, "asset_type", "EQUITY"),
            )
            for h in getattr(raw, "top_holdings", []) or []
        ],
        sector_breakdown=[
            FundConstituentSector(
                sector_name_th=getattr(s, "sector_name_th", ""),
                sector_name_en=getattr(s, "sector_name_en", ""),
                percent=_to_dec(getattr(s, "percent", 0)),
            )
            for s in getattr(raw, "sector_breakdown", []) or []
        ],
        asset_allocation={
            str(k): _to_dec(v) for k, v in (getattr(raw, "asset_allocation", {}) or {}).items()
        },
        is_curated=bool(getattr(raw, "is_curated", False)),
        source_date=getattr(raw, "as_of_date", None),
    )


def _is_emergency_reserve_portfolio(name: str, portfolio_id: str, meta: Any = None) -> bool:
    """Return True for ring-fenced emergency reserve / liquidity portfolios excluded from Total-Wealth by default."""
    parts = [name or "", portfolio_id or ""]
    if meta is not None:
        if isinstance(meta, dict):
            parts.extend([str(meta.get("purpose") or ""), str(meta.get("category") or "")])
        else:
            parts.extend([str(getattr(meta, "purpose", "") or ""), str(getattr(meta, "category", "") or "")])
    combined = " ".join(parts).casefold()
    return ("ฉุกเฉิน" in combined) or ("emergency" in combined)


def _extract_axis_asset_targets(axis_snap: Optional[Dict[str, Any]]) -> Optional[Dict[str, Decimal]]:
    if not axis_snap or not isinstance(axis_snap, dict):
        return None
    rows = axis_snap.get("allocation_rows")
    if not isinstance(rows, list) or not rows:
        return None

    gold_cat_kw = ("GOLD", "ทอง", "COMMODIT")
    fixed_cat_kw = ("BOND", "FIXED", "CASH", "MONEY MARKET", "ตราสารหนี้", "เงินสด", "ตลาดเงิน", "พันธบัตร")
    equity_cat_kw = ("EQUITY", "STOCK", "SHARE", "REIT", "INFRA", "INDEX", "ETF", "หุ้น", "อสังหา", "โครงสร้างพื้นฐาน")
    gold_desc_kw = ("GOLD", "ทอง", "COMMODIT", "ALTERNATIVE")
    fixed_desc_kw = ("BOND", "FIXED", "CASH", "INCOME", "RESERVE", "DEFENSIVE", "ตราสารหนี้", "เงินสด", "ตลาดเงิน")

    eq = Decimal("0")
    fx = Decimal("0")
    gd = Decimal("0")
    for row in rows:
        if not isinstance(row, dict):
            continue
        cat = str(row.get("category_name") or row.get("category") or "").upper()
        desc = str(row.get("role_description") or "").upper()
        pct = _to_dec(row.get("target_percent"))
        if pct <= Decimal("0"):
            continue
        if any(k in cat for k in gold_cat_kw):
            gd += pct
        elif any(k in cat for k in fixed_cat_kw):
            fx += pct
        elif any(k in cat for k in equity_cat_kw):
            eq += pct
        elif any(k in desc for k in gold_desc_kw):
            gd += pct
        elif any(k in desc for k in fixed_desc_kw):
            fx += pct
        else:
            eq += pct

    tot = eq + fx + gd
    if tot <= Decimal("0"):
        return None
    return {"equity": eq, "fixed": fx, "gold": gd}


def _extract_macro_context(
    macro_strategy: Optional[Any],
    sector_rotation: Optional[Any],
) -> Tuple[Optional[str], List[str], List[str], Dict[str, Decimal], Optional[str]]:
    regime: Optional[str] = None
    leading: List[str] = []
    lagging: List[str] = []
    region_scores: Dict[str, Decimal] = {}
    fx_view: Optional[str] = None

    if macro_strategy is not None:
        if isinstance(macro_strategy, dict):
            regime = macro_strategy.get("overall_regime") or macro_strategy.get("regime_name")
            sa = macro_strategy.get("sector_analysis") or {}
            leading.extend(sa.get("leading_sectors") or [])
            lagging.extend(sa.get("lagging_sectors") or [])
            fx_text = json.dumps(macro_strategy.get("fx_stance") or macro_strategy.get("currency_outlook") or "", ensure_ascii=False).upper()
            reg_evals = (
                macro_strategy.get("regional_assessments")
                or macro_strategy.get("regional_evaluations")
                or macro_strategy.get("region_scores")
                or {}
            )
        else:
            regime = getattr(macro_strategy, "overall_regime", None) or getattr(macro_strategy, "regime_name", None)
            sa = getattr(macro_strategy, "sector_analysis", None)
            if sa is not None:
                leading.extend(getattr(sa, "leading_sectors", []) or [])
                lagging.extend(getattr(sa, "lagging_sectors", []) or [])
            fx_raw = getattr(macro_strategy, "fx_stance", None) or getattr(macro_strategy, "currency_outlook", None) or ""
            fx_text = str(fx_raw).upper()
            reg_evals = (
                getattr(macro_strategy, "regional_assessments", None)
                or getattr(macro_strategy, "regional_evaluations", None)
                or getattr(macro_strategy, "region_scores", None)
                or {}
            )

        if any(k in fx_text for k in ("WEAK THB", "THB WEAK", "USD STRONG", "LONG USD", "บาทอ่อน")):
            fx_view = "thb_weakening"
        elif any(k in fx_text for k in ("STRONG THB", "THB STRONG", "USD WEAK", "บาทแข็ง")):
            fx_view = "thb_strengthening"

        if isinstance(reg_evals, dict):
            for reg_name, val in reg_evals.items():
                if isinstance(val, dict):
                    raw_gs = val.get("growth_score")
                    if raw_gs is None:
                        continue
                    g_s = _to_dec(raw_gs, Decimal("0"))
                else:
                    if val is None:
                        continue
                    g_s = _to_dec(val, Decimal("0"))
                region_scores[str(reg_name)] = g_s

    if sector_rotation is not None:
        rows = sector_rotation.get("rows", []) if isinstance(sector_rotation, dict) else (getattr(sector_rotation, "rows", []) or [])
        for r in rows:
            t = str(r.get("ticker", "") if isinstance(r, dict) else getattr(r, "ticker", "")).upper()
            q = str(
                (r.get("quadrant") if isinstance(r, dict) else getattr(r, "quadrant", None))
                or ""
            ).upper()
            if q == "LEADING" and t and t not in leading:
                leading.append(t)
            elif q == "LAGGING" and t and t not in lagging:
                lagging.append(t)

    return regime, leading, lagging, region_scores, fx_view


def _ai_context(
    portfolio_id: str, opt_input: PvdOptimizationInput, readiness: PvdDataReadinessDTO,
    quant_baseline_weights: Dict[str, float], theses: Dict[str, Any], news_items: List[Dict[str, Any]],
    matched_sidecars: Dict[str, AnalysisView],
) -> Dict[str, Any]:
    # Build compact, structured context payload for AI Signal Analyst
    funds_payload = []
    for f in opt_input.funds:
        if f.selection_mode == "exclude":
            continue
        m = opt_input.metrics_by_code.get(f.fund_code, PvdFundMetrics(f.fund_code))
        top_tk_list = [
            tk for tk, _ in sorted(m.top_stock_weights_pct.items(), key=lambda x: -x[1])[:5]
        ]
        fund_intel = []
        for tk in top_tk_list:
            sc = matched_sidecars.get(tk)
            th = theses.get(tk)
            if sc or th:
                fund_intel.append({
                    "ticker": tk,
                    "conviction_score": float(sc.core_conviction) if sc and sc.core_conviction is not None else None,
                    "price_stage": sc.price_stage if sc else None,
                    "upside_12m_pct": float(sc.upside_12m_pct) if sc and sc.upside_12m_pct is not None else None,
                    "thesis_summary": th[:2] if isinstance(th, list) else th,
                })
        resolved_ter = (
            f.expense_ratio_pct
            if f.expense_ratio_pct is not None
            else KNOWN_PVD_EXPENSE_RATIO_PCT.get(
                f.fund_code.strip().upper(),
                DEFAULT_ASSET_CLASS_EXPENSE_RATIO_PCT.get(f.asset_class, Decimal("1.00")),
            )
        )
        funds_payload.append({
            "fund_code": f.fund_code,
            "display_name": f.display_name,
            "proxy_symbol": f.proxy_symbol,
            "asset_class": f.asset_class,
            "region": f.region,
            "fx_hedged": f.fx_hedged,
            "selection_mode": f.selection_mode,
            "current_weight_pct": float(m.current_weight_pct),
            "quant_baseline_weight_pct": quant_baseline_weights.get(f.fund_code, 0.0),
            "annualized_vol_pct": float(m.annualized_vol_pct),
            "return_multi_year_pct": float(m.return_multi_year_pct) if m.return_multi_year_pct is not None else None,
            "return_1y_pct": float(m.return_1y_pct) if m.return_1y_pct is not None else None,
            "max_drawdown_pct": float(m.max_drawdown_pct) if m.max_drawdown_pct is not None else None,
            "return_basis": m.return_basis,
            "dividend_data_quality": m.dividend_data_quality,
            "expense_ratio_pct": float(resolved_ter),
            "top_sectors": {k: float(v) for k, v in list(m.sector_weights_pct.items())[:5]},
            "top_holdings_intel": fund_intel,
        })

    context_payload = {
        "portfolio_id": portfolio_id,
        "scope": opt_input.scope,
        "strategy": opt_input.strategy,
        "risk_profile": opt_input.risk_profile,
        "axis_asset_targets": (
            {k: float(v) for k, v in opt_input.axis_asset_targets.items()}
            if opt_input.axis_asset_targets
            else None
        ),
        "macro_regime": opt_input.macro_regime,
        "macro_fx_view": opt_input.macro_fx_view,
        "macro_leading_sectors": opt_input.macro_leading_sectors[:6],
        "macro_lagging_sectors": opt_input.macro_lagging_sectors[:6],
        "macro_region_scores": {k: float(v) for k, v in opt_input.macro_region_scores.items()},
        "pvd_total_nav_thb": float(opt_input.pvd_total_nav_thb),
        "external_nav_thb": float(opt_input.external_nav_thb),
        "external_asset_class_weights_pct": {
            k: float(v) for k, v in opt_input.external_asset_class_weights_pct.items()
        },
        "external_crowded_sectors": {
            k: float(v) for k, v in opt_input.external_sector_weights_pct.items() if v >= Decimal("20")
        },
        "has_investor_axis": readiness.has_investor_axis,
        "recent_news": news_items[:6],
        "funds": funds_payload,
    }
    return context_payload


def _selectable_funds(pvd_state: Any, plan_cfg: Any) -> List[PvdSelectableFundConfig]:
    # In-memory auto-seed fallback if user hasn't explicitly configured a menu yet
    funds_cfg = list(plan_cfg.funds)
    if not funds_cfg:
        for h in getattr(pvd_state, "holdings", []) or []:
            sym = str(getattr(h, "symbol", "")).strip().upper()
            at = str(getattr(h, "asset_type", "")).strip().upper()
            if (at == "PVD" or sym.startswith("PVD_")) and getattr(h, "status", "active") == "active":
                preset = BBLAM_SINSA_PRESET_BY_CODE.get(sym)
                if preset is not None:
                    funds_cfg.append(
                        PvdSelectableFundConfig(
                            fund_code=preset.fund_code,
                            display_name=preset.display_name,
                            proxy_symbol=preset.proxy_symbol,
                            asset_class=preset.asset_class,
                            region=preset.region,
                            fx_hedged=preset.fx_hedged,  # type: ignore[arg-type]
                            selection_mode="include",
                            risk_level=preset.risk_level,
                        )
                    )
                else:
                    display = str(getattr(h, "company_name", "") or sym).strip()
                    ac, reg, eq_r = infer_asset_class_and_region(f"{sym} {display}")
                    funds_cfg.append(
                        PvdSelectableFundConfig(
                            fund_code=sym,
                            display_name=display,
                            proxy_symbol=None,
                            asset_class=ac,
                            region=reg,
                            fx_hedged=infer_fx_hedge_mode(sym, display, None, ac),  # type: ignore[arg-type]
                            selection_mode="include",
                            equity_ratio_override=eq_r,
                        )
                    )
    return funds_cfg


def _current_values(pvd_state: Any) -> Tuple[Dict[str, Decimal], Decimal]:
    # Current PVD holdings map
    holdings = getattr(pvd_state, "holdings", []) or []
    pvd_vals: Dict[str, Decimal] = {}
    pvd_total_nav = Decimal("0")
    for h in holdings:
        if getattr(h, "status", "active") != "active":
            continue
        sym = str(getattr(h, "symbol", "")).strip().upper()
        val = _to_dec(getattr(h, "market_value_thb", 0))
        if val > Decimal("0") and (str(getattr(h, "asset_type", "")).upper() == "PVD" or sym.startswith("PVD_")):
            pvd_vals[sym] = pvd_vals.get(sym, Decimal("0")) + val
            pvd_total_nav += val

    if pvd_total_nav <= Decimal("0"):
        pvd_total_nav = _to_dec(getattr(getattr(pvd_state, "summary", None), "total_value_thb", 0))
    return pvd_vals, pvd_total_nav


def _describe_funds(
    funds_cfg: List[PvdSelectableFundConfig], pvd_vals: Dict[str, Decimal], pvd_total_nav: Decimal,
    returns_by_symbol: Dict[str, Any], constituents_by_code: Dict[str, Any], nav_metrics_map: Dict[str, Any],
) -> Tuple[List[PvdFundSpec], Dict[str, PvdFundMetrics], set[str]]:
    """Settings and measured figures of every fund, and the shares found inside them."""
    fund_specs: List[PvdFundSpec] = []
    metrics_by_code: Dict[str, PvdFundMetrics] = {}
    all_top_tickers: set[str] = set()

    for f in funds_cfg:
        code = f.fund_code
        cur_val = pvd_vals.get(code, Decimal("0"))
        cur_w = ((cur_val / pvd_total_nav) * Decimal("100")).quantize(Decimal("0.01")) if pvd_total_nav > Decimal("0") else Decimal("0")

        const_data = constituents_by_code.get(code)
        sec_weights: Dict[str, Decimal] = {}
        stock_weights: Dict[str, Decimal] = {}
        alloc_pct: Dict[str, Decimal] = {}
        if const_data:
            for s in getattr(const_data, "sector_breakdown", []) or []:
                s_en = str(getattr(s, "sector_name_en", "") or "").strip()
                if s_en:
                    sec_weights[s_en] = sec_weights.get(s_en, Decimal("0")) + _to_dec(getattr(s, "percent", 0))
            for h_item in getattr(const_data, "top_holdings", []) or []:
                tk = str(getattr(h_item, "ticker", "") or "").strip().upper()
                if tk:
                    stock_weights[tk] = stock_weights.get(tk, Decimal("0")) + _to_dec(getattr(h_item, "percent", 0))
                    all_top_tickers.add(tk)
            alloc_pct = {
                str(k): _to_dec(v) for k, v in (getattr(const_data, "asset_allocation", {}) or {}).items()
            }

        nav_m = nav_metrics_map.get(code)
        returns, dividend_note = returns_by_symbol[f.proxy_symbol or code] if nav_m else (None, None)
        if nav_m and nav_m.get("annualized_vol_pct") is not None:
            ann_vol = nav_m["annualized_vol_pct"]
            is_est = False
            mdd = nav_m.get("max_drawdown_pct")
            r1y = nav_m.get("return_1y_pct")
            r_multi = nav_m.get("return_multi_year_pct")
            obs = int(nav_m.get("observations") or 0)
        else:
            ann_vol = DEFAULT_ASSET_CLASS_VOL_PCT.get(f.asset_class, Decimal("14.5"))
            is_est = True
            mdd = None
            r1y = None
            r_multi = None
            obs = 0

        fund_specs.append(
            PvdFundSpec(
                fund_code=code,
                display_name=f.display_name,
                proxy_symbol=f.proxy_symbol,
                asset_class=f.asset_class,
                region=f.region,
                fx_hedged=f.fx_hedged,
                selection_mode=f.selection_mode,
                locked_weight_pct=f.locked_weight_pct,
                min_weight_pct=f.min_weight_pct,
                max_weight_pct=f.max_weight_pct,
                exclude_reason=f.exclude_reason,
                expense_ratio_pct=f.expense_ratio_pct,
                risk_level=f.risk_level,
                equity_ratio_override=f.equity_ratio_override,
            )
        )
        metrics_by_code[code] = PvdFundMetrics(
            fund_code=code,
            current_weight_pct=cur_w,
            current_value_thb=cur_val,
            annualized_vol_pct=ann_vol,  # type: ignore[arg-type]
            is_vol_estimated=is_est,
            max_drawdown_pct=mdd,
            return_1y_pct=r1y,
            return_multi_year_pct=r_multi,
            sector_weights_pct=sec_weights,
            top_stock_weights_pct=stock_weights,
            asset_allocation_pct=alloc_pct,
            has_look_through=bool(const_data),
            nav_observations=obs,
            return_basis=returns.return_basis if returns else None,
            dividend_data_quality=returns.dividend_data_quality if returns else "UNAVAILABLE",
            dividend_note=dividend_note,
        )
    return fund_specs, metrics_by_code, all_top_tickers


def _other_wealth_exposure(
    scope: str, all_top_tickers: set[str], ext_holdings_all: List[Any],
    ext_fund_constituents: Dict[str, FundConstituentsDomain], ext_nav_total: Decimal,
) -> Tuple[Dict[str, Decimal], Dict[str, Decimal], Dict[str, Decimal]]:
    """What the other portfolios hold by kind of asset, sector and share."""
    ext_asset_weights: Dict[str, Decimal] = {}
    ext_sectors: Dict[str, Decimal] = {}
    ext_stocks: Dict[str, Decimal] = {}
    if scope == "total_wealth" and ext_holdings_all and ext_nav_total > Decimal("0"):
        lt_report = LookThroughCalculator.calculate(
            holdings=ext_holdings_all,
            fund_constituents_map=ext_fund_constituents,
            total_nav_thb=ext_nav_total,
            portfolio_id="__external_wealth__",
        )
        eq_ext = Decimal("0")
        fi_ext = Decimal("0")
        gd_ext = Decimal("0")
        for sec_item in lt_report.sector_exposure:
            # Cooperative shares keep their value like a deposit; the allocator knows them as fixed income
            sec_name = "Fixed Income" if sec_item.sector_name == COOP_SECTOR else sec_item.sector_name
            ext_sectors[sec_name] = ext_sectors.get(sec_name, Decimal("0")) + sec_item.weight_pct
            sec_up = sec_name.strip().upper()
            if sec_up in ("GOLD", "COMMODITIES"):
                gd_ext += sec_item.weight_pct
            elif sec_up in ("FIXED INCOME", "CASH", "CASH / LIQUIDITY", "BOND", "BONDS"):
                fi_ext += sec_item.weight_pct
            else:
                eq_ext += sec_item.weight_pct
        tot_ext = eq_ext + fi_ext + gd_ext
        if tot_ext > Decimal("0"):
            ext_asset_weights = {
                "equity": ((eq_ext / tot_ext) * Decimal("100")).quantize(Decimal("0.01")),
                "fixed": ((fi_ext / tot_ext) * Decimal("100")).quantize(Decimal("0.01")),
                "gold": ((gd_ext / tot_ext) * Decimal("100")).quantize(Decimal("0.01")),
            }
        for stk_item in lt_report.holdings_exposure:
            ext_stocks[stk_item.ticker.upper()] = stk_item.total_weight_pct
            all_top_tickers.add(stk_item.ticker.upper())
    return ext_asset_weights, ext_sectors, ext_stocks


class PvdAllocationService:
    """Orchestrates Bank PVD Fund Menu management, Quant optimization, and AI-Assisted signal integration."""

    def __init__(
        self,
        *,
        plan_config_port: PvdPlanConfigPort,
        portfolio_reader: PvdMultiPortfolioReaderPort,
        fund_data_port: PvdFundDataPort,
        macro_reader: MacroContextReaderPort,
        axis_reader: Optional[PvdInvestorAxisReaderPort] = None,
        intel_reader: Optional[PvdResearchIntelReaderPort] = None,
        ai_analyst: Optional[PvdAiSignalAnalystPort] = None,
        sidecar_port: Optional[PvdSidecarPort] = None,
    ) -> None:
        self._plan_port = plan_config_port
        self._portfolio_reader = portfolio_reader
        self._fund_port = fund_data_port
        self._macro_reader = macro_reader
        self._axis_reader = axis_reader
        self._intel_reader = intel_reader
        self._ai_analyst = ai_analyst
        self._sidecar_port = sidecar_port

    # ------------------------------------------------------------------
    # Menu & Discovery
    # ------------------------------------------------------------------

    def get_menu(self, portfolio_id: str = "default") -> PvdPlanConfigDTO:
        return _config_to_dto(self._plan_port.get_plan_config(portfolio_id=portfolio_id))

    def save_menu(self, dto: PvdPlanConfigDTO, portfolio_id: str = "default") -> PvdPlanConfigDTO:
        cfg = _dto_to_config(dto)
        saved = self._plan_port.save_plan_config(cfg, portfolio_id=portfolio_id)
        return _config_to_dto(saved)

    def seed_menu(
        self,
        portfolio_id: str = "default",
        preset: Literal["statement", "bblam_sinsa", "both"] = "both",
        overwrite: bool = False,
    ) -> PvdPlanConfigDTO:
        seeded = self._plan_port.seed_plan_config(
            portfolio_id=portfolio_id,
            preset=preset,
            overwrite=overwrite,
        )
        return _config_to_dto(seeded)

    def _to_search_item_dto(self, raw_item: Dict[str, str]) -> PvdFundSearchItemDTO:
        sym = str(raw_item.get("symbol") or "").strip().upper()
        name = str(raw_item.get("name") or sym).strip()
        fid = str(raw_item.get("fund_id") or "")
        asset_class, region, eq_ratio = infer_asset_class_and_region(f"{sym} {name}")
        fx_hedged = infer_fx_hedge_mode(sym, name, sym, asset_class)
        return PvdFundSearchItemDTO(
            symbol=sym,
            name=name,
            fund_id=fid,
            inferred_asset_class=asset_class,
            inferred_region=region,
            inferred_fx_hedged=fx_hedged,  # type: ignore[arg-type]
            inferred_equity_ratio=float(eq_ratio) if eq_ratio is not None else None,
        )

    def search_funds(self, query: str, limit: int = 20) -> List[PvdFundSearchItemDTO]:
        results: List[PvdFundSearchItemDTO] = []
        seen_symbols: set[str] = set()

        # 1. Known PVD sub-fund catalog (handles internal bank codes like SINSA_ASEN, SINSA_CHIN)
        for preset in match_known_pvd_subfunds(query):
            if not preset.proxy_symbol:
                continue
            sym_up = preset.proxy_symbol.strip().upper()
            if sym_up in seen_symbols:
                continue
            fid = preset.fund_code
            try:
                proxy_hits = self._fund_port.search_funds(query=sym_up, limit=1)
                if proxy_hits and proxy_hits[0].get("fund_id"):
                    fid = str(proxy_hits[0]["fund_id"])
            except Exception:
                pass
            seen_symbols.add(sym_up)
            results.append(
                PvdFundSearchItemDTO(
                    symbol=sym_up,
                    name=f"{preset.display_name} ({preset.fund_code})",
                    fund_id=fid,
                    inferred_asset_class=preset.asset_class,
                    inferred_region=preset.region,
                    inferred_fx_hedged=preset.fx_hedged,  # type: ignore[arg-type]
                    inferred_equity_ratio=None,
                )
            )
            if len(results) >= limit:
                return results[:limit]

        # 2. Direct Finnomena catalog search
        for item in self._fund_port.search_funds(query=query, limit=limit):
            dto = self._to_search_item_dto(item)
            if dto.symbol and dto.symbol not in seen_symbols:
                seen_symbols.add(dto.symbol)
                results.append(dto)
                if len(results) >= limit:
                    return results[:limit]

        # 3. Expanded abbreviation fallback for bank PVD codes (e.g. SINSA_ASEN -> B-ASEAN / ASEAN)
        for expanded_q in expand_pvd_search_queries(query):
            for item in self._fund_port.search_funds(query=expanded_q, limit=max(1, limit - len(results))):
                dto = self._to_search_item_dto(item)
                if dto.symbol and dto.symbol not in seen_symbols:
                    seen_symbols.add(dto.symbol)
                    results.append(dto)
                    if len(results) >= limit:
                        return results[:limit]

        return results[:limit]

    def bulk_parse_funds(self, raw_text: str) -> PvdBulkParseResponseDTO:
        pairs = parse_bulk_fund_lines(raw_text)
        parsed: List[PvdSelectableFundDTO] = []
        unmatched: List[str] = []

        for code, name in pairs:
            preset = BBLAM_SINSA_PRESET_BY_CODE.get(code)
            if preset is None:
                known_hits = match_known_pvd_subfunds(code)
                if known_hits:
                    preset = known_hits[0]
            if preset is not None:
                parsed.append(
                    PvdSelectableFundDTO(
                        fund_code=preset.fund_code,
                        display_name=preset.display_name,
                        proxy_symbol=preset.proxy_symbol,
                        asset_class=preset.asset_class,
                        region=preset.region,
                        fx_hedged=preset.fx_hedged,  # type: ignore[arg-type]
                        selection_mode="include",
                        risk_level=preset.risk_level,
                    )
                )
                continue

            proxy_symbol: Optional[str] = None
            try:
                matches = self._fund_port.search_funds(name if name != code else code, limit=1)
                if not matches and name != code:
                    matches = self._fund_port.search_funds(code, limit=1)
                if not matches:
                    for expanded_q in expand_pvd_search_queries(code):
                        matches = self._fund_port.search_funds(expanded_q, limit=1)
                        if matches:
                            break
                if matches:
                    proxy_symbol = str(matches[0].get("symbol") or "").strip().upper() or None
            except Exception:
                proxy_symbol = None

            if not proxy_symbol:
                unmatched.append(f"{code} ({name})")

            asset_class, region, eq_ratio = infer_asset_class_and_region(f"{code} {name} {proxy_symbol or ''}")
            fx_hedged = infer_fx_hedge_mode(code, name, proxy_symbol, asset_class)
            parsed.append(
                PvdSelectableFundDTO(
                    fund_code=code,
                    display_name=name,
                    proxy_symbol=proxy_symbol,
                    asset_class=asset_class,
                    region=region,
                    fx_hedged=fx_hedged,  # type: ignore[arg-type]
                    selection_mode="include",
                    equity_ratio_override=float(eq_ratio) if eq_ratio is not None else None,
                )
            )

        return PvdBulkParseResponseDTO(parsed_funds=parsed, unmatched_lines=unmatched)

    # ------------------------------------------------------------------
    # Context Gathering & Enriching
    # ------------------------------------------------------------------

    def _load_return_series(self, symbol: str) -> Tuple[Optional[FundReturnSeries], Optional[str]]:
        """Load a fund's dividend-inclusive series and a note when its dividends are unreliable."""
        history = None
        try:
            history = self._fund_port.fetch_nav_history(symbol)
        except Exception as e:
            log.debug("Failed to fetch NAV history for %s: %s", symbol, e)

        facts: Optional[FundFacts] = None
        if history is not None and history.status in ("OK", "STALE") and history.series:
            nav = history.series
            if history.fund_id:
                try:
                    facts = self._fund_port.fetch_fund_facts(history.fund_id)
                except Exception as e:
                    log.warning("Fail-open fund facts fetch failed for %s: %s", symbol, e)
        else:
            # Only this path resolves share-class suffixes; it has no fund id, so no dividends.
            try:
                nav = tuple(self._fund_port.fetch_nav_series(symbol, lookback_days=_RETURN_LOOKBACK_DAYS) or ())
            except Exception as e:
                log.debug("Failed to fetch NAV series for %s: %s", symbol, e)
                nav = ()
        if not nav:
            return None, None

        returns = trim_fund_return_series(build_fund_return_series(nav, facts), _RETURN_LOOKBACK_DAYS)
        policy = (facts.dividend_policy if facts is not None else None) or "UNKNOWN"
        return returns, describe_dividend_gap(returns, policy)

    def _load_constituents(self, symbol: str) -> Optional[Any]:
        try:
            return self._fund_port.fetch_constituents(symbol)
        except Exception as e:
            log.debug("Failed to fetch constituents for %s: %s", symbol, e)
            return None

    def _load_fund_data(
        self, funds_cfg: List[PvdSelectableFundConfig],
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, List[Tuple[str, Decimal]]], int]:
        # Enrich each selectable fund with Look-Through + NAV History
        lookup_symbols = list(dict.fromkeys(f.proxy_symbol or f.fund_code for f in funds_cfg))
        with ThreadPoolExecutor(max_workers=_FUND_FETCH_WORKERS) as executor:
            constituents = executor.map(self._load_constituents, lookup_symbols)
            returns_by_symbol = dict(zip(lookup_symbols, executor.map(self._load_return_series, lookup_symbols)))
            constituents_by_symbol = dict(zip(lookup_symbols, constituents))
        nav_series_map: Dict[str, List[Tuple[str, Decimal]]] = {}
        constituents_by_code: Dict[str, Any] = {}
        lt_count = 0
        for f in funds_cfg:
            lookup_sym = f.proxy_symbol or f.fund_code
            const_data = constituents_by_symbol[lookup_sym]
            if const_data:
                constituents_by_code[f.fund_code] = const_data
                lt_count += 1

            returns, _ = returns_by_symbol[lookup_sym]
            if returns is not None:
                nav_series_map[f.fund_code] = list(returns.series)
        return returns_by_symbol, constituents_by_code, nav_series_map, lt_count

    def _other_portfolios(
        self, portfolio_id: str, scope: str, included_ext_ids: Optional[List[str]],
    ) -> Tuple[List[PvdExternalPortfolioMetaDTO], List[Any], Dict[str, FundConstituentsDomain], Decimal]:
        # Gather External Portfolios for Total-Wealth Completion
        ext_portfolios_meta: List[PvdExternalPortfolioMetaDTO] = []
        ext_holdings_all: List[Any] = []
        ext_fund_constituents: Dict[str, FundConstituentsDomain] = {}
        ext_nav_total = Decimal("0")

        try:
            metas = self._portfolio_reader.list_portfolios() or []
        except Exception as e:
            log.warning("Failed to list portfolios for Total-Wealth PVD completion: %s", e)
            metas = []

        for meta in metas:
            ext_pid = str(getattr(meta, "id", "") or (meta.get("id") if isinstance(meta, dict) else ""))
            ext_name = str(getattr(meta, "name", "") or (meta.get("name") if isinstance(meta, dict) else ext_pid))
            if not ext_pid or ext_pid == portfolio_id:
                continue
            try:
                ext_state = self._portfolio_reader.get_portfolio_state(portfolio_id=ext_pid)
                ext_h_list = [
                    h for h in (getattr(ext_state, "holdings", []) or [])
                    if getattr(h, "status", "active") == "active" and _to_dec(getattr(h, "market_value_thb", 0)) > Decimal("0")
                ]
                ext_nav = sum((_to_dec(getattr(h, "market_value_thb", 0)) for h in ext_h_list), Decimal("0"))
                if ext_nav <= Decimal("0"):
                    continue
                is_included = (
                    not _is_emergency_reserve_portfolio(ext_name, ext_pid, meta)
                    if included_ext_ids is None
                    else (ext_pid in included_ext_ids)
                )
                ext_portfolios_meta.append(
                    PvdExternalPortfolioMetaDTO(
                        portfolio_id=ext_pid,
                        name=ext_name,
                        nav_thb=float(ext_nav.quantize(Decimal("0.01"))),
                        included=is_included,
                    )
                )
                if scope == "total_wealth" and is_included:
                    ext_nav_total += ext_nav
                    ext_holdings_all.extend(ext_h_list)
                    for h in ext_h_list:
                        hsym = str(getattr(h, "symbol", "")).strip().upper()
                        hat = str(getattr(h, "asset_type", "")).strip().upper()
                        if any(k in hat for k in ("FUND", "ETF", "RMF", "SSF", "THAIESG", "PVD")) or hsym.startswith("PVD_"):
                            if hsym not in ext_fund_constituents:
                                try:
                                    c_raw = self._fund_port.fetch_constituents(hsym)
                                    if c_raw:
                                        ext_fund_constituents[hsym] = _to_domain_constituents(c_raw)
                                except Exception:
                                    pass
            except Exception as e:
                log.debug("Skipping external portfolio %s: %s", ext_pid, e)
        return ext_portfolios_meta, ext_holdings_all, ext_fund_constituents, ext_nav_total

    def _build_optimization_context(
        self,
        portfolio_id: str,
        req: Optional[PvdRecommendRequestDTO] = None,
    ) -> Tuple[
        PvdOptimizationInput,
        PvdDataReadinessDTO,
        List[PvdExternalPortfolioMetaDTO],
        Dict[str, Any],
    ]:
        pvd_state = self._portfolio_reader.get_portfolio_state(portfolio_id=portfolio_id)
        plan_cfg = self._plan_port.get_plan_config(portfolio_id=portfolio_id)

        funds_cfg = _selectable_funds(pvd_state, plan_cfg)

        # Resolve effective options (request overrides > persisted plan constraints)
        c = plan_cfg.constraints
        scope = req.scope if (req and req.scope is not None) else c.default_scope
        strategy = req.strategy if (req and req.strategy is not None) else c.default_strategy
        risk_profile = req.risk_profile if (req and req.risk_profile is not None) else c.risk_profile
        step_size = _to_dec(req.step_size_pct, c.step_size_pct) if (req and req.step_size_pct is not None) else c.step_size_pct
        min_active = _to_dec(req.min_active_weight_pct, c.min_active_weight_pct) if (req and req.min_active_weight_pct is not None) else c.min_active_weight_pct
        max_active = req.max_active_funds if (req and req.max_active_funds is not None) else c.max_active_funds
        use_macro = req.use_macro_tilt if (req and req.use_macro_tilt is not None) else c.use_macro_tilt
        monthly_thb = _to_dec(req.monthly_contribution_thb, c.monthly_contribution_thb) if (req and req.monthly_contribution_thb is not None) else c.monthly_contribution_thb
        included_ext_ids = req.included_portfolio_ids if (req and req.included_portfolio_ids is not None) else c.included_portfolio_ids

        pvd_vals, pvd_total_nav = _current_values(pvd_state)
        returns_by_symbol, constituents_by_code, nav_series_map, lt_count = self._load_fund_data(funds_cfg)

        nav_metrics_map, pairwise_corr = compute_nav_risk_metrics(nav_series_map)

        fund_specs, metrics_by_code, all_top_tickers = _describe_funds(
            funds_cfg, pvd_vals, pvd_total_nav, returns_by_symbol, constituents_by_code, nav_metrics_map,
        )
        ext_portfolios_meta, ext_holdings_all, ext_fund_constituents, ext_nav_total = self._other_portfolios(
            portfolio_id, scope, included_ext_ids,
        )
        ext_asset_weights, ext_sectors, ext_stocks = _other_wealth_exposure(
            scope, all_top_tickers, ext_holdings_all, ext_fund_constituents, ext_nav_total,
        )

        # Macro, Sector Rotation, Investor Axis
        macro_strat = None
        sector_rot = None
        try:
            macro_strat = self._macro_reader.get_latest_macro_strategy()
        except Exception:
            pass
        try:
            sector_rot = self._macro_reader.get_latest_sector_rotation()
        except Exception:
            pass
        regime, leading_secs, lagging_secs, region_scores, fx_view = _extract_macro_context(macro_strat, sector_rot)

        axis_snap = None
        if self._axis_reader is not None:
            try:
                axis_snap = self._axis_reader.get_confirmed_investment_axis(portfolio_id=portfolio_id)
            except Exception:
                axis_snap = None
        axis_targets = _extract_axis_asset_targets(axis_snap)

        opt_input = PvdOptimizationInput(
            portfolio_id=portfolio_id,
            pvd_total_nav_thb=pvd_total_nav,
            monthly_contribution_thb=monthly_thb,
            funds=fund_specs,
            metrics_by_code=metrics_by_code,
            pairwise_correlations=pairwise_corr,
            scope=scope,
            strategy=strategy,
            risk_profile=risk_profile,
            axis_asset_targets=axis_targets,
            step_size_pct=step_size,
            min_active_weight_pct=min_active,
            max_active_funds=max_active,
            use_macro_tilt=use_macro,
            min_switch_drift_pct=c.min_switch_drift_pct,
            external_nav_thb=ext_nav_total,
            external_asset_class_weights_pct=ext_asset_weights,
            external_sector_weights_pct=ext_sectors,
            external_stock_weights_pct=ext_stocks,
            macro_regime=regime,
            macro_leading_sectors=leading_secs,
            macro_lagging_sectors=lagging_secs,
            macro_region_scores=region_scores,
            macro_fx_view=fx_view,
        )

        readiness = PvdDataReadinessDTO(
            has_investor_axis=axis_targets is not None,
            has_macro_strategy=macro_strat is not None,
            macro_regime=regime,
            has_sector_rotation=sector_rot is not None,
            external_portfolios_count=sum(1 for p in ext_portfolios_meta if p.included),
            funds_with_look_through_count=lt_count,
            funds_with_nav_history_count=len(nav_metrics_map),
        )
        raw_context_meta = {
            "macro_strategy": macro_strat,
            "axis_snap": axis_snap,
            "all_top_tickers": sorted(all_top_tickers),
            "constituents_by_code": constituents_by_code,
            "dividend_warnings": build_dividend_warnings(fund_specs, metrics_by_code),
        }
        return opt_input, readiness, ext_portfolios_meta, raw_context_meta

    def _result_to_response_dto(
        self,
        *,
        result: PvdOptimizationResult,
        mode: Literal["quant", "ai_assisted", "what_if"],
        readiness: PvdDataReadinessDTO,
        ext_portfolios: List[PvdExternalPortfolioMetaDTO],
        quant_baseline_weights: Optional[Dict[str, float]] = None,
        ai_summary: Optional[str] = None,
        extra_warnings: Optional[List[str]] = None,
    ) -> PvdRecommendationResponseDTO:
        warnings = list(result.warnings)
        if extra_warnings:
            warnings.extend(extra_warnings)

        ai_signals_dto: Dict[str, AiFundSignalDTO] = {}
        recs_dto: List[PvdFundRecommendationDTO] = []
        for r in result.recommendations:
            sig_dto: Optional[AiFundSignalDTO] = None
            if r.ai_signal is not None:
                sig_dto = AiFundSignalDTO(
                    fund_code=r.ai_signal.fund_code,
                    conviction_tilt_pct=float(r.ai_signal.conviction_tilt_pct),
                    fx_alignment=r.ai_signal.fx_alignment,
                    rationale=r.ai_signal.rationale,
                    risk_flags=list(r.ai_signal.risk_flags),
                    evidence_refs=list(r.ai_signal.evidence_refs),
                )
                ai_signals_dto[r.fund_code] = sig_dto

            recs_dto.append(
                PvdFundRecommendationDTO(
                    fund_code=r.fund_code,
                    display_name=r.display_name,
                    proxy_symbol=r.proxy_symbol,
                    asset_class=r.asset_class,
                    region=r.region,
                    fx_hedged=r.fx_hedged,
                    selection_mode=r.selection_mode,
                    current_weight_pct=float(r.current_weight_pct),
                    current_value_thb=float(r.current_value_thb),
                    recommended_weight_pct=float(r.recommended_weight_pct),
                    monthly_dca_weight_pct=float(r.monthly_dca_weight_pct),
                    delta_weight_pct=float(r.delta_weight_pct),
                    delta_value_thb=float(r.delta_value_thb),
                    monthly_dca_amount_thb=float(r.monthly_dca_amount_thb),
                    action_code=r.action_code,
                    annualized_vol_pct=float(r.annualized_vol_pct),
                    is_vol_estimated=r.is_vol_estimated,
                    risk_contribution_pct=float(r.risk_contribution_pct) if r.risk_contribution_pct is not None else None,
                    attribution=PvdWeightAttributionDTO(
                        saa_base_pct=float(r.attribution.saa_base_pct),
                        macro_tilt_pct=float(r.attribution.macro_tilt_pct),
                        ai_tilt_pct=float(r.attribution.ai_tilt_pct),
                        overlap_adjustment_pct=float(r.attribution.overlap_adjustment_pct),
                        risk_parity_adjustment_pct=float(r.attribution.risk_parity_adjustment_pct),
                        final_weight_pct=float(r.attribution.final_weight_pct),
                        summary_reason=r.attribution.summary_reason,
                    ),
                    ai_signal=sig_dto,
                    return_basis=r.return_basis,
                    dividend_data_quality=r.dividend_data_quality,
                    dividend_note=r.dividend_note,
                )
            )

        return PvdRecommendationResponseDTO(
            portfolio_id=result.portfolio_id,
            mode=mode,
            evaluated_at=datetime.now(timezone.utc).isoformat(),
            state_hash=result.state_hash,
            is_valid=result.is_valid,
            blocking_errors=list(result.blocking_errors),
            warnings=warnings,
            data_readiness=readiness,
            available_external_portfolios=ext_portfolios,
            active_share_pct=float(result.active_share_pct),
            switch_recommended=result.switch_recommended,
            switch_reason=result.switch_reason,
            recommendations=recs_dto,
            existing_weights_pct={k: float(v) for k, v in result.existing_weights_pct.items()},
            monthly_dca_weights_pct={k: float(v) for k, v in result.monthly_dca_weights_pct.items()},
            quant_baseline_weights_pct=quant_baseline_weights,
            before_exposure=_exposure_to_dto(result.before_exposure),
            after_exposure=_exposure_to_dto(result.after_exposure),
            ai_signals=ai_signals_dto,
            ai_summary=ai_summary,
        )

    # ------------------------------------------------------------------
    # Tier 1 Quant & What-If Recommendation
    # ------------------------------------------------------------------

    def recommend_quant(
        self,
        portfolio_id: str = "default",
        req: Optional[PvdRecommendRequestDTO] = None,
    ) -> PvdRecommendationResponseDTO:
        opt_input, readiness, ext_portfolios, raw_meta = self._build_optimization_context(portfolio_id, req)

        if req and req.custom_weights_pct is not None:
            custom_dec = {
                str(k).strip().upper(): _to_dec(v)
                for k, v in req.custom_weights_pct.items()
            }
            res = evaluate_custom_pvd_weights(opt_input, custom_dec)
            mode: Literal["quant", "ai_assisted", "what_if"] = "what_if"
        else:
            res = optimize_pvd_allocation(opt_input)
            mode = "quant"

        dto = self._result_to_response_dto(
            result=res,
            mode=mode,
            readiness=readiness,
            ext_portfolios=ext_portfolios,
            extra_warnings=raw_meta["dividend_warnings"],
        )
        if mode == "quant" and self._sidecar_port is not None:
            try:
                cached_rec = self._sidecar_port.load_latest_ai_cache(portfolio_id=portfolio_id)
                if cached_rec is not None:
                    dto = dto.model_copy(
                        update={
                            "ai_summary": cached_rec.ai_summary or None,
                            "ai_signals": dict(cached_rec.signals),
                        }
                    )
            except Exception as e:
                log.debug("Failed to attach cached AI summary on quant response: %s", e)
        return dto

    # ------------------------------------------------------------------
    # Hybrid AI-Assisted Allocation (AI Signal -> Deterministic Optimizer)
    # ------------------------------------------------------------------

    def _collect_intel(
        self, raw_meta: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, AnalysisView]]:
        """What the system knows about the shares inside the funds: analyses, theses and news."""
        # Gather system-wide intelligence for included funds
        sidecars: Dict[str, AnalysisView] = {}
        theses: Dict[str, Any] = {}
        news_items: List[Dict[str, Any]] = []
        top_tickers: List[str] = raw_meta.get("all_top_tickers") or []

        if self._intel_reader is not None:
            try:
                sidecars = self._intel_reader.get_equity_sidecars() or {}
            except Exception as e:
                log.debug("Failed to read equity sidecars: %s", e)
            try:
                theses = self._intel_reader.get_theses_for_tickers(top_tickers) or {}
            except Exception as e:
                log.debug("Failed to read theses: %s", e)
            try:
                news_items = self._intel_reader.get_recent_news_digest(limit=8) or []
            except Exception as e:
                log.debug("Failed to read news digest: %s", e)

        matched_sidecars: Dict[str, AnalysisView] = {}
        for tk in top_tickers:
            base_tk = tk.split("/", 1)[0].strip() if "/" in tk else tk
            sc = next(
                (sidecars[k] for k in dict.fromkeys([tk, base_tk, with_thai_suffix(base_tk), with_thai_suffix(tk)]) if sidecars.get(k)),
                None,
            )
            if sc is not None:
                matched_sidecars[tk] = sc
        return theses, news_items, matched_sidecars

    def _saved_ai_signals(
        self, portfolio_id: str, ai_state_hash: str, force_refresh: bool,
    ) -> Tuple[Optional[Dict[str, AiFundSignal]], Optional[str]]:
        """The last answer of the AI, when it was about the same input."""
        cached_signals: Optional[Dict[str, AiFundSignal]] = None
        ai_summary: Optional[str] = None

        if not force_refresh and self._sidecar_port is not None:
            try:
                cached_rec = self._sidecar_port.load_latest_ai_cache(portfolio_id=portfolio_id)
                if cached_rec and cached_rec.state_hash == ai_state_hash:
                    cached_signals = {
                        code: AiFundSignal(
                            fund_code=sig.fund_code,
                            conviction_tilt_pct=_to_dec(sig.conviction_tilt_pct),
                            fx_alignment=sig.fx_alignment,
                            rationale=sig.rationale,
                            risk_flags=list(sig.risk_flags),
                            evidence_refs=list(sig.evidence_refs),
                        )
                        for code, sig in cached_rec.signals.items()
                    }
                    ai_summary = cached_rec.ai_summary
            except Exception as e:
                log.debug("Failed to load PVD AI sidecar cache: %s", e)
        return cached_signals, ai_summary

    def recommend_ai_assisted(
        self,
        portfolio_id: str = "default",
        req: Optional[PvdRecommendRequestDTO] = None,
    ) -> PvdRecommendationResponseDTO:
        opt_input, readiness, ext_portfolios, raw_meta = self._build_optimization_context(portfolio_id, req)
        quant_res = optimize_pvd_allocation(opt_input)
        quant_baseline_weights = {k: float(v) for k, v in quant_res.existing_weights_pct.items()}
        dividend_warnings: List[str] = raw_meta["dividend_warnings"]

        if not quant_res.is_valid:
            return self._result_to_response_dto(
                result=quant_res,
                mode="quant",
                readiness=readiness,
                ext_portfolios=ext_portfolios,
                extra_warnings=dividend_warnings,
            )

        theses, news_items, matched_sidecars = self._collect_intel(raw_meta)

        readiness = readiness.model_copy(
            update={
                "equity_sidecars_matched_count": len(matched_sidecars),
                "theses_matched_count": len(theses),
            }
        )

        # Compute AI state hash covering quant input + intel digest
        ai_hash_payload = {
            "quant_state_hash": quant_res.state_hash,
            "matched_sidecars": sorted(matched_sidecars.keys()),
            "theses": sorted(theses.keys()),
            "news_titles": [str(n.get("title") or n.get("headline") or "")[:60] for n in news_items[:5]],
        }
        ai_state_hash = hashlib.sha256(
            json.dumps(ai_hash_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]

        force_refresh = bool(req.force_refresh_ai) if req else False
        cached_signals, ai_summary = self._saved_ai_signals(portfolio_id, ai_state_hash, force_refresh)

        if cached_signals is None:
            if self._ai_analyst is None:
                return self._result_to_response_dto(
                    result=quant_res,
                    mode="quant",
                    readiness=readiness,
                    ext_portfolios=ext_portfolios,
                    quant_baseline_weights=quant_baseline_weights,
                    extra_warnings=[*dividend_warnings, "ยังไม่ได้เชื่อมต่อ AI Signal Analyst ระบบแสดงผล Quant Baseline"],
                )

            context_payload = _ai_context(
                portfolio_id, opt_input, readiness, quant_baseline_weights, theses, news_items, matched_sidecars,
            )

            try:
                cached_signals, ai_summary = self._ai_analyst.analyze_fund_signals(context_payload)
                if self._sidecar_port is not None:
                    sidecar_rec = PvdAiSidecarRecord(
                        portfolio_id=portfolio_id,
                        state_hash=ai_state_hash,
                        generated_at=datetime.now(timezone.utc).isoformat(),
                        ai_summary=ai_summary or "",
                        signals={
                            code: AiFundSignalDTO(
                                fund_code=sig.fund_code,
                                conviction_tilt_pct=float(max(Decimal("-5"), min(Decimal("5"), sig.conviction_tilt_pct))),
                                fx_alignment=sig.fx_alignment,
                                rationale=sig.rationale,
                                risk_flags=list(sig.risk_flags),
                                evidence_refs=list(sig.evidence_refs),
                            )
                            for code, sig in cached_signals.items()
                        },
                    )
                    self._sidecar_port.save_ai_cache(sidecar_rec, portfolio_id=portfolio_id)
            except Exception as e:
                log.warning("AI Signal Analyst failed, gracefully falling back to Quant Baseline: %s", e)
                return self._result_to_response_dto(
                    result=quant_res,
                    mode="quant",
                    readiness=readiness,
                    ext_portfolios=ext_portfolios,
                    quant_baseline_weights=quant_baseline_weights,
                    extra_warnings=[*dividend_warnings, "ไม่สามารถเชื่อมต่อ AI Signal ได้ชั่วคราว ระบบใช้ผลคำนวณ Quant Baseline แทน"],
                )

        # Run Deterministic Optimizer with bounded AI signals (preserving identical Quant base inputs)
        ai_input = replace(opt_input, ai_signals=cached_signals)
        ai_res = optimize_pvd_allocation(ai_input)

        return self._result_to_response_dto(
            result=ai_res,
            mode="ai_assisted",
            readiness=readiness,
            ext_portfolios=ext_portfolios,
            quant_baseline_weights=quant_baseline_weights,
            ai_summary=ai_summary,
            extra_warnings=dividend_warnings,
        )
