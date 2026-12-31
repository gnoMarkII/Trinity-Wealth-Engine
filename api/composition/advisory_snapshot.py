"""The advice for the portfolio and the stocks inside its funds, from what is stored: nothing is asked from outside."""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from api.composition.entrance import wiring
from core.portfolio.stock_cap import StockCap


def _read_offline_portfolio_advisory(portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
    """Shared offline reader for PortfolioAdvisoryService quant report (zero live HTTP calls)."""
    export_cache = wiring()._EXPORT_READ_CACHE.get()
    cache_key = ("offline_advisory", portfolio_id)
    if export_cache is not None and cache_key in export_cache:
        return export_cache[cache_key]
    try:
        from application.portfolio.advisory_service import PortfolioAdvisoryService
        from tools.macro.adapters.sector_snapshot_adapter import SectorSnapshotStore
        from tools.portfolio.adapters.advisory_vault_adapter import (
            AdvisoryVaultAdapter,
            EquitySidecarAdapter,
            MacroContextAdapter,
        )

        vault_root = wiring()._get_vault_path()

        class _DepsPortfolioReader:
            def get_current_portfolio_state(
                self, refresh_prices: bool = False, portfolio_id: str = "default"
            ) -> Any:
                return wiring().get_portfolio_service().get_structured_portfolio_state(
                    portfolio_id=portfolio_id,
                    refresh_prices=False,
                )

        class _OfflineMacroContextAdapter(MacroContextAdapter):
            def get_latest_sector_rotation(self) -> Optional[Any]:
                from tools.archivist.runtime_layout import runtime_root_for

                candidate_roots = [
                    runtime_root_for(self.vault_path, create=False) / "sector_rotation",
                    None,
                ]
                for rt_dir in candidate_roots:
                    try:
                        store = SectorSnapshotStore(rt_dir) if rt_dir is not None else SectorSnapshotStore()
                        res = store.latest()
                        if res and res[0] is not None:
                            return res[0]
                    except Exception:
                        continue
                sr_latest = self.vault_path / "30_Knowledge_Base" / "Macroeconomics" / "Sector_Rotation" / "latest.json"
                if sr_latest.exists():
                    try:
                        return json.loads(sr_latest.read_text(encoding="utf-8"))
                    except Exception:
                        pass
                return None

        adv_svc = PortfolioAdvisoryService(
            portfolio_reader=_DepsPortfolioReader(),
            macro_reader=_OfflineMacroContextAdapter(vault_path=vault_root),
            sidecar_reader=EquitySidecarAdapter(vault_path=vault_root),
            vault_port=AdvisoryVaultAdapter(vault_path=vault_root),
            synthesizer_port=None,  # type: ignore[arg-type]
            look_through_service=None,
            policy_reader=wiring()._build_confirmed_policy_reader(),
        )
        rep = adv_svc.get_advisory_quant_report(refresh_prices=False, portfolio_id=portfolio_id)
        rr = rep.risk_radar
        cp = rep.cash_plan
        result_payload = {
            "evaluated_at": rep.evaluated_at,
            "data_mode": rep.data_mode.value if hasattr(rep.data_mode, "value") else str(rep.data_mode),
            "total_nav_thb": float(rep.total_nav_thb),
            "risk_radar": {
                "weighted_beta": float(rr.weighted_beta) if rr.weighted_beta is not None else None,
                "total_portfolio_volatility_pct": float(rr.total_portfolio_volatility_pct) if getattr(rr, "total_portfolio_volatility_pct", None) is not None else None,
                "hhi": float(rr.hhi) if rr.hhi is not None else None,
                "effective_holdings_count": float(rr.effective_holdings_count) if rr.effective_holdings_count is not None else None,
                "top_1_weight_pct": float(getattr(rr, "top_1_weight_pct", 0.0) or 0.0),
                "top_3_weight_pct": float(getattr(rr, "top_3_weight_pct", 0.0) or 0.0),
                "concentration_risk_level": getattr(rr, "concentration_risk_level", "LOW"),
                "bucket_active_share_pct": float(rr.bucket_active_share_pct) if getattr(rr, "bucket_active_share_pct", None) is not None else None,
                "drawdown_pct": float(rr.drawdown_pct) if getattr(rr, "drawdown_pct", None) is not None else None,
                "drawdown_posture_tier": getattr(rr, "drawdown_posture_tier", "NORMAL"),
                "unassigned_holdings_nav_pct": float(rr.unassigned_holdings_nav_pct),
            },
            "cash_plan": {
                "cash_thb_available": float(cp.cash_thb_available),
                "cash_usd_available": float(cp.cash_usd_available),
                "usd_thb_fx_rate": float(cp.usd_thb_fx_rate) if cp.usd_thb_fx_rate is not None else None,
                "immediate_deploy_thb": float(cp.immediate_deploy_thb),
                "immediate_deploy_usd": float(cp.immediate_deploy_usd),
                "conditional_limit_order_thb": float(cp.conditional_limit_order_thb),
                "conditional_limit_order_usd": float(cp.conditional_limit_order_usd),
                "fx_conversion_needed_thb": float(cp.fx_conversion_needed_thb),
            },
            "holdings_advisory": [
                {
                    "symbol": h.symbol,
                    "asset_name": getattr(h, "asset_name", None),
                    "asset_type": getattr(h, "asset_type", None),
                    "market": getattr(h, "market", None),
                    "native_currency": getattr(h, "native_currency", None),
                    "evaluation_track": h.evaluation_track.value if hasattr(h.evaluation_track, "value") else str(h.evaluation_track),
                    "bucket_id": h.bucket_id,
                    "bucket_name": h.bucket_name,
                    "current_units": float(h.current_units) if getattr(h, "current_units", None) is not None else None,
                    "current_price_native": float(h.current_price_native) if getattr(h, "current_price_native", None) is not None else None,
                    "current_value_thb": float(h.current_value_thb) if getattr(h, "current_value_thb", None) is not None else None,
                    "current_weight_pct": float(h.current_weight_pct),
                    "target_weight_pct": float(h.target_weight_pct),
                    "weight_drift_pct": float(h.weight_drift_pct),
                    "action_code": h.action_code.value if hasattr(h.action_code, "value") else str(h.action_code),
                    "action_rationale": getattr(h, "action_rationale", None),
                    "rationale": getattr(h, "action_rationale", None),
                    "lot_sizing": dataclasses.asdict(h.lot_sizing) if dataclasses.is_dataclass(getattr(h, "lot_sizing", None)) else getattr(h, "lot_sizing", None),
                    "is_immediate_execution": bool(h.is_immediate_execution),
                    "conditional_buy_zone_min": float(h.conditional_buy_zone_min) if getattr(h, "conditional_buy_zone_min", None) is not None else None,
                    "conditional_buy_zone_max": float(h.conditional_buy_zone_max) if getattr(h, "conditional_buy_zone_max", None) is not None else None,
                    "core_conviction_score": float(h.core_conviction_score) if getattr(h, "core_conviction_score", None) is not None else None,
                    "business_conviction_score": float(h.business_conviction_score) if getattr(h, "business_conviction_score", None) is not None else None,
                    "price_stage": getattr(h, "price_stage", None),
                    "live_upside_12m_pct": float(h.live_upside_12m_pct) if h.live_upside_12m_pct is not None else None,
                    "macro_alignment": h.macro_alignment,
                    "sector_quadrant": h.sector_quadrant,
                    "breached_falsifiers": list(getattr(h, "breached_falsifiers", []) or []),
                    "data_warnings": list(getattr(h, "data_warnings", []) or []),
                    "risk_contribution_pct": float(h.risk_contribution_pct) if getattr(h, "risk_contribution_pct", None) is not None else None,
                    "estimated_friction_bps": float(h.estimated_friction_bps) if getattr(h, "estimated_friction_bps", None) is not None else None,
                    "volatility_pct": float(h.volatility_pct) if getattr(h, "volatility_pct", None) is not None else None,
                    "volatility_source": getattr(h, "volatility_source", None),
                    "is_volatility_estimated": bool(getattr(h, "is_volatility_estimated", False)),
                }
                for h in rep.holdings_advisory
            ],
            "anomaly_warnings": [
                {
                    "guardrail_code": w.guardrail_code,
                    "ticker": w.ticker,
                    "message": w.message,
                    "severity": w.severity,
                }
                for w in rep.anomaly_warnings
            ],
        }
        if export_cache is not None:
            export_cache[cache_key] = result_payload
        return result_payload
    except Exception:
        return None


def _read_holding_advisory_for_ticker(sym: str) -> Optional[Dict[str, Any]]:
    adv = wiring()._read_offline_portfolio_advisory(portfolio_id="default")
    if not isinstance(adv, dict):
        return None
    for h in (adv.get("holdings_advisory") or []):
        if isinstance(h, dict) and wiring()._match_ticker_symbol(str(h.get("symbol", "")), sym):
            return h
    return None


def _compute_offline_look_through_summary(
    state: Any, portfolio_id: str, total_val: float, stock_cap: StockCap
) -> Optional[Dict[str, Any]]:
    """Read-only offline look-through from cached fund constituents + static master catalog (zero HTTP calls)."""
    if total_val <= 0:
        return None
    try:
        from decimal import Decimal
        from core.portfolio.look_through_calculator import LookThroughCalculator
        from core.portfolio.look_through_models import (
            FundConstituentHolding,
            FundConstituentsDomain,
            FundConstituentSector,
        )
        from tools.portfolio.adapters.thai_fund.master_fund_catalog import find_master_fund
        from tools.portfolio.adapters.thai_fund.pvd_symbol_mapper import resolve_pvd_symbol

        cache_dir_env = os.environ.get("FINNOMENA_CACHE_DIR")
        cache_file = (Path(cache_dir_env) if cache_dir_env else Path("data/cache")) / "finnomena_constituents_cache.json"
        raw_cache: Dict[str, Any] = {}
        if cache_file.exists():
            try:
                loaded = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    raw_cache = loaded
            except Exception:
                raw_cache = {}
        normalized_cache = {" ".join(str(k).strip().upper().split()): v for k, v in raw_cache.items()}

        fund_map: Dict[str, Any] = {}
        holdings_list = getattr(state, "holdings", ()) or ()
        for h in holdings_list:
            sym = str(getattr(h, "symbol", "") or "").strip().upper()
            asset_type = str(getattr(h, "asset_type", "") or "").strip().upper()
            is_fund = any(k in asset_type for k in ("FUND", "MUTUAL_FUND", "PVD", "RMF", "SSF", "THAIESG", "ETF")) or sym.startswith("PVD_")
            if not is_fund or not sym or sym in fund_map:
                continue

            norm_sym = " ".join(sym.split())
            cached_entry = normalized_cache.get(norm_sym)
            if isinstance(cached_entry, dict) and isinstance(cached_entry.get("data"), dict):
                cd = cached_entry["data"]
                fund_map[sym] = FundConstituentsDomain(
                    fund_id=str(cd.get("fund_id") or sym),
                    symbol=sym,
                    as_of_date=str(cd.get("as_of_date") or ""),
                    master_fund_name=cd.get("master_fund_name"),
                    master_fund_ticker=cd.get("master_fund_ticker"),
                    top_holdings=[
                        FundConstituentHolding(
                            name=str(item.get("name") or ""),
                            percent=Decimal(str(item.get("percent") or 0)),
                            ticker=item.get("ticker"),
                            asset_type=str(item.get("asset_type") or "EQUITY"),
                        )
                        for item in (cd.get("top_holdings") or [])
                        if isinstance(item, dict)
                    ],
                    sector_breakdown=[
                        FundConstituentSector(
                            sector_name_th=str(sec.get("sector_name_th") or ""),
                            sector_name_en=str(sec.get("sector_name_en") or sec.get("sector") or ""),
                            percent=Decimal(str(sec.get("percent") or 0)),
                        )
                        for sec in (cd.get("sector_breakdown") or [])
                        if isinstance(sec, dict)
                    ],
                    asset_allocation={
                        str(ak): Decimal(str(av))
                        for ak, av in (cd.get("asset_allocation") or {}).items()
                    },
                    is_curated=bool(cd.get("is_curated", False)),
                    source_date=cd.get("as_of_date"),
                )
                continue

            resolved_sym, _ = resolve_pvd_symbol(sym)
            master = find_master_fund(resolved_sym) or find_master_fund(sym)
            if master is not None:
                fund_map[sym] = FundConstituentsDomain(
                    fund_id=sym,
                    symbol=sym,
                    as_of_date="",
                    master_fund_name=getattr(master, "master_name", None),
                    master_fund_ticker=getattr(master, "master_ticker", None),
                    top_holdings=[
                        FundConstituentHolding(
                            name=str(cn),
                            percent=Decimal(str(wt)),
                            ticker=str(tk),
                            asset_type="EQUITY",
                        )
                        for tk, cn, wt in (getattr(master, "top_holdings", ()) or ())
                    ],
                    sector_breakdown=[
                        FundConstituentSector(
                            sector_name_th=str(sn),
                            sector_name_en=str(sn),
                            percent=Decimal(str(wt)),
                        )
                        for sn, wt in (getattr(master, "sector_weights", {}) or {}).items()
                    ],
                    asset_allocation={"Equities": Decimal("100")},
                    is_curated=True,
                )

        if not fund_map:
            return None
        lt = LookThroughCalculator.calculate(
            holdings=list(holdings_list),
            fund_constituents_map=fund_map,
            total_nav_thb=Decimal(str(total_val)),
            portfolio_id=portfolio_id,
            stock_cap=stock_cap,
        )
        return {
            "top_overlapped_stocks": [
                {
                    "ticker": getattr(s, "ticker", ""),
                    "company_name": getattr(s, "company_name", ""),
                    "direct_weight_pct": float(getattr(s, "direct_weight_pct", 0) or 0),
                    "indirect_weight_pct": float(getattr(s, "indirect_weight_pct", 0) or 0),
                    "total_weight_pct": float(getattr(s, "total_weight_pct", 0) or 0),
                    "is_cap_breached": bool(getattr(s, "is_cap_breached", False)),
                    "is_hidden_concentration": bool(getattr(s, "is_hidden_concentration", False)),
                }
                for s in (getattr(lt, "top_overlapped_stocks", None) or [])
            ],
            "hidden_concentration_warnings": list(getattr(lt, "hidden_concentration_warnings", None) or []),
            "crowded_sectors": [
                {
                    "sector_name": getattr(sec, "sector_name", ""),
                    "weight_pct": float(getattr(sec, "weight_pct", 0) or 0),
                }
                for sec in (getattr(lt, "sector_exposure", None) or [])
                if getattr(sec, "is_crowded", False)
            ],
        }
    except Exception:
        return None
