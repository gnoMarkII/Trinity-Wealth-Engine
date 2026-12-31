"""PVD Allocation NotebookLM Export Adapters (Corpus Reader, Bundle Builder & JSON Repository).

Architecture Layer: tools/portfolio/adapters/ (Driven Adapters)
Zero SQLite schema changes: durable export records are persisted via atomic JSON swaps.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from application.portfolio.pvd_allocation_service import PvdAllocationService
from application.portfolio.pvd_notebooklm_export_ports import (
    PvdCorpusReaderPort,
    PvdCorpusSnapshot,
    PvdExportBundlePort,
    PvdExportRecord,
    PvdExportRepositoryPort,
)
from core.portfolio_advisory.pvd_allocator import optimize_pvd_allocation
from core.portfolio_advisory.pvd_models import AiFundSignal, PvdFundMetrics, PvdOptimizationInput
from core.portfolio_advisory.pvd_presets import (
    DEFAULT_ASSET_CLASS_EXPENSE_RATIO_PCT,
    KNOWN_PVD_EXPENSE_RATIO_PCT,
)
from schemas.pvd_allocation_schemas import PvdDataReadinessDTO, PvdRecommendationResponseDTO, PvdRecommendRequestDTO
from tools._atomic_io import _atomic_write_to
from tools.content.notebooklm.source_bundle import (
    EXPORT_FORMAT_VERSION,
    MAX_SOURCE_BYTES,
    MAX_SOURCE_WORDS,
    partition_sources,
)
from application.portfolio.pvd_ports import PvdSidecarPort
from core.portfolio.security_identity import with_thai_suffix


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _strip_html_fragments(text: str) -> str:
    """Strip complete HTML tags and truncated trailing `<tag...` fragments from RSS text."""
    cleaned = html.unescape(str(text or ""))
    cleaned = re.sub(r"</?[A-Za-z][^>]*>", " ", cleaned)
    cleaned = re.sub(r"</?[A-Za-z][^\n]*$", "", cleaned)
    return " ".join(cleaned.split())


def _describe_funds(raw_meta: Dict[str, Any], opt_input: PvdOptimizationInput) -> List[Dict[str, Any]]:
    """Detailed per-fund metrics & Look-Through."""
    constituents_by_code = raw_meta.get("constituents_by_code") or {}
    fund_metrics_rows: List[Dict[str, Any]] = []
    for f in opt_input.funds:
        m = opt_input.metrics_by_code.get(f.fund_code, PvdFundMetrics(f.fund_code))
        ter = (
            f.expense_ratio_pct
            if f.expense_ratio_pct is not None
            else KNOWN_PVD_EXPENSE_RATIO_PCT.get(
                f.fund_code.strip().upper(),
                DEFAULT_ASSET_CLASS_EXPENSE_RATIO_PCT.get(f.asset_class, Decimal("1.00")),
            )
        )
        const_data = constituents_by_code.get(f.fund_code)
        raw_holdings = getattr(const_data, "top_holdings", None) or [] if const_data is not None else []
        full_holdings = [
            {
                "name": str(getattr(h, "name", "") or "").strip(),
                "ticker": (str(getattr(h, "ticker", "") or "").strip().upper() or None),
                "percent": float(getattr(h, "percent", 0) or 0),
                "asset_type": str(getattr(h, "asset_type", "EQUITY") or "EQUITY"),
            }
            for h in raw_holdings
            if str(getattr(h, "name", "") or "").strip()
        ]
        full_holdings.sort(key=lambda x: -x["percent"])
        fund_metrics_rows.append({
            "fund_code": f.fund_code,
            "display_name": f.display_name,
            "proxy_symbol": f.proxy_symbol,
            "asset_class": f.asset_class,
            "region": f.region,
            "fx_hedged": f.fx_hedged,
            "selection_mode": f.selection_mode,
            "locked_weight_pct": float(f.locked_weight_pct) if f.locked_weight_pct is not None else None,
            "min_weight_pct": float(f.min_weight_pct),
            "max_weight_pct": float(f.max_weight_pct),
            "exclude_reason": f.exclude_reason,
            "risk_level": f.risk_level,
            "expense_ratio_pct": float(ter),
            "current_weight_pct": float(m.current_weight_pct),
            "current_value_thb": float(m.current_value_thb),
            "annualized_vol_pct": float(m.annualized_vol_pct),
            "is_vol_estimated": m.is_vol_estimated,
            "return_multi_year_pct": float(m.return_multi_year_pct) if m.return_multi_year_pct is not None else None,
            "return_1y_pct": float(m.return_1y_pct) if m.return_1y_pct is not None else None,
            "max_drawdown_pct": float(m.max_drawdown_pct) if m.max_drawdown_pct is not None else None,
            "has_look_through": m.has_look_through,
            "nav_observations": m.nav_observations,
            "return_basis": m.return_basis,
            "dividend_data_quality": m.dividend_data_quality,
            "dividend_note": m.dividend_note,
            "master_fund_name": getattr(const_data, "master_fund_name", None) if const_data is not None else None,
            "master_fund_ticker": getattr(const_data, "master_fund_ticker", None) if const_data is not None else None,
            "look_through_as_of": getattr(const_data, "as_of_date", None) if const_data is not None else None,
            "top_sectors": {k: float(v) for k, v in sorted(m.sector_weights_pct.items(), key=lambda x: -x[1])[:15]},
            "top_stocks": {k: float(v) for k, v in sorted(m.top_stock_weights_pct.items(), key=lambda x: -x[1])[:15]},
            "top_holdings": full_holdings[:15],
        })
    return fund_metrics_rows


def _risk_analytics(
    opt_input: PvdOptimizationInput, quant_dict: Dict[str, Any], active_ai_dict: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """Euler Risk Contributions & Pairwise Correlations."""
    quant_trc = {
        r["fund_code"]: float(r["risk_contribution_pct"])
        for r in (quant_dict.get("recommendations") or [])
        if r.get("risk_contribution_pct") is not None
    }
    ai_trc = (
        {
            r["fund_code"]: float(r["risk_contribution_pct"])
            for r in (active_ai_dict.get("recommendations") or [])
            if r.get("risk_contribution_pct") is not None
        }
        if active_ai_dict
        else {}
    )
    pairwise_corr_dict: Dict[str, float] = {}
    for (a, b), corr_val in sorted((opt_input.pairwise_correlations or {}).items()):
        pairwise_corr_dict[f"{a} | {b}"] = float(corr_val)

    risk_analytics = {
        "quant_risk_contributions_pct": quant_trc,
        "ai_risk_contributions_pct": ai_trc,
        "pairwise_correlations": pairwise_corr_dict,
    }
    return risk_analytics, pairwise_corr_dict


def _mark_saved_answer(
    quant_dto: PvdRecommendationResponseDTO, active_ai_dict: Optional[Dict[str, Any]], cached_sidecar: Any,
    matched_sidecars_summary: Dict[str, Dict[str, Any]], matched_theses: Dict[str, Any],
    recent_news: List[Dict[str, Any]],
) -> None:
    """Say whether the saved AI answer still fits the plan of today."""
    if active_ai_dict is not None and cached_sidecar is not None:
        ai_hash_payload = {
            "quant_state_hash": quant_dto.state_hash,
            "matched_sidecars": sorted(matched_sidecars_summary.keys()),
            "theses": sorted(matched_theses.keys()),
            "news_titles": [
                str(n.get("title") or n.get("headline") or "")[:60]
                for n in recent_news[:5]
            ],
        }
        expected_ai_state_hash = hashlib.sha256(
            json.dumps(ai_hash_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]
        active_ai_dict["cache_matches_current_plan"] = (
            cached_sidecar.state_hash == expected_ai_state_hash
        )


def _macro_context(raw_meta: Dict[str, Any], opt_input: PvdOptimizationInput) -> Dict[str, Any]:
    raw_macro = raw_meta.get("macro_strategy")
    ms_dict: Dict[str, Any] = (
        raw_macro
        if isinstance(raw_macro, dict)
        else (raw_macro.model_dump() if hasattr(raw_macro, "model_dump") else {})
    )
    raw_reg_assess = ms_dict.get("regional_assessments") or ms_dict.get("regional_evaluations") or {}
    macro_regional_states: Dict[str, Dict[str, Any]] = {}
    if isinstance(raw_reg_assess, dict):
        for reg_name, rdata in raw_reg_assess.items():
            if not isinstance(rdata, dict):
                continue
            econ_state = rdata.get("economic_state")
            gs = rdata.get("growth_score")
            if (econ_state and str(econ_state).strip().lower() != "unknown") or gs is not None:
                macro_regional_states[str(reg_name)] = {
                    "economic_state": econ_state,
                    "growth_score": float(gs) if gs is not None else None,
                    "inflation_score": float(rdata["inflation_score"]) if rdata.get("inflation_score") is not None else None,
                    "monetary_score": float(rdata["monetary_score"]) if rdata.get("monetary_score") is not None else None,
                }

    raw_th = ms_dict.get("thailand_market_stance")
    th_stance_compact: Optional[Dict[str, Any]] = None
    if isinstance(raw_th, dict) and raw_th:
        th_stance_compact = {
            "rationale": raw_th.get("rationale"),
            "policy_spread_bps": raw_th.get("policy_spread_bps"),
            "yield_curve_spread_10y_2y_bps": raw_th.get("yield_curve_spread_10y_2y_bps"),
            "investor_flow": raw_th.get("investor_flow"),
            "market_breadth": raw_th.get("market_breadth"),
            "valuation": raw_th.get("valuation"),
            "physical_gold": raw_th.get("physical_gold"),
        }

    macro_risk_scenarios: List[Dict[str, Any]] = []
    for sc in (ms_dict.get("risk_scenarios") or [])[:6]:
        if isinstance(sc, dict):
            macro_risk_scenarios.append({
                "tail_risk": sc.get("tail_risk"),
                "probability": sc.get("probability"),
                "impact": sc.get("impact"),
                "trigger_to_activate": sc.get("trigger_to_activate"),
                "mitigation_strategy": sc.get("mitigation_strategy"),
                "hedge_purpose": sc.get("hedge_purpose"),
                "early_warning_indicators": list(sc.get("early_warning_indicators") or []),
            })

    macro_context = {
        "macro_regime": opt_input.macro_regime,
        "macro_fx_view": opt_input.macro_fx_view,
        "macro_evaluated_at": ms_dict.get("evaluated_at"),
        "macro_conviction_level": ms_dict.get("conviction_level"),
        "macro_conviction_rationale": ms_dict.get("conviction_rationale"),
        "macro_regime_probabilities": dict(ms_dict.get("regime_probabilities") or {}),
        "macro_focus_themes": [str(x) for x in (ms_dict.get("focus_themes") or []) if str(x).strip()],
        "macro_regional_states": macro_regional_states,
        "thailand_market_stance": th_stance_compact,
        "macro_risk_scenarios": macro_risk_scenarios,
        "macro_leading_sectors": list(opt_input.macro_leading_sectors),
        "macro_lagging_sectors": list(opt_input.macro_lagging_sectors),
        "macro_region_scores": {k: float(v) for k, v in opt_input.macro_region_scores.items()},
        "external_nav_thb": float(opt_input.external_nav_thb),
        "pvd_total_nav_thb": float(opt_input.pvd_total_nav_thb),
        "monthly_contribution_thb": float(opt_input.monthly_contribution_thb),
        "external_asset_class_weights_pct": {
            k: float(v) for k, v in opt_input.external_asset_class_weights_pct.items()
        },
        "external_sector_weights_pct": {
            k: float(v) for k, v in sorted(opt_input.external_sector_weights_pct.items(), key=lambda x: -x[1])[:12]
        },
        "external_stock_weights_pct": {
            k: float(v) for k, v in sorted(opt_input.external_stock_weights_pct.items(), key=lambda x: -x[1])[:15]
        },
    }
    return macro_context


class PvdCorpusReaderAdapter(PvdCorpusReaderPort):
    """Captures current PVD menu, Quant/AI recommendations, 6-mode matrix, and macro/axis context."""

    def __init__(
        self,
        pvd_service: PvdAllocationService,
        sidecar_port: Optional[PvdSidecarPort] = None,
        intel_reader: Optional[Any] = None,
    ) -> None:
        self._svc = pvd_service
        self._sidecar_port = sidecar_port
        self._intel_reader = intel_reader

    def _saved_ai_answer(
        self, pid: str, warnings: List[str], readiness_dto: PvdDataReadinessDTO, ext_portfolios: Any,
        opt_input: PvdOptimizationInput, quant_dict: Dict[str, Any],
    ) -> Tuple[Optional[Dict[str, Any]], Any]:
        """Deterministically replay cached AI signals without risking an unexpected LLM network call."""
        active_ai_dict: Optional[Dict[str, Any]] = None
        cached_sidecar = self._sidecar_port.load_latest_ai_cache(portfolio_id=pid) if self._sidecar_port else None
        if cached_sidecar is not None and cached_sidecar.signals:
            ai_signals_domain = {
                code: AiFundSignal(
                    fund_code=sig.fund_code,
                    conviction_tilt_pct=Decimal(str(sig.conviction_tilt_pct)),
                    fx_alignment=sig.fx_alignment,
                    rationale=sig.rationale,
                    risk_flags=list(sig.risk_flags),
                    evidence_refs=list(sig.evidence_refs),
                )
                for code, sig in cached_sidecar.signals.items()
            }
            ai_res = optimize_pvd_allocation(replace(opt_input, ai_signals=ai_signals_domain))
            if ai_res.is_valid:
                quant_base_weights = {
                    k: float(v) for k, v in (quant_dict.get("existing_weights_pct") or {}).items()
                }
                ai_dto = self._svc._result_to_response_dto(
                    result=ai_res,
                    mode="ai_assisted",
                    readiness=readiness_dto,
                    ext_portfolios=ext_portfolios,
                    quant_baseline_weights=quant_base_weights,
                    ai_summary=cached_sidecar.ai_summary,
                )
                active_ai_dict = ai_dto.model_dump()
                active_ai_dict["cached_generated_at"] = cached_sidecar.generated_at
        else:
            warnings.append("ยังไม่มีผลวิเคราะห์ AI-Assisted ที่บันทึกไว้ (ส่งออกเฉพาะ Quant Baseline และตาราง 6 โหมด)")
        return active_ai_dict, cached_sidecar

    def _strategy_matrix(self, pid: str) -> List[Dict[str, Any]]:
        """Full 6-mode deterministic matrix (Standalone vs Total-Wealth x Macro / Strategic / Risk-Parity)."""
        strategy_matrix: List[Dict[str, Any]] = []
        for scope in ("standalone", "total_wealth"):
            for strategy in ("macro_tilted", "strategic_core", "risk_parity"):
                req = PvdRecommendRequestDTO(scope=scope, strategy=strategy)
                m_res = self._svc.recommend_quant(portfolio_id=pid, req=req)
                ae = m_res.after_exposure
                active_picks = [
                    {
                        "fund_code": r.fund_code,
                        "display_name": r.display_name,
                        "asset_class": r.asset_class,
                        "weight_pct": r.recommended_weight_pct,
                        "dca_weight_pct": r.monthly_dca_weight_pct,
                    }
                    for r in sorted(m_res.recommendations, key=lambda x: (-x.recommended_weight_pct, x.fund_code))
                    if r.recommended_weight_pct > 0
                ]
                strategy_matrix.append({
                    "scope": scope,
                    "strategy": strategy,
                    "is_valid": m_res.is_valid,
                    "equity_pct": ae.equity_pct,
                    "fixed_income_pct": ae.fixed_income_pct,
                    "gold_pct": ae.gold_pct,
                    "pvd_volatility_pct": ae.pvd_volatility_pct,
                    "active_share_pct": m_res.active_share_pct,
                    "effective_funds_count": ae.effective_funds_count,
                    "picks": active_picks,
                })
        return strategy_matrix

    def _read_research_intel(
        self, raw_meta: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
        """Bottom-Up Research Intel (Matched Equity Sidecars, Active Theses & Recent News)."""
        top_tickers: List[str] = list(raw_meta.get("all_top_tickers") or [])
        matched_sidecars_summary: Dict[str, Dict[str, Any]] = {}
        matched_theses: Dict[str, Any] = {}
        recent_news: List[Dict[str, Any]] = []
        if self._intel_reader is not None:
            try:
                all_sc = self._intel_reader.get_equity_sidecars() or {}
                for tk in top_tickers:
                    base_tk = tk.split("/", 1)[0].strip() if "/" in tk else tk
                    sc = next(
                        (all_sc[k] for k in dict.fromkeys([tk, base_tk, with_thai_suffix(base_tk), with_thai_suffix(tk)]) if all_sc.get(k)),
                        None,
                    )
                    if sc is not None:
                        matched_sidecars_summary[tk] = {
                            "core_conviction_score": float(sc.core_conviction) if sc.core_conviction is not None else None,
                            "price_stage": sc.price_stage,
                            "upside_12m_pct": float(sc.upside_12m_pct) if sc.upside_12m_pct is not None else None,
                            "verdict": sc.action_stance,
                        }
            except Exception:
                pass
            try:
                matched_theses = self._intel_reader.get_theses_for_tickers(top_tickers) or {}
            except Exception:
                matched_theses = {}
            try:
                recent_news = self._intel_reader.get_recent_news_digest(limit=8) or []
            except Exception:
                recent_news = []

        research_intel = {
            "matched_sidecars": matched_sidecars_summary,
            "matched_theses": matched_theses,
            "recent_news": recent_news,
        }
        return research_intel, matched_sidecars_summary, matched_theses, recent_news

    def capture_snapshot(self, portfolio_id: str = "default") -> PvdCorpusSnapshot:
        pid = (portfolio_id or "default").strip() or "default"
        now_iso = _utc_now_iso()
        warnings: List[str] = []

        menu_dto = self._svc.get_menu(portfolio_id=pid)
        menu_dict = menu_dto.model_dump()

        opt_input, readiness_dto, ext_portfolios, raw_meta = self._svc._build_optimization_context(
            portfolio_id=pid,
            req=None,
        )
        quant_dto = self._svc.recommend_quant(portfolio_id=pid)
        quant_dict = quant_dto.model_dump()

        # Deterministically replay cached AI signals without risking an unexpected LLM network call
        active_ai_dict, cached_sidecar = self._saved_ai_answer(
            pid, warnings, readiness_dto, ext_portfolios, opt_input, quant_dict,
        )

        # Full 6-mode deterministic matrix (Standalone vs Total-Wealth x Macro / Strategic / Risk-Parity)
        strategy_matrix = self._strategy_matrix(pid)

        # Detailed per-fund metrics & Look-Through
        fund_metrics_rows = _describe_funds(raw_meta, opt_input)

        axis_targets_dict = (
            {k: float(v) for k, v in opt_input.axis_asset_targets.items()}
            if opt_input.axis_asset_targets
            else None
        )
        raw_axis_snap = raw_meta.get("axis_snap")
        axis_snapshot_dict: Optional[Dict[str, Any]] = None
        if isinstance(raw_axis_snap, dict):
            axis_snapshot_dict = raw_axis_snap
        elif hasattr(raw_axis_snap, "model_dump"):
            axis_snapshot_dict = raw_axis_snap.model_dump()

        # Euler Risk Contributions & Pairwise Correlations
        risk_analytics, pairwise_corr_dict = _risk_analytics(opt_input, quant_dict, active_ai_dict)

        # Bottom-Up Research Intel (Matched Equity Sidecars, Active Theses & Recent News)
        research_intel, matched_sidecars_summary, matched_theses, recent_news = self._read_research_intel(raw_meta)
        _mark_saved_answer(
            quant_dto, active_ai_dict, cached_sidecar, matched_sidecars_summary, matched_theses, recent_news,
        )
        macro_context = _macro_context(raw_meta, opt_input)

        readiness_dict = readiness_dto.model_dump()
        ext_list = [p.model_dump() for p in ext_portfolios]

        warnings.extend(raw_meta.get("dividend_warnings") or [])
        if not readiness_dto.has_investor_axis:
            warnings.append("ยังไม่ได้ยืนยัน Investor Axis สำหรับพอร์ตนี้ (ใช้ Risk Profile สำรองแทน)")
        if not readiness_dto.has_macro_strategy:
            warnings.append("ยังไม่มีรายงาน Macro Strategy ล่าสุดในระบบ")

        return PvdCorpusSnapshot(
            portfolio_id=pid,
            plan_name=menu_dto.plan_name or f"PVD Plan ({pid})",
            snapshot_at=now_iso,
            menu=menu_dict,
            active_quant=quant_dict,
            active_ai=active_ai_dict,
            strategy_matrix=strategy_matrix,
            readiness=readiness_dict,
            external_portfolios=ext_list,
            axis_targets=axis_targets_dict,
            axis_snapshot=axis_snapshot_dict,
            macro_context=macro_context,
            fund_metrics=fund_metrics_rows,
            risk_analytics=risk_analytics,
            research_intel=research_intel,
            metadata={
                "counts": {
                    "total_funds": len(fund_metrics_rows),
                    "active_quant_funds": sum(
                        1 for r in (quant_dict.get("recommendations") or []) if (r.get("recommended_weight_pct") or 0) > 0
                    ),
                    "has_ai_overlay": active_ai_dict is not None,
                    "external_portfolios_included": sum(1 for p in ext_list if p.get("included")),
                    "look_through_funds": readiness_dto.funds_with_look_through_count,
                    "nav_history_funds": readiness_dto.funds_with_nav_history_count,
                    "strategy_modes_simulated": len(strategy_matrix),
                    "matched_sidecars": len(matched_sidecars_summary),
                    "matched_theses": len(matched_theses),
                    "recent_news_count": len(recent_news),
                    "pairwise_correlations_count": len(pairwise_corr_dict),
                },
                "warnings": warnings,
                "axis_confirmed": bool(raw_axis_snap),
            },
        )


def _format_pvd_research_guide(snapshot: PvdCorpusSnapshot) -> str:
    c = snapshot.metadata.get("counts", {})
    constraints = snapshot.menu.get("constraints") or {}
    lines = [
        f"# คู่มือค้นคว้าแผนจัดสรร PVD ({snapshot.plan_name})",
        "",
        f"- **Portfolio ID:** `{snapshot.portfolio_id}`",
        f"- **สร้างชุดข้อมูลเมื่อ:** `{snapshot.snapshot_at}`",
        f"- **Scope / Strategy ปัจจุบัน:** `{constraints.get('default_scope', 'total_wealth')}` / `{constraints.get('default_strategy', 'macro_tilted')}`",
        f"- **Risk Profile:** `{constraints.get('risk_profile', 'axis')}`",
        f"- **จำนวนกองทุนในเมนู:** {c.get('total_funds', 0)} กอง (กองที่เลือกใช้งานรอบปัจจุบัน: {c.get('active_quant_funds', 0)} กอง)",
        f"- **AI-Assisted Overlay:** {'มีข้อมูลบันทึกไว้แล้ว' if c.get('has_ai_overlay') else 'ยังไม่มี (ใช้ Quant Baseline)'}",
        f"- **Look-Through / NAV Coverage:** {c.get('look_through_funds', 0)} / {c.get('nav_history_funds', 0)} กอง",
        "",
        "## สารบัญเอกสารใน Notebook นี้",
        "1. `01-allocation-plan.md` — ตารางสัดส่วนแนะนำ (Quant vs AI-Assisted), ส่วนต่าง (฿/%), Smart DCA และตารางเทียบ 6 โหมด",
        "2. `02-fund-menu-and-metrics.md` — คุณลักษณะ ความเสี่ยง ผลตอบแทน (CAGR/1Y/Vol/MDD) ค่าธรรมเนียม (TER) และไส้ในของทุกกองทุน",
        "3. `03-total-wealth-and-context.md` — เป้า Investor Axis, บริบทความมั่งคั่งรวม (Total-Wealth), Macro Regime และหลักฐาน AI",
        "4. `04-structured-appendix.md` — ข้อมูลตัวเลขเชิงโครงสร้างฉบับเต็ม (JSON) สำหรับตรวจสอบย้อนกลับ",
        "",
        "## ตัวอย่างคำถามสำหรับใช้ถาม NotebookLM",
        "- ช่วยวิจารณ์แผนจัดสรร PVD รอบปัจจุบันเทียบระหว่างโหมด `Macro-Tilted`, `Strategic` และ `Risk-Parity` ว่ามีจุดแข็งและจุดเสี่ยงต่างกันอย่างไร?",
        "- พอร์ต Total-Wealth ของฉันกำลังกระจุกตัวใน Sector หรือหุ้นรายตัวไหนมากเกินไปหรือไม่ และการจัดสรร PVD รอบนี้ช่วยถ่วงดุลได้จริงไหม?",
        "- ในบรรดากองทุนที่ถูกตัดเป็น 0% มีกองไหนที่น่าสนใจเป็นพิเศษ (เช่น ค่าธรรมเนียมต่ำหรือผลตอบแทนดี) และทำไมตัวคำนวณถึงไม่เลือก?",
        "- หากสภาวะเศรษฐกิจเปลี่ยนจาก Reflation เป็น Stagflation หรือ Recession พอร์ตนี้ควรปรับลด-เพิ่มกองทุนไหนบ้าง?",
    ]
    return "\n".join(lines)


def _format_pvd_allocation_plan(snapshot: PvdCorpusSnapshot) -> str:
    q = snapshot.active_quant
    ai = snapshot.active_ai
    q_ae = q.get("after_exposure") or {}
    q_be = q.get("before_exposure") or {}
    monthly_thb = float((snapshot.macro_context or {}).get("monthly_contribution_thb") or 0)

    lines = [
        f"# แผนจัดสรร PVD ปัจจุบัน — {snapshot.plan_name}",
        "",
        "## 1. ภาพรวมผลคำนวณ Quant Baseline",
        f"- **Active Share / Drift:** {q.get('active_share_pct', 0)}% ({'แนะนำสับเปลี่ยนเงินเดิม' if q.get('switch_recommended') else 'ปรับเฉพาะเงินนำส่งใหม่'})",
        f"- **เหตุผลเกณฑ์สับเปลี่ยน:** {q.get('switch_reason', '')}",
        f"- **เงินนำส่งรายเดือน (Monthly Contribution):** ฿{monthly_thb:,.2f}/เดือน",
        f"- **ความผันผวนคาดการณ์ (ต่อปี):** {q_ae.get('pvd_volatility_pct', 0)}% (เดิม {q_be.get('pvd_volatility_pct', 0)}%)",
        f"- **สัดส่วนสินทรัพย์หลังปรับ (หุ้น / หนี้ / ทอง):** {q_ae.get('equity_pct', 0)}% / {q_ae.get('fixed_income_pct', 0)}% / {q_ae.get('gold_pct', 0)}%",
        f"- **Effective Funds / HHI:** {q_ae.get('effective_funds_count', 0)} / {q_ae.get('hhi', 0)}",
        "",
        "### ตารางสัดส่วนแนะนำ (Quant Baseline)",
        "| กองทุน | ชื่อ | ประเภท | เดิม (%) | แนะนำ (%) | DCA ใหม่ (%) | DCA (฿/ด.) | ปรับ (฿) | TRC ความเสี่ยง (%) | ที่มาและ Action |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    excluded_recs = []
    for rec in q.get("recommendations") or []:
        if (rec.get("recommended_weight_pct") or 0) <= 0 and (rec.get("current_weight_pct") or 0) <= 0:
            excluded_recs.append(rec)
            continue
        attr = rec.get("attribution") or {}
        dca_amt = float(rec.get("monthly_dca_amount_thb") or 0)
        trc_val = rec.get("risk_contribution_pct")
        trc_str = f"{float(trc_val):.2f}%" if trc_val is not None else "-"
        lines.append(
            f"| `{rec['fund_code']}` | {rec['display_name']} | {rec['asset_class']} | "
            f"{rec['current_weight_pct']}% | **{rec['recommended_weight_pct']}%** | "
            f"{rec['monthly_dca_weight_pct']}% | ฿{dca_amt:,.0f} | {rec['delta_value_thb']:,.0f} | "
            f"{trc_str} | {rec['action_code']}: {attr.get('summary_reason', '')} |"
        )

    if excluded_recs:
        lines.extend([
            "",
            "### กองทุนในเมนูที่ไม่ได้ถูกเลือกรอบนี้ (สัดส่วนแนะนำ 0% และเหตุผลการคัดออก)",
            "| กองทุน | ชื่อ | ประเภท | Action | ฐาน SAA (%) | Macro Tilt (%) | Overlap (%) | เหตุผลการคัดออก |",
            "|---|---|---|---|---:|---:|---:|---|",
        ])
        for rec in excluded_recs:
            attr = rec.get("attribution") or {}
            lines.append(
                f"| `{rec['fund_code']}` | {rec['display_name']} | {rec['asset_class']} | "
                f"{rec.get('action_code', '-')} | {float(attr.get('saa_base_pct') or 0):.2f}% | "
                f"{float(attr.get('macro_tilt_pct') or 0):+.2f}% | {float(attr.get('overlap_adjustment_pct') or 0):+.2f}% | "
                f"{attr.get('summary_reason', '')} |"
            )

    if ai is not None:
        ai_ae = ai.get("after_exposure") or {}
        lines.extend([
            "",
            "## 2. เปรียบเทียบผล AI-Assisted (±5% Qualitative Overlay)",
            f"- **สร้างผล AI เมื่อ:** `{ai.get('cached_generated_at') or ai.get('evaluated_at')}`",
            f"- **ตรงกับเงื่อนไขแผนปัจจุบัน:** {'ใช่' if ai.get('cache_matches_current_plan', True) else 'ไม่ใช่ (เงื่อนไขแผนมีการเปลี่ยนแปลงภายหลัง)'}",
            f"- **สรุปจาก AI:** {ai.get('ai_summary') or '-'}",
            f"- **ความผันผวนหลังปรับ AI:** {ai_ae.get('pvd_volatility_pct', 0)}% | หุ้น/หนี้/ทอง: {ai_ae.get('equity_pct', 0)}% / {ai_ae.get('fixed_income_pct', 0)}% / {ai_ae.get('gold_pct', 0)}%",
            "",
            "| กองทุน | ปกติ Quant (%) | AI แนะนำ (%) | ส่วนต่าง | Conviction Tilt | FX | เหตุผลและหลักฐาน AI |",
            "|---|---:|---:|---:|---:|---|---|",
        ])
        q_weights = q.get("existing_weights_pct") or {}
        for rec in ai.get("recommendations") or []:
            qw = float(q_weights.get(rec["fund_code"], 0))
            aw = float(rec.get("recommended_weight_pct") or 0)
            sig = rec.get("ai_signal")
            if qw <= 0 and aw <= 0 and not sig:
                continue
            diff = round(aw - qw, 2)
            diff_str = f"{diff:+.2f}%" if diff != 0 else "0%"
            tilt = f"{sig['conviction_tilt_pct']:+.2f}%" if sig else "-"
            fx_al = sig.get("fx_alignment", "-") if sig else "-"
            rat = sig.get("rationale", "-") if sig else "-"
            ev = ", ".join(sig.get("evidence_refs") or []) if sig else ""
            flags = ", ".join(sig.get("risk_flags") or []) if sig else ""
            lines.append(
                f"| `{rec['fund_code']}` | {qw:.0f}% | **{aw:.0f}%** | {diff_str} | {tilt} | {fx_al} | {rat}"
                + (f" *(อ้างอิง: {ev})*" if ev else "")
                + (f" (⚠️ ความเสี่ยง: {flags})" if flags else "")
                + " |"
            )

    lines.extend([
        "",
        "## 3. เมทริกซ์เปรียบเทียบครบทั้ง 6 โหมด (Standalone vs Total-Wealth × 3 กลยุทธ์)",
        "| Scope | กลยุทธ์ | หุ้น / หนี้ / ทอง | Vol (ปี) | Active Share | กองทุนที่เลือกและสัดส่วน |",
        "|---|---|---|---:|---:|---|",
    ])
    for row in snapshot.strategy_matrix:
        picks_str = ", ".join(f"{p['fund_code']} {p['weight_pct']:.0f}%" for p in row.get("picks") or [])
        lines.append(
            f"| `{row['scope']}` | `{row['strategy']}` | "
            f"{row['equity_pct']:.1f}% / {row['fixed_income_pct']:.1f}% / {row['gold_pct']:.1f}% | "
            f"{row['pvd_volatility_pct']:.2f}% | {row['active_share_pct']:.1f}% | {picks_str} |"
        )
    return "\n".join(lines)


def _format_pvd_fund_menu_and_metrics(snapshot: PvdCorpusSnapshot) -> str:
    lines = [
        "# รายละเอียดกองทุนในเมนู PVD และข้อมูลสถิติความเสี่ยง–ผลตอบแทน",
        "",
        "| รหัส | ชื่อกองทุน | Proxy | กลุ่มสินทรัพย์ | ภูมิภาค | FX | Risk | สถานะ | เดิม (%) | Vol (ปี) | CAGR | 1Y | Max DD | TER | ผลตอบแทน |",
        "|---|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for m in snapshot.fund_metrics:
        cagr = f"{m['return_multi_year_pct']:.2f}%" if m.get("return_multi_year_pct") is not None else "N/A"
        r1y = f"{m['return_1y_pct']:.2f}%" if m.get("return_1y_pct") is not None else "N/A"
        mdd = f"{m['max_drawdown_pct']:.2f}%" if m.get("max_drawdown_pct") is not None else "N/A"
        basis_lbl = {"TOTAL_RETURN": "รวมปันผล", "NAV_PRICE_ONLY": "ไม่รวมปันผล"}.get(m.get("return_basis") or "", "N/A")
        if m.get("dividend_data_quality") == "PARTIAL":
            basis_lbl += " (ข้อมูลอาจไม่ครบ)"
        risk_lbl = str(m["risk_level"]) if m.get("risk_level") is not None else "-"
        mode_lbl = m.get("selection_mode", "include")
        if mode_lbl == "lock" and m.get("locked_weight_pct") is not None:
            mode_lbl = f"lock ({m['locked_weight_pct']}%)"
        elif mode_lbl == "exclude" and m.get("exclude_reason"):
            mode_lbl = f"exclude ({m['exclude_reason']})"
        lines.append(
            f"| `{m['fund_code']}` | {m['display_name']} | `{m.get('proxy_symbol') or '-'}` | "
            f"{m['asset_class']} | {m['region']} | {m['fx_hedged']} | {risk_lbl} | {mode_lbl} | "
            f"{m['current_weight_pct']:.2f}% | {m['annualized_vol_pct']:.2f}% | {cagr} | {r1y} | {mdd} | "
            f"{m['expense_ratio_pct']:.2f}% | {basis_lbl} |"
        )

    notes = [f"- `{m['fund_code']}`: {m['dividend_note']}" for m in snapshot.fund_metrics if m.get("dividend_note")]
    lines.extend([
        "",
        "> Vol, CAGR, 1Y และ Max DD ของกองที่ระบุว่า \"รวมปันผล\" คำนวณโดยนำปันผลก่อนหักภาษีไปลงทุนต่อที่ NAV วัน XD",
    ])
    if notes:
        lines.extend(["", "### ข้อจำกัดของข้อมูลปันผล", *notes])

    lines.extend(["", "## ไส้ในรายกองทุน (Look-Through Sectors, Master Fund & Top Holdings)"])
    for m in snapshot.fund_metrics:
        secs = m.get("top_sectors") or {}
        holdings = m.get("top_holdings") or []
        stks = m.get("top_stocks") or {}
        master = m.get("master_fund_name")
        master_tk = m.get("master_fund_ticker")
        as_of = m.get("look_through_as_of")
        if not secs and not holdings and not stks and not master:
            continue
        sec_str = ", ".join(f"{k}: {v:.1f}%" for k, v in secs.items())
        if holdings:
            holding_str = ", ".join(
                f"{h['name']} ({h['ticker']}): {float(h.get('percent') or 0):.2f}%"
                if h.get("ticker")
                else f"{h['name']}: {float(h.get('percent') or 0):.2f}%"
                for h in holdings
            )
        else:
            holding_str = ", ".join(f"{k}: {v:.1f}%" for k, v in stks.items())
        as_of_suffix = f" · ข้อมูล ณ `{as_of}`" if as_of else ""
        lines.append(f"### `{m['fund_code']}` — {m['display_name']} (Proxy: `{m.get('proxy_symbol') or '-'}`{as_of_suffix})")
        if master:
            master_txt = f"{master} (`{master_tk}`)" if master_tk else str(master)
            lines.append(f"- **Master Fund:** {master_txt}")
        if sec_str:
            lines.append(f"- **Sectors:** {sec_str}")
        if holding_str:
            lines.append(f"- **Top Holdings:** {holding_str}")
        lines.append("")

    # Risk Contribution (TRC%) and Pairwise Correlation Matrix
    ra = snapshot.risk_analytics or {}
    q_trc = ra.get("quant_risk_contributions_pct") or {}
    ai_trc = ra.get("ai_risk_contributions_pct") or {}
    pairwise = ra.get("pairwise_correlations") or {}
    q_weights = (snapshot.active_quant or {}).get("existing_weights_pct") or {}

    if q_trc or ai_trc:
        lines.extend([
            "## สัดส่วนความเสี่ยงรายกองทุน (Euler Risk Contribution TRC%)",
            "| กองทุน | น้ำหนัก Quant (%) | TRC ความเสี่ยง Quant (%) | TRC ความเสี่ยง AI (%) |",
            "|---|---:|---:|---:|",
        ])
        all_trc_codes = sorted(set(q_trc.keys()).union(ai_trc.keys()))
        for code in all_trc_codes:
            qw = float(q_weights.get(code, 0))
            qt = f"{float(q_trc[code]):.2f}%" if code in q_trc else "-"
            at = f"{float(ai_trc[code]):.2f}%" if code in ai_trc else "-"
            lines.append(f"| `{code}` | {qw:.0f}% | {qt} | {at} |")
        lines.append("")

    if pairwise:
        active_codes = {
            c for c, w in q_weights.items() if float(w or 0) > 0
        }
        if snapshot.active_ai:
            for c, w in (snapshot.active_ai.get("existing_weights_pct") or {}).items():
                if float(w or 0) > 0:
                    active_codes.add(c)
        lines.extend([
            "## Correlation Matrix (ค่าสหสัมพันธ์จาก NAV จริงของกองทุนที่ใช้งาน/แกนหลัก)",
            f"*(แสดงครบทุกคู่ที่เกี่ยวข้องกับกองทุนที่ใช้งาน — เมทริกซ์ฉบับเต็มทั้ง {len(pairwise)} คู่อยู่ใน `04-structured-appendix.md`)*",
            "| กองทุน A | กองทุน B | Correlation |",
            "|---|---|---:|",
        ])

        def _format_corr_row(pair_key: str, corr_val: float) -> str:
            parts = [p.strip() for p in pair_key.split("|")]
            if len(parts) == 2:
                return f"| `{parts[0]}` | `{parts[1]}` | {float(corr_val):.4f} |"
            safe_key = pair_key.replace("|", "↔")
            return f"| `{safe_key}` | - | {float(corr_val):.4f} |"

        shown_pairs = 0
        for pair_key, corr_val in pairwise.items():
            parts_p = [p.strip() for p in pair_key.split("|")]
            if active_codes and len(parts_p) == 2:
                if parts_p[0] not in active_codes and parts_p[1] not in active_codes:
                    continue
            lines.append(_format_corr_row(pair_key, corr_val))
            shown_pairs += 1
        if shown_pairs == 0:
            for pair_key, corr_val in list(pairwise.items())[:25]:
                lines.append(_format_corr_row(pair_key, corr_val))
        lines.append("")

    return "\n".join(lines)


def _add_investment_axis(ax: Dict[str, Any], lines: List[str]) -> None:
    if ax:
        lines.extend(["", "### แกนหลักการลงทุน (Investor Axis — 8 หัวข้อยืนยัน)"])
        if ax.get("basic_policy"):
            lines.append(f"- **หัวข้อ 1 — นโยบายหลัก (Basic Policy):** {ax.get('basic_policy')}")

        risk_limits = ax.get("risk_limits")
        if isinstance(risk_limits, dict) and risk_limits:
            lines.append("- **หัวข้อ 2 — กรอบความเสี่ยงและข้อจำกัด (Risk Limits):**")
            for k, v in risk_limits.items():
                if isinstance(v, dict):
                    val = v.get("value")
                    unit = str(v.get("unit") or "").strip()
                    basis = str(v.get("calculation_basis") or "").strip()
                    val_str = f"{val} {unit}".strip() if val is not None else "-"
                    extra = f" — {basis}" if basis else ""
                    lines.append(f"  - `{k}`: {val_str}{extra}")
                else:
                    lines.append(f"  - `{k}`: {v}")

        invest_targets = [str(x) for x in (ax.get("invest_targets") or []) if str(x).strip()]
        exclude_targets = [str(x) for x in (ax.get("exclude_targets") or []) if str(x).strip()]
        if invest_targets or exclude_targets:
            lines.append("- **หัวข้อ 3 — ขอบเขตสินทรัพย์ (Targets & Exclusions):**")
            if invest_targets:
                lines.append(f"  - สินทรัพย์ที่ลงทุน: {', '.join(invest_targets)}")
            if exclude_targets:
                lines.append(f"  - สินทรัพย์ที่ยกเว้น (Exclude): {', '.join(exclude_targets)}")

        primary_methods = [str(x) for x in (ax.get("primary_methods") or []) if str(x).strip()]
        secondary_methods = [str(x) for x in (ax.get("secondary_methods") or []) if str(x).strip()]
        if primary_methods or secondary_methods:
            lines.append("- **หัวข้อ 4 — วิธีวิเคราะห์และคัดเลือก (Investment Methods):**")
            if primary_methods:
                lines.append(f"  - วิธีหลัก: {', '.join(primary_methods)}")
            if secondary_methods:
                lines.append(f"  - วิธีรอง: {', '.join(secondary_methods)}")

        if ax.get("investment_horizon") or ax.get("target_portfolio_value_thb") or ax.get("horizon_years"):
            horizon_txt = ax.get("investment_horizon") or f"{ax.get('horizon_years') or '-'} ปี"
            extras = []
            if ax.get("target_portfolio_value_thb"):
                extras.append(f"เป้าหมาย ฿{float(ax.get('target_portfolio_value_thb') or 0):,.0f}")
            if ax.get("max_drawdown_pct") is not None:
                extras.append(f"Max Drawdown Tolerance: {ax.get('max_drawdown_pct')}%")
            suffix = f" ({' · '.join(extras)})" if extras else ""
            lines.append(f"- **หัวข้อ 5 — กรอบระยะเวลาลงทุน (Investment Horizon):** {horizon_txt}{suffix}")

        if ax.get("allocation_basis") or ax.get("rebalance_frequency") or ax.get("rebalance_rule") or ax.get("allocation_rows"):
            lines.append("- **หัวข้อ 6 — โครงสร้างสัดส่วนและรอบ Rebalance:**")
            if ax.get("allocation_basis"):
                lines.append(f"  - หลักการจัดสรร (Allocation Basis): {ax.get('allocation_basis')}")
            if ax.get("rebalance_frequency") or ax.get("rebalance_rule"):
                reb_txt = f"{ax.get('rebalance_frequency') or ''} {ax.get('rebalance_rule') or ''}".strip()
                lines.append(f"  - รอบและเกณฑ์ Rebalance: {reb_txt}")
            if ax.get("allocation_rows"):
                lines.extend(["", "| หมวดสินทรัพย์ | เป้า (%) | บทบาทในพอร์ต |", "|---|---:|---|"])
                for row in ax.get("allocation_rows") or []:
                    if isinstance(row, dict):
                        cname = row.get("category_name") or row.get("category") or "-"
                        tpct = row.get("target_percent") or 0
                        desc = row.get("role_description") or "-"
                        lines.append(f"| {cname} | {tpct}% | {desc} |")

        role_models = [str(x) for x in (ax.get("role_models") or []) if str(x).strip()]
        if role_models:
            lines.append(f"- **หัวข้อ 7 — ต้นแบบการลงทุน (Role Models):** {', '.join(role_models)}")

        non_actions = [str(x) for x in (ax.get("non_actions") or []) if str(x).strip()]
        principles = [str(x) for x in (ax.get("principles") or []) if str(x).strip()]
        if non_actions or principles:
            lines.append("- **หัวข้อ 8 — ข้อห้ามและหลักการลงทุน (Non-Actions & Principles):**")
            for item in non_actions:
                lines.append(f"  - ข้อห้าม: {item}")
            for item in principles:
                lines.append(f"  - หลักการ: {item}")


def _add_economy_view(mc: Dict[str, Any], lines: List[str]) -> None:
    if mc.get("macro_evaluated_at"):
        lines.append(f"- **ประเมินรายงาน Macro เมื่อ:** `{mc['macro_evaluated_at']}`")

    regime_probs = mc.get("macro_regime_probabilities") or {}
    if isinstance(regime_probs, dict) and regime_probs:
        probs_str = ", ".join(
            f"{k} {float(v) * 100:.0f}%"
            for k, v in sorted(regime_probs.items(), key=lambda x: -float(x[1] or 0))
        )
        lines.append(f"- **ความน่าจะเป็นภาวะเศรษฐกิจ (Regime Probabilities):** {probs_str}")

    if mc.get("macro_conviction_level") or mc.get("macro_conviction_rationale"):
        conv_lvl = mc.get("macro_conviction_level") or "-"
        conv_rat = mc.get("macro_conviction_rationale") or ""
        lines.append(f"- **ระดับความเชื่อมั่น (Conviction `{conv_lvl}`):** {conv_rat}".strip())

    focus_themes = mc.get("macro_focus_themes") or []
    if focus_themes:
        lines.extend(["", "### ธีมหลักมหภาค (Focus Themes)"])
        for th in focus_themes:
            lines.append(f"- {th}")

    reg_states = mc.get("macro_regional_states") or {}
    if isinstance(reg_states, dict) and reg_states:
        lines.extend([
            "",
            "### ประเมินภาวะเศรษฐกิจรายภูมิภาค (Regional Macro Assessments)",
            "| ภูมิภาค | ภาวะเศรษฐกิจ | Growth | Inflation | Monetary |",
            "|---|---|---:|---:|---:|",
        ])
        for reg_name, rdata in sorted(reg_states.items()):
            if not isinstance(rdata, dict):
                continue
            gs = f"{float(rdata['growth_score']):.2f}" if rdata.get("growth_score") is not None else "-"
            inf_s = f"{float(rdata['inflation_score']):.2f}" if rdata.get("inflation_score") is not None else "-"
            mon_s = f"{float(rdata['monetary_score']):.2f}" if rdata.get("monetary_score") is not None else "-"
            lines.append(f"| {reg_name} | {rdata.get('economic_state') or '-'} | {gs} | {inf_s} | {mon_s} |")

    th_stance = mc.get("thailand_market_stance")
    if isinstance(th_stance, dict) and th_stance:
        lines.extend(["", "### มุมมองตลาดทุนไทย (Thailand Market Stance)"])
        if th_stance.get("rationale"):
            lines.append(f"- **บทวิเคราะห์:** {th_stance['rationale']}")
        flow = th_stance.get("investor_flow") or {}
        if isinstance(flow, dict) and flow:
            lines.append(
                f"- **กระแสเงินทุน (ล้านบาท):** ต่างชาติ `{flow.get('foreign_net_mb', '-')}` · "
                f"สถาบัน `{flow.get('institution_net_mb', '-')}` · รายย่อย `{flow.get('retail_net_mb', '-')}`"
            )
        breadth = th_stance.get("market_breadth") or {}
        if isinstance(breadth, dict) and breadth:
            lines.append(
                f"- **Market Breadth:** A/D Ratio `{breadth.get('advance_decline_ratio', '-')}` ({breadth.get('sentiment', '-')})"
            )
        val = th_stance.get("valuation") or {}
        if isinstance(val, dict) and val:
            lines.append(
                f"- **Valuation SET:** P/E `{val.get('pe_ratio', '-')}`x · P/BV `{val.get('pbv_ratio', '-')}`x · Div Yield `{val.get('dividend_yield', '-')}%`"
            )
        if th_stance.get("policy_spread_bps") is not None or th_stance.get("yield_curve_spread_10y_2y_bps") is not None:
            lines.append(
                f"- **อัตราดอกเบี้ย & Yield Curve:** Fed-BOT Spread `{th_stance.get('policy_spread_bps', '-')} bps` · "
                f"ThaiBMA 10Y-2Y Spread `{th_stance.get('yield_curve_spread_10y_2y_bps', '-')} bps`"
            )
        pgold = th_stance.get("physical_gold") or {}
        if isinstance(pgold, dict) and pgold.get("bar_sell_thb") is not None:
            lines.append(f"- **ราคาทองคำแท่งในประเทศ:** ฿{float(pgold['bar_sell_thb']):,.0f} ({pgold.get('unit') or 'THB'})")

    risk_scens = mc.get("macro_risk_scenarios") or []
    if risk_scens:
        lines.extend(["", "### ความเสี่ยงหางแถวและเงื่อนไขรับมือ (Macro Risk Scenarios)"])
        for sc in risk_scens:
            if not isinstance(sc, dict):
                continue
            ew = ", ".join(str(x) for x in (sc.get("early_warning_indicators") or []) if str(x).strip())
            lines.append(
                f"- **{sc.get('tail_risk') or '-'}** (Prob: `{sc.get('probability') or '-'}`, Impact: `{sc.get('impact') or '-'}`) — "
                f"Trigger: `{sc.get('trigger_to_activate') or '-'}` · รับมือ: {sc.get('mitigation_strategy') or '-'}"
                + (f" *(Early Warning: {ew})*" if ew else "")
            )


def _add_research_intel(snapshot: PvdCorpusSnapshot, lines: List[str]) -> None:
    intel = snapshot.research_intel or {}
    m_sc = intel.get("matched_sidecars") or {}
    m_th = intel.get("matched_theses") or {}
    r_news = intel.get("recent_news") or []
    lines.extend([
        "",
        "## 5. หลักฐานวิจัยที่ AI ใช้อ้างอิง (Equity Sidecars, Active Theses & Recent News)",
    ])
    if m_sc:
        lines.extend(["### Equity Sidecars (หุ้น Top Holdings ของกองทุน)", "| Ticker | Conviction | Price Stage | Upside 12M | Verdict |", "|---|---:|---|---:|---|"])
        for tk, sc in sorted(m_sc.items()):
            lines.append(
                f"| `{tk}` | {sc.get('core_conviction_score') or '-'} | {sc.get('price_stage') or '-'} | "
                f"{sc.get('upside_12m_pct') or '-'}% | {sc.get('verdict') or '-'} |"
            )
    else:
        lines.append("- ยังไม่มี Equity Sidecar ที่แมตช์กับหุ้น Top Holdings")

    if m_th:
        lines.extend(["", "### Active Theses (ข้อสมมติฐานการลงทุนรายตัว)"])
        for tk, claims in sorted(m_th.items()):
            for cl in (claims if isinstance(claims, list) else [claims]):
                lines.append(f"- **`{tk}`:** {cl}")
    else:
        lines.append("- ยังไม่มี Active Thesis ที่แมตช์กับหุ้นในกองทุน")

    if r_news:
        lines.extend(["", "### ข่าวกรองตลาดล่าสุด (Recent News Digest / Funnel)"])
        for item in r_news:
            dt = item.get("date") or ""
            title = _strip_html_fragments(str(item.get("title") or "")) or "-"
            summ = _strip_html_fragments(str(item.get("summary") or ""))
            lines.append(f"- `[{dt}]` **{title}**" + (f" — {summ}" if summ else ""))
    else:
        lines.append("- ยังไม่มีข่าวล่าสุดในระบบ")


def _format_pvd_total_wealth_and_context(snapshot: PvdCorpusSnapshot) -> str:
    mc = snapshot.macro_context
    q = snapshot.active_quant
    q_ae = q.get("after_exposure") or {}
    q_be = q.get("before_exposure") or {}
    ax = snapshot.axis_snapshot or {}

    lines = [
        "# บริบท Investor Axis, ความมั่งคั่งรวม (Total-Wealth) และ Macro Regime",
        "",
        "## 1. เป้าหมายแกนหลักและวินัยการลงทุน (Investor Axis)",
    ]
    if snapshot.axis_targets:
        lines.append(
            f"- **สัดส่วนเป้าหมาย:** Equity `{snapshot.axis_targets.get('equity', 0)}%` · "
            f"Fixed Income `{snapshot.axis_targets.get('fixed', 0)}%` · Gold `{snapshot.axis_targets.get('gold', 0)}%`"
        )
    else:
        lines.append("- ยังไม่มี Investor Axis ที่ยืนยันแล้ว ระบบใช้ Risk Profile ที่กำหนดในแผน")

    _add_investment_axis(ax, lines)

    lines.extend([
        "",
        "## 2. มหภาคและทิศทางค่าเงิน (Macro Context)",
        f"- **Macro Regime ปัจจุบัน:** `{mc.get('macro_regime') or 'N/A'}`",
        f"- **มุมมองค่าเงิน (FX View):** `{mc.get('macro_fx_view') or 'Neutral / Unspecified'}`",
        f"- **Leading Sectors:** {', '.join(mc.get('macro_leading_sectors') or []) or '-'}",
        f"- **Lagging Sectors:** {', '.join(mc.get('macro_lagging_sectors') or []) or '-'}",
        f"- **Macro Region Scores:** `{json.dumps(mc.get('macro_region_scores') or {}, ensure_ascii=False)}`",
    ])

    _add_economy_view(mc, lines)

    lines.extend([
        "",
        "## 3. พอร์ตลงทุนภายนอกและความมั่งคั่งรวม (Total-Wealth Ring-Fencing)",
        f"- **มูลค่า PVD:** ฿{mc.get('pvd_total_nav_thb', 0):,.2f}",
        f"- **มูลค่าพอร์ตภายนอกที่นับรวม:** ฿{mc.get('external_nav_thb', 0):,.2f}",
        f"- **สัดส่วนสินทรัพย์พอร์ตภายนอก:** `{json.dumps(mc.get('external_asset_class_weights_pct') or {}, ensure_ascii=False)}`",
        "",
        "| External Portfolio | ID | มูลค่า (฿) | รวมใน Total-Wealth |",
        "|---|---|---:|---|",
    ])
    for ext in snapshot.external_portfolios:
        lines.append(
            f"| {ext['name']} | `{ext['portfolio_id']}` | ฿{ext['nav_thb']:,.2f} | "
            f"{'✓ นับรวม' if ext.get('included') else '✗ กันแยกไว้ (เช่น เงินสำรองฉุกเฉิน)'} |"
        )

    ext_secs = mc.get("external_sector_weights_pct") or {}
    ext_stks = mc.get("external_stock_weights_pct") or {}
    if ext_secs:
        lines.extend(["", "### สัดส่วนกลุ่มอุตสาหกรรมในพอร์ตภายนอก (External Sectors)", "| Sector | น้ำหนัก (%) |", "|---|---:|"])
        for sec, val in ext_secs.items():
            lines.append(f"| {sec} | {float(val):.2f}% |")
    if ext_stks:
        lines.extend(["", "### หุ้นรายตัวหลักในพอร์ตภายนอก (External Top Stocks)", "| Ticker | น้ำหนัก (%) |", "|---|---:|"])
        for tk, val in ext_stks.items():
            lines.append(f"| `{tk}` | {float(val):.2f}% |")

    lines.extend([
        "",
        "## 4. Exposure หลังปรับสัดส่วน (Sector & Stock Overlap)",
        f"- **Sector Weights (หลังปรับ):** `{json.dumps(q_ae.get('sector_weights_pct') or {}, ensure_ascii=False)}`",
        f"- **Top Stocks (หลังปรับ):** `{json.dumps(q_ae.get('top_stock_weights_pct') or {}, ensure_ascii=False)}`",
        f"- **Crowded Sectors (>30%):** {', '.join(q_ae.get('crowded_sectors') or []) or 'ไม่มี'}",
        f"- **Sector Weights (ก่อนปรับ):** `{json.dumps(q_be.get('sector_weights_pct') or {}, ensure_ascii=False)}`",
    ])

    _add_research_intel(snapshot, lines)

    return "\n".join(lines)


def _format_pvd_structured_appendix(snapshot: PvdCorpusSnapshot) -> str:
    payload = {
        "portfolio_id": snapshot.portfolio_id,
        "plan_name": snapshot.plan_name,
        "snapshot_at": snapshot.snapshot_at,
        "constraints": snapshot.menu.get("constraints"),
        "axis_targets": snapshot.axis_targets,
        "axis_snapshot": snapshot.axis_snapshot,
        "macro_context": snapshot.macro_context,
        "strategy_matrix": snapshot.strategy_matrix,
        "fund_metrics": snapshot.fund_metrics,
        "risk_analytics": snapshot.risk_analytics,
        "research_intel": snapshot.research_intel,
        "active_quant_recommendations": snapshot.active_quant.get("recommendations"),
        "active_ai_summary": snapshot.active_ai.get("ai_summary") if snapshot.active_ai else None,
        "active_ai_signals": snapshot.active_ai.get("ai_signals") if snapshot.active_ai else None,
        "active_ai_recommendations": snapshot.active_ai.get("recommendations") if snapshot.active_ai else None,
    }
    return "\n".join([
        "# ภาคผนวกข้อมูลเชิงโครงสร้าง (Structured JSON)",
        "",
        "```json",
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        "```",
    ])


class PvdExportBundleBuilder(PvdExportBundlePort):
    """Builds and seals a deterministic frozen PVD export bundle on disk."""

    def __init__(self, export_root: Optional[Path] = None) -> None:
        configured = export_root or os.getenv("PVD_NOTEBOOKLM_EXPORT_DIR") or "data/notebooklm_pvd_exports"
        self._export_root = Path(configured).resolve()

    @property
    def export_root(self) -> Path:
        return self._export_root

    def build_bundle(
        self, export_id: str, snapshot: PvdCorpusSnapshot
    ) -> Tuple[Path, str, Dict[str, Any]]:
        bundle_dir = self._export_root / export_id
        sources_dir = bundle_dir / "sources"
        sources_dir.mkdir(parents=True, exist_ok=True)

        parts: List[Tuple[str, str, str]] = [
            ("00-research-guide.md", "คู่มือค้นคว้า & Prompt ตัวอย่างสำหรับ PVD", _format_pvd_research_guide(snapshot)),
            ("01-allocation-plan.md", "สรุปแผนจัดสรร PVD (Quant vs AI & 6 โหมด)", _format_pvd_allocation_plan(snapshot)),
            ("02-fund-menu-and-metrics.md", "รายละเอียดกองทุน ความเสี่ยง CAGR และ TER", _format_pvd_fund_menu_and_metrics(snapshot)),
            ("03-total-wealth-and-context.md", "Investor Axis, Total-Wealth และ Macro Context", _format_pvd_total_wealth_and_context(snapshot)),
            ("04-structured-appendix.md", "ภาคผนวกข้อมูลเชิงโครงสร้าง (Structured JSON)", _format_pvd_structured_appendix(snapshot)),
        ]

        source_inventory: List[Dict[str, Any]] = []
        files_hasher = hashlib.sha256()
        for filename, title, content in partition_sources(parts):
            file_path = sources_dir / filename
            content_bytes = content.encode("utf-8")
            _atomic_write_to(file_path, content)

            file_hash = _compute_sha256(content_bytes)
            files_hasher.update(filename.encode("utf-8"))
            files_hasher.update(file_hash.encode("utf-8"))

            source_inventory.append({
                "file_name": filename,
                "relative_path": f"sources/{filename}",
                "title": title,
                "size_bytes": len(content_bytes),
                "word_count": len(content.split()),
                "sha256": file_hash,
            })

        bundle_files_hash = files_hasher.hexdigest()

        # Semantic hash excluding fleeting snapshot timestamp
        semantic_payload = {
            "export_format_version": EXPORT_FORMAT_VERSION,
            "pvd_format_version": 2,
            "source_limits": {"max_words": MAX_SOURCE_WORDS, "max_bytes": MAX_SOURCE_BYTES},
            "portfolio_id": snapshot.portfolio_id,
            "menu": snapshot.menu,
            "active_quant": {
                "state_hash": snapshot.active_quant.get("state_hash"),
                "existing_weights_pct": snapshot.active_quant.get("existing_weights_pct"),
                "monthly_dca_weights_pct": snapshot.active_quant.get("monthly_dca_weights_pct"),
            },
            "active_ai": {
                "ai_summary": snapshot.active_ai.get("ai_summary") if snapshot.active_ai else None,
                "existing_weights_pct": snapshot.active_ai.get("existing_weights_pct") if snapshot.active_ai else None,
            },
            "strategy_matrix": snapshot.strategy_matrix,
            "axis_targets": snapshot.axis_targets,
            "axis_snapshot": snapshot.axis_snapshot,
            "macro_context": snapshot.macro_context,
            "fund_metrics": snapshot.fund_metrics,
            "risk_analytics": snapshot.risk_analytics,
            "research_intel": snapshot.research_intel,
        }
        content_hash = hashlib.sha256(
            json.dumps(semantic_payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()

        corpus_data = {
            "snapshot_at": snapshot.snapshot_at,
            "content_hash": content_hash,
            "portfolio_id": snapshot.portfolio_id,
            "plan_name": snapshot.plan_name,
            "menu": snapshot.menu,
            "active_quant": snapshot.active_quant,
            "active_ai": snapshot.active_ai,
            "strategy_matrix": snapshot.strategy_matrix,
            "axis_targets": snapshot.axis_targets,
            "axis_snapshot": snapshot.axis_snapshot,
            "macro_context": snapshot.macro_context,
            "fund_metrics": snapshot.fund_metrics,
            "risk_analytics": snapshot.risk_analytics,
            "research_intel": snapshot.research_intel,
            "metadata": snapshot.metadata,
        }
        _atomic_write_to(bundle_dir / "corpus.json", json.dumps(corpus_data, indent=2, ensure_ascii=False, default=str))

        inventory: Dict[str, Any] = {
            "export_id": export_id,
            "portfolio_id": snapshot.portfolio_id,
            "snapshot_at": snapshot.snapshot_at,
            "content_hash": content_hash,
            "bundle_files_hash": bundle_files_hash,
            "export_format_version": EXPORT_FORMAT_VERSION,
            "total_sources": len(source_inventory),
            "sources": source_inventory,
            "counts": snapshot.metadata.get("counts", {}),
            "warnings": snapshot.metadata.get("warnings", []),
        }
        _atomic_write_to(bundle_dir / "inventory.json", json.dumps(inventory, indent=2, ensure_ascii=False, default=str))
        return bundle_dir, content_hash, inventory

    def cleanup_bundle(
        self, bundle_dir: Path, keep_manifest_path: Optional[str] = None
    ) -> None:
        try:
            existing_dir = Path(keep_manifest_path).parent if keep_manifest_path else None
            if bundle_dir and bundle_dir.is_dir() and existing_dir != bundle_dir:
                shutil.rmtree(bundle_dir, ignore_errors=True)
        except Exception:
            pass

    def read_manifest(self, manifest_path: str) -> Optional[Dict[str, Any]]:
        if not manifest_path:
            return None
        manifest_file = Path(manifest_path)
        if not manifest_file.is_file():
            return None
        try:
            data = json.loads(manifest_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def resolve_bundle_dir(self, manifest_path: Optional[str]) -> Optional[Path]:
        if not manifest_path:
            return None
        bundle_dir = Path(manifest_path).parent
        return bundle_dir if bundle_dir.is_dir() else None


class JsonPvdExportRepositoryAdapter(PvdExportRepositoryPort):
    """Atomic JSON-backed durable repository for PVD NotebookLM exports (zero SQLite schema changes)."""

    def __init__(self, export_root: Optional[Path] = None) -> None:
        configured = export_root or os.getenv("PVD_NOTEBOOKLM_EXPORT_DIR") or "data/notebooklm_pvd_exports"
        self._records_dir = Path(configured).resolve() / "records"
        self._lock = threading.RLock()

    def _record_path(self, export_id: str) -> Path:
        safe_id = Path(export_id).name
        return self._records_dir / f"{safe_id}.json"

    def _load_record(self, path: Path) -> Optional[PvdExportRecord]:
        if not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return PvdExportRecord(**raw)
        except Exception:
            return None

    def _save_record(self, record: PvdExportRecord) -> PvdExportRecord:
        self._records_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_to(self._record_path(record.export_id), json.dumps(asdict(record), indent=2, ensure_ascii=False))
        return record

    def _all_records(self) -> List[PvdExportRecord]:
        if not self._records_dir.is_dir():
            return []
        recs: List[PvdExportRecord] = []
        for p in self._records_dir.glob("pvd_export_*.json"):
            rec = self._load_record(p)
            if rec is not None:
                recs.append(rec)
        recs.sort(key=lambda r: (r.updated_at, r.created_at), reverse=True)
        return recs

    def create(self, record: PvdExportRecord) -> PvdExportRecord:
        with self._lock:
            existing = self.get_by_content_hash(record.portfolio_id, record.content_hash)
            if existing is not None and existing.state in ("queued", "preparing", "uploading", "verifying", "ready", "ready_with_warnings"):
                raise ValueError(f"Duplicate PVD export content_hash for {record.portfolio_id}")
            return self._save_record(record)

    def get_by_id(self, export_id: str) -> Optional[PvdExportRecord]:
        with self._lock:
            return self._load_record(self._record_path(export_id))

    def get_by_content_hash(self, portfolio_id: str, content_hash: str) -> Optional[PvdExportRecord]:
        with self._lock:
            for rec in self._all_records():
                if rec.portfolio_id == portfolio_id and rec.content_hash == content_hash:
                    return rec
            return None

    def get_latest(self, portfolio_id: str) -> Optional[PvdExportRecord]:
        with self._lock:
            for rec in self._all_records():
                if rec.portfolio_id == portfolio_id:
                    return rec
            return None

    def claim_for_execution(self, export_id: str, job_id: str) -> Optional[PvdExportRecord]:
        with self._lock:
            rec = self.get_by_id(export_id)
            if rec is None or rec.state not in ("queued", "preparing", "retrying"):
                return None
            updated = replace(
                rec,
                state="uploading",
                stage="uploading_sources",
                job_id=job_id,
                updated_at=time.time(),
            )
            return self._save_record(updated)

    def update_state(
        self,
        export_id: str,
        state: str,
        stage: str,
        *,
        job_id: Optional[str] = None,
        notebook_id: Optional[str] = None,
        notebook_url: Optional[str] = None,
        manifest_path: Optional[str] = None,
        inventory: Optional[Dict[str, Any]] = None,
        warnings: Optional[List[str]] = None,
        error_code: Optional[str] = None,
        error_message: Optional[str] = None,
        expected_states: Optional[Tuple[str, ...]] = None,
    ) -> Optional[PvdExportRecord]:
        with self._lock:
            rec = self.get_by_id(export_id)
            if rec is None:
                return None
            if expected_states is not None and rec.state not in expected_states:
                return None
            updated = replace(
                rec,
                state=state,
                stage=stage,
                job_id=job_id if job_id is not None else rec.job_id,
                notebook_id=notebook_id if notebook_id is not None else rec.notebook_id,
                notebook_url=notebook_url if notebook_url is not None else rec.notebook_url,
                manifest_path=manifest_path if manifest_path is not None else rec.manifest_path,
                inventory=inventory if inventory is not None else rec.inventory,
                warnings=warnings if warnings is not None else rec.warnings,
                error_code=error_code,
                error_message=error_message,
                updated_at=time.time(),
            )
            return self._save_record(updated)
