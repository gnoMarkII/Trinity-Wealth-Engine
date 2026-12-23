"""LLM Payload Builder for Tier 2 Strategic Playbook Synthesis.

Architecture Layer: core/portfolio_advisory/ (Pure Domain)
Formats deterministic Tier 1 calculation results into a structured, sanitized payload
with strict source timestamps for the LLM Portfolio Synthesizer.
"""
from __future__ import annotations

from typing import Any, Dict

from core.portfolio_advisory.models import AdvisoryActionCode, PortfolioAdvisoryQuantReport

_BUY_ACTIONS = (AdvisoryActionCode.ACCUMULATE_NOW, AdvisoryActionCode.ACCUMULATE_ON_DIP, AdvisoryActionCode.BREAKOUT_BUY)


def build_advisory_llm_payload(report: PortfolioAdvisoryQuantReport) -> Dict[str, Any]:
    """Builds token-efficient, sanitized JSON payload for the Tier 2 LLM synthesizer."""
    cash_plan = report.cash_plan
    radar = report.risk_radar

    holdings_summary = []
    for h in report.holdings_advisory:
        item = {
            "symbol": h.symbol,
            "market": h.market,
            "asset_type": h.asset_type,
            "evaluation_track": h.evaluation_track.value,
            "action_code": h.action_code.value,
            "action_rationale": h.action_rationale,
            "current_weight_pct": float(h.current_weight_pct),
            "target_weight_pct": float(h.target_weight_pct),
            "weight_drift_pct": float(h.weight_drift_pct),
            "is_immediate_execution": h.is_immediate_execution,
        }
        if h.core_conviction_score is not None:
            item["core_conviction_score"] = float(h.core_conviction_score)
        if h.price_stage:
            item["price_stage"] = h.price_stage
        if h.business_conviction_score is not None:
            item["business_conviction_score"] = float(h.business_conviction_score)
        if h.live_upside_12m_pct is not None:
            item["live_upside_12m_pct"] = float(h.live_upside_12m_pct)
        if h.risk_contribution_pct is not None:
            item["risk_contribution_pct"] = float(h.risk_contribution_pct)
        if h.estimated_friction_bps is not None:
            item["estimated_friction_bps"] = float(h.estimated_friction_bps)
        if h.volatility_pct is not None:
            item["volatility_pct"] = float(h.volatility_pct)
        item["volatility_source"] = h.volatility_source
        item["is_volatility_estimated"] = h.is_volatility_estimated
        # A buy zone on a holding without a purchase reads as an order to wait for
        if h.action_code in _BUY_ACTIONS and h.conditional_buy_zone_min is not None and h.conditional_buy_zone_max is not None:
            item["buy_zone"] = f"{h.conditional_buy_zone_min} - {h.conditional_buy_zone_max}"
        if h.lot_sizing:
            item["recommended_lots"] = {
                "board_lot_shares": h.lot_sizing.board_lot_shares,
                "whole_shares": h.lot_sizing.whole_shares,
                "fractional_shares": float(h.lot_sizing.fractional_shares) if h.lot_sizing.fractional_shares is not None else None,
                "amount_native": float(h.lot_sizing.amount_native),
                "native_currency": h.lot_sizing.native_currency,
                "amount_thb": float(h.lot_sizing.amount_thb),
            }
        if h.breached_falsifiers:
            item["breached_falsifiers"] = h.breached_falsifiers
        holdings_summary.append(item)

    quarantined_summary = [
        {"symbol": q.symbol, "reason": q.reason, "guardrail_code": q.guardrail_code}
        for q in report.quarantined_holdings
    ]

    warnings_summary = [
        {"guardrail_code": w.guardrail_code, "ticker": w.ticker, "message": w.message, "severity": w.severity}
        for w in report.anomaly_warnings
    ]

    payload: dict[str, Any] = {
        "evaluated_at": report.evaluated_at,
        "data_mode": report.data_mode.value,
        "portfolio_state_hash": report.portfolio_state_hash,
        "synthesis_input_hash": getattr(report, "synthesis_input_hash", ""),
        "total_nav_thb": float(report.total_nav_thb),
        "cash_ledger": {
            "cash_thb_available": float(cash_plan.cash_thb_available),
            "cash_usd_available": float(cash_plan.cash_usd_available),
            "usd_thb_fx_rate": float(cash_plan.usd_thb_fx_rate) if cash_plan.usd_thb_fx_rate is not None else None,
            "immediate_deploy_thb": float(cash_plan.immediate_deploy_thb),
            "immediate_deploy_usd": float(cash_plan.immediate_deploy_usd),
            "conditional_limit_order_thb": float(cash_plan.conditional_limit_order_thb),
            "conditional_limit_order_usd": float(cash_plan.conditional_limit_order_usd),
            "fx_conversion_needed_thb": float(cash_plan.fx_conversion_needed_thb),
            "cash_thb_after_all_orders": float(cash_plan.cash_thb_after_all_orders),
            "cash_usd_after_all_orders": float(cash_plan.cash_usd_after_all_orders),
        },
        "risk_radar": {
            "weighted_beta": float(radar.weighted_beta) if radar.weighted_beta is not None else None,
            "sector_crowding": {k: float(v) for k, v in radar.sector_crowding.items()},
            "sector_crowding_warning_level_pct": 30.0,
            "fx_exposure_pct": {k: float(v) for k, v in radar.fx_exposure_pct.items()},
            "purpose_bucket_drift": {k: float(v) for k, v in radar.purpose_bucket_drift.items()},
            "unassigned_holdings_nav_pct": float(radar.unassigned_holdings_nav_pct),
            "unassigned_drift_guard_active": radar.unassigned_drift_guard_active,
            "hhi": float(radar.hhi) if radar.hhi is not None else None,
            "effective_holdings_count": float(radar.effective_holdings_count) if radar.effective_holdings_count is not None else None,
            "top_1_weight_pct": float(radar.top_1_weight_pct) if getattr(radar, "top_1_weight_pct", None) is not None else 0.0,
            "top_3_weight_pct": float(radar.top_3_weight_pct) if getattr(radar, "top_3_weight_pct", None) is not None else 0.0,
            "top_5_weight_pct": float(radar.top_5_weight_pct) if getattr(radar, "top_5_weight_pct", None) is not None else 0.0,
            "concentration_risk_level": getattr(radar, "concentration_risk_level", "LOW") or "LOW",
            "bucket_active_share_pct": (
                float(radar.bucket_active_share_pct)
                if getattr(radar, "bucket_active_share_pct", None) is not None
                else None
            ),
            "bucket_active_share_status": getattr(radar, "bucket_active_share_status", "AVAILABLE"),
            "risk_contributions_pct": {k: float(v) for k, v in getattr(radar, "risk_contributions_pct", {}).items()},
            "inverse_vol_weights_pct": {k: float(v) for k, v in getattr(radar, "inverse_vol_weights_pct", {}).items()},
            "total_portfolio_volatility_pct": (
                float(radar.total_portfolio_volatility_pct)
                if getattr(radar, "total_portfolio_volatility_pct", None) is not None
                else None
            ),
            "risk_contribution_status": getattr(radar, "risk_contribution_status", "AVAILABLE"),
            "volatility_estimated_symbols": list(getattr(radar, "volatility_estimated_symbols", [])),
            "drawdown_pct": float(radar.drawdown_pct) if getattr(radar, "drawdown_pct", None) is not None else None,
            "drawdown_posture_tier": getattr(radar, "drawdown_posture_tier", "NORMAL"),
            "drawdown_status": getattr(radar, "drawdown_status", "UNAVAILABLE_UNKNOWN_PEAK"),
            "drawdown_hurdle_adjustment": (
                float(radar.drawdown_hurdle_adjustment)
                if getattr(radar, "drawdown_hurdle_adjustment", None) is not None
                else 0.0
            ),
            "drawdown_action_restrictions": list(getattr(radar, "drawdown_action_restrictions", [])),
        },
        "holdings_advisory": holdings_summary,
        "conditional_dip_symbols": [
            h.symbol for h in report.holdings_advisory if h.action_code == AdvisoryActionCode.ACCUMULATE_ON_DIP
        ],
        "quarantined_holdings": quarantined_summary,
        "anomaly_warnings": warnings_summary,
        "single_stock_cap": {
            "max_pct": float(report.stock_cap.pct),
            "is_investors_own_rule": report.stock_cap.is_investors_own,
        },
    }

    if report.macro_regime_summary:
        macro = report.macro_regime_summary
        payload["macro_regime"] = {
            "overall_regime": macro.get("overall_regime") or macro.get("regime_name"),
            "evaluated_at": macro.get("evaluated_at"),
            "leading_sectors": (macro.get("sector_analysis") or {}).get("leading_sectors", []),
            "lagging_sectors": (macro.get("sector_analysis") or {}).get("lagging_sectors", []),
            "asset_allocation": macro.get("asset_allocation", []),
        }

    if hasattr(report, "look_through_summary") and getattr(report, "look_through_summary", None):
        lt = getattr(report, "look_through_summary")
        payload["look_through_overlap_summary"] = {
            "top_overlapped_stocks": [
                {
                    "ticker": getattr(s, "ticker", ""),
                    "company_name": getattr(s, "company_name", ""),
                    "direct_weight_pct": float(getattr(s, "direct_weight_pct", 0)),
                    "indirect_weight_pct": float(getattr(s, "indirect_weight_pct", 0)),
                    "total_weight_pct": float(getattr(s, "total_weight_pct", 0)),
                    "is_cap_breached": getattr(s, "is_cap_breached", False),
                    "is_hidden_concentration": getattr(s, "is_hidden_concentration", False),
                    "source_funds": [f"{f[0]} ({float(f[1]):,.0f} THB)" for f in getattr(s, "source_funds", [])],
                }
                for s in (getattr(lt, "top_overlapped_stocks", []) or [])[:10]
            ],
            "hidden_concentration_warnings": getattr(lt, "hidden_concentration_warnings", []) or [],
            "true_sectors": [
                {
                    "sector_name": getattr(sec, "sector_name", ""),
                    "weight_pct": float(getattr(sec, "weight_pct", 0)),
                    "is_crowded": getattr(sec, "is_crowded", False),
                }
                for sec in (getattr(lt, "sector_exposure", []) or [])
            ],
        }

    held_funds = getattr(report, "fund_performance_summary", None)
    if held_funds:
        payload["held_funds_performance"] = held_funds

    return payload
