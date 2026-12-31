"""Keys that tell whether the portfolio, or anything else the written advice rests on, has changed."""
from __future__ import annotations

from decimal import Decimal
import hashlib
import json
from typing import Any, Dict, List, Optional

from core.portfolio.stock_cap import StockCap
from core.portfolio_advisory.advice.inputs import extract
from core.portfolio_advisory.advice.overall_risk import quadrant_of_row
from core.portfolio_advisory.guardrails import safe_decimal
from core.portfolio_advisory.models import (
    AdvisoryDataMode,
    DataAnomalyWarning,
    HoldingAdvisoryItem,
    PortfolioRiskRadar,
    QuarantinedHoldingItem,
)

_METHODOLOGY_VERSION = "v6"


def compute_portfolio_state_hash(holdings: List[Any], cash_thb: Decimal, cash_usd: Decimal) -> str:
    """Generates deterministic SHA-256 hash representing current portfolio composition."""
    tokens = []
    for h in sorted(holdings, key=lambda x: str(getattr(x, "symbol", ""))):
        sym = str(getattr(h, "symbol", "")).strip().upper()
        units = str(safe_decimal(getattr(h, "units", None), quantum="0.0001"))
        val = str(safe_decimal(getattr(h, "market_value_thb", None), quantum="0.01"))
        tokens.append(f"{sym}:{units}:{val}")
    tokens.append(f"CASH_THB:{cash_thb}:CASH_USD:{cash_usd}")
    raw_str = "|".join(tokens)
    return hashlib.sha256(raw_str.encode("utf-8")).hexdigest()[:16]


def _macro_digest(macro_direction: Optional[Any]) -> Optional[Dict[str, Any]]:
    if macro_direction is None:
        return None
    sa = extract(macro_direction, "sector_analysis") or {}
    return {
        "overall_regime": extract(macro_direction, "overall_regime") or extract(macro_direction, "regime_name"),
        "evaluated_at": extract(macro_direction, "evaluated_at"),
        "conviction_level": extract(macro_direction, "conviction_level"),
        "focus_themes": list(extract(macro_direction, "focus_themes", []) or []),
        "leading_sectors": list(extract(sa, "leading_sectors", []) or []),
        "lagging_sectors": list(extract(sa, "lagging_sectors", []) or []),
        "asset_allocation": extract(macro_direction, "asset_allocation", []) or [],
    }


def _sector_digest(sector_rotation_snapshot: Optional[Any]) -> Optional[Dict[str, Any]]:
    if sector_rotation_snapshot is None:
        return None
    rows = extract(sector_rotation_snapshot, "rows", []) or []
    row_pairs = []
    for r in rows:
        t = str(extract(r, "ticker", "") or "").upper()
        row_pairs.append([t, quadrant_of_row(r)])
    row_pairs.sort()
    return {
        "as_of_date": extract(sector_rotation_snapshot, "as_of_date"),
        "snapshot_id": extract(sector_rotation_snapshot, "snapshot_id"),
        "rows": row_pairs,
    }


def _look_through_digest(look_through_summary: Optional[Any]) -> Optional[Dict[str, Any]]:
    if look_through_summary is None:
        return None
    top_stocks = extract(look_through_summary, "top_overlapped_stocks", []) or []
    secs = extract(look_through_summary, "sector_exposure", []) or []
    return {
        "top": [
            [
                str(extract(s, "ticker", "")),
                str(extract(s, "total_weight_pct", "")),
                bool(extract(s, "is_cap_breached", False)),
            ]
            for s in top_stocks[:10]
        ],
        "sectors": [
            [str(extract(sec, "sector_name", "")), str(extract(sec, "weight_pct", ""))]
            for sec in secs
        ],
        "warnings": list(extract(look_through_summary, "hidden_concentration_warnings", []) or []),
    }


def compute_synthesis_input_hash(
    *,
    portfolio_state_hash: str,
    data_mode: AdvisoryDataMode,
    macro_direction: Optional[Any],
    sector_rotation_snapshot: Optional[Any],
    risk_radar: PortfolioRiskRadar,
    holdings_advisory: List[HoldingAdvisoryItem],
    quarantined_holdings: List[QuarantinedHoldingItem],
    anomaly_warnings: List[DataAnomalyWarning],
    look_through_summary: Optional[Any],
    stock_cap: StockCap,
) -> str:
    """Computes complete deterministic cache key covering all Tier 2 synthesis inputs."""
    canonical_payload = {
        "methodology_version": _METHODOLOGY_VERSION,
        "portfolio_state_hash": portfolio_state_hash,
        "data_mode": data_mode.value,
        "macro": _macro_digest(macro_direction),
        "sector_rotation": _sector_digest(sector_rotation_snapshot),
        "risk_radar": {
            "weighted_beta": str(risk_radar.weighted_beta) if risk_radar.weighted_beta is not None else None,
            "hhi": str(risk_radar.hhi) if risk_radar.hhi is not None else None,
            "bucket_active_share_pct": str(risk_radar.bucket_active_share_pct) if risk_radar.bucket_active_share_pct is not None else None,
            "bucket_active_share_status": risk_radar.bucket_active_share_status,
            "risk_contribution_status": risk_radar.risk_contribution_status,
            "risk_contributions_pct": {k: str(v) for k, v in sorted(risk_radar.risk_contributions_pct.items())},
            "inverse_vol_weights_pct": {k: str(v) for k, v in sorted(risk_radar.inverse_vol_weights_pct.items())},
            "total_portfolio_volatility_pct": str(risk_radar.total_portfolio_volatility_pct) if risk_radar.total_portfolio_volatility_pct is not None else None,
            "volatility_estimated_symbols": sorted(risk_radar.volatility_estimated_symbols),
            "drawdown_pct": str(risk_radar.drawdown_pct) if risk_radar.drawdown_pct is not None else None,
            "drawdown_posture_tier": risk_radar.drawdown_posture_tier,
            "drawdown_status": risk_radar.drawdown_status,
            "drawdown_hurdle_adjustment": str(risk_radar.drawdown_hurdle_adjustment),
            "sector_crowding": {k: str(v) for k, v in sorted(risk_radar.sector_crowding.items())},
            "fx_exposure_pct": {k: str(v) for k, v in sorted(risk_radar.fx_exposure_pct.items())},
            "purpose_bucket_drift": {k: str(v) for k, v in sorted(risk_radar.purpose_bucket_drift.items())},
        },
        "holdings": [
            {
                "symbol": h.symbol,
                "action_code": h.action_code.value,
                "target_weight_pct": str(h.target_weight_pct),
                "weight_drift_pct": str(h.weight_drift_pct),
                "is_immediate_execution": h.is_immediate_execution,
                "risk_contribution_pct": str(h.risk_contribution_pct) if h.risk_contribution_pct is not None else None,
                "estimated_friction_bps": str(h.estimated_friction_bps) if h.estimated_friction_bps is not None else None,
                "volatility_source": h.volatility_source,
                "core_conviction_score": str(h.core_conviction_score) if h.core_conviction_score is not None else None,
                "live_upside_12m_pct": str(h.live_upside_12m_pct) if h.live_upside_12m_pct is not None else None,
                "macro_alignment": h.macro_alignment,
                "sector_quadrant": h.sector_quadrant,
                "lot_amount_native": str(h.lot_sizing.amount_native) if h.lot_sizing else None,
                "breached_falsifiers": list(h.breached_falsifiers),
            }
            for h in holdings_advisory
        ],
        "quarantined": [[q.symbol, q.guardrail_code] for q in quarantined_holdings],
        "warnings": [[w.guardrail_code, w.ticker, w.severity] for w in anomaly_warnings],
        "look_through": _look_through_digest(look_through_summary),
    }
    if stock_cap.is_investors_own:
        canonical_payload["single_stock_cap_pct"] = str(stock_cap.pct)
    encoded = json.dumps(canonical_payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:24]
