"""What the advisor is told, made short by choosing. Whatever is longer than ANSWER_CHARS is cut blindly, so the
answer comes first here and the long lists behind it are left out or counted."""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from core.equity_analytics.ai_figures import units_told
from core.equity_analytics.cyclical_text import cyclical_text
from schemas.micro_quant_schemas import QuantSignals
from tools.hermes_bridge.equity_summary import summarize_signals
from tools.market.equity_report_formatter import build_data_quality_flag_labels

ANSWER_CHARS = 12_000
_STOCKS_SHOWN = 20
_TEXTS = ("ticker", "company_name", "analysis_date", "evaluated_at", "composite_score", "market_sentiment",
          "base_case_summary", "narrative_analysis", "thesis_delta")
_PRICE_PLAN = (
    "price_stage", "buy_zone_min", "buy_zone_max", "is_in_buy_zone", "invalidation_stop_loss", "tactical_target_price",
    "current_rr_ratio", "breakout_trigger_price", "sma_50", "sma_200",
)
_MACRO = (
    "evaluated_at", "overall_regime", "regime_probabilities", "conviction_level", "conviction_rationale",
    "divergence_note", "time_horizon", "focus_themes", "key_assumptions", "stale_data_warnings",
)
_VIEW = ("asset_class", "stance", "allocation_delta", "confidence", "rationale", "supporting_data", "why_not_high")
_RISK = ("tail_risk", "probability", "impact", "early_warning_indicators", "mitigation_strategy")
_REGION = ("economic_state", "growth_score", "inflation_score", "monetary_score", "data_gaps")
_THESIS = ("ticker", "as_of_utc", "status", "claim_statement", "in_portfolio")
_LIMIT = ("metric_name", "operator", "threshold_value", "unit")


def _pick(row: Optional[Mapping[str, Any]], names: Sequence[str]) -> dict[str, Any]:
    return {name: row[name] for name in names if row.get(name) not in (None, "", [], {})} if row else {}


def stock_answer(detail: Mapping[str, Any], signals: QuantSignals, cyclical: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """The whole report of one stock: the text, the figures that decide, and what would prove it wrong."""
    figures, scorecard = summarize_signals(signals), signals.deterministic_scorecard
    plan = signals.tactical_setup
    price_plan = _pick(plan.model_dump(mode="json"), _PRICE_PLAN) if plan else {}
    warnings = build_data_quality_flag_labels(list(signals.data_quality_flags))
    answer = {
        **_pick(detail, _TEXTS),
        "cyclical_business": cyclical_text(cyclical) if cyclical else None,
        "figures": figures,
        "action_stance_reason": scorecard.action_stance_reason if scorecard else None,
        "price_plan": price_plan,
        "what_would_prove_it_wrong": [found.condition for found in signals.thesis_falsifiers],
        "sector_figures": [f"{k['name']}: {k['value']}" for k in (signals.sector_kpis or {}).get("kpis") or []
                           if k.get("value") is not None],
        "warnings": [f"{w['label']}: {w['subtext']}" for w in warnings.values() if w["category"] != "low_impact_fallback"],
        "units": units_told({"figures": figures, "price_plan": price_plan}),
    }
    return {name: value for name, value in answer.items() if value not in (None, "", [], {})}


def compared_stock(detail: Mapping[str, Any], signals: QuantSignals, cyclical: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    told = _pick(detail, ("ticker", "company_name", "analysis_date", "composite_score", "market_sentiment"))
    if cyclical:
        told["cyclical_business"] = cyclical_text(cyclical)
    return {**told, "figures": summarize_signals(signals)}


def macro_answer(direction: Mapping[str, Any]) -> dict[str, Any]:
    """The view of the economy: what it is, what to hold, what could go wrong, and the figures it stands on."""
    sector = direction.get("sector_analysis") or {}
    return {
        **_pick(direction, _MACRO),
        "asset_allocation": [_pick(view, _VIEW) for view in direction.get("asset_allocation") or []],
        "risk_scenarios": [_pick(risk, _RISK) for risk in direction.get("risk_scenarios") or []],
        "regions": {name: _pick(found, _REGION) for name, found in (direction.get("regional_assessments") or {}).items()},
        "what_the_region_scores_mean": "-1 ถึง 1: growth บวก = เศรษฐกิจดีขึ้น, inflation ลบ = เงินเฟ้อเร่งขึ้น, monetary บวก = การเงินผ่อนคลาย",
        "thailand": (direction.get("thailand_market_stance") or {}).get("rationale"),
        "us_sectors": _pick(sector, ("as_of_date", "summary_th")),
        "indicators": [
            f"{row.get('label')}: {row.get('display_value')} {_unit_to_add(row)}({row.get('observed_at')})"
            for row in direction.get("dashboard_indicators") or [] if row.get("is_valid")
        ],
    }


def _unit_to_add(row: Mapping[str, Any]) -> str:
    unit = str(row.get("unit") or "")
    return f"{unit} " if unit and unit not in str(row.get("display_value")) else ""


def look_through_answer(found: Mapping[str, Any]) -> dict[str, Any]:
    stocks = sorted(found.get("holdings_exposure") or [], key=lambda row: row.get("total_weight_pct") or 0, reverse=True)
    names = ("ticker", "company_name", "total_value_thb", "total_weight_pct", "direct_weight_pct", "indirect_weight_pct",
             "is_cap_breached", "is_hidden_concentration")
    return {
        **{k: v for k, v in found.items() if k not in ("holdings_exposure", "top_overlapped_stocks", "sector_exposure")},
        "stocks_by_weight": [_pick(row, names) for row in stocks[:_STOCKS_SHOWN]],
        "smaller_stocks_not_listed": max(0, len(stocks) - _STOCKS_SHOWN),
        "held_in_more_than_one_way": [row.get("ticker") for row in found.get("top_overlapped_stocks") or []],
        "sectors": [_pick(row, ("sector_name", "weight_pct", "is_crowded")) for row in found.get("sector_exposure") or []],
    }


def theses_answer(theses: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{
        **_pick(thesis, _THESIS),
        "proved_wrong_if": [" ".join(str(limit.get(name) or "") for name in _LIMIT).strip()
                            for limit in thesis.get("falsifiers") or []],
    } for thesis in theses]


def morning_answer(packet: Mapping[str, Any]) -> dict[str, Any]:
    """Without the sample rows of the revision check: they are made up, and a reader takes them for CPI and GDP."""
    macro, coverage = dict(packet.get("macro_delta") or {}), dict(packet.get("thesis_coverage") or {})
    macro["vintage_walk"] = [row for row in macro.get("vintage_walk") or [] if row.get("evidence_label") != "SYNTHETIC"]
    coverage["monitored_theses"] = theses_answer(coverage.get("monitored_theses") or [])
    return {
        **{k: v for k, v in packet.items() if k != "packet_sha256"},
        "macro_delta": {k: v for k, v in macro.items() if v not in (None, [])},
        "thesis_coverage": coverage,
    }
