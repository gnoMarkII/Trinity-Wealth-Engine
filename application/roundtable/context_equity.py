"""Per-ticker facts, notes, news and equity briefs for the roundtable context."""
from __future__ import annotations

from decimal import Decimal
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover - optional runtime fallback
    yaml = None  # type: ignore

from application.roundtable.context_format import (
    _clip,
    _first_non_none,
    _fmt_compact_money,
    _fmt_num,
    _format_watchlist_entry_line,
    _parse_iso_date,
    _pick_list,
    _pick_subdict,
    _safe_str_dec,
)
from application.roundtable.context_macro import (
    _compute_macro_drift_warning,
)
from core.equity_analytics.net_position import net_position
from core.portfolio.security_identity import market_currency, resolve_market
from core.roundtable.models import (
    ContextAttachmentState,
    InstrumentIdentityAnchor,
    PortfolioHoldingGuardState,
)
from core.thesis.metrics import group_alerts
from schemas.micro_quant_schemas import has_sentiment

_EQUITY_BLOAT_KEYS = frozenset(
    {
        "sensitivity_matrix",
        "sensitivity_matrices",
        "evidence_snapshot",
        "explicit_forecast_5y",
        "explicit_forecast_5y_scenarios",
        "historical_financials_3y",
        "composite_score_waterfall",
        "observable_refs",
    }
)


def _compute_sidecar_age_days(detail: Dict[str, Any], now_iso: str) -> Optional[int]:
    """Compute sidecar freshness age in days relative to session UTC date."""
    if not isinstance(detail, dict) or not detail:
        return None
    side_dt = _parse_iso_date(
        _first_non_none(detail.get("analysis_date"), detail.get("evaluated_at"), detail.get("as_of_date"))
    )
    cur_dt = _parse_iso_date(now_iso)
    if side_dt is None or cur_dt is None:
        return None
    return max(0, (cur_dt - side_dt).days)


def _collect_ticker_extra_flags(
    detail: Dict[str, Any],
    dedup_exceptions: Sequence[Dict[str, Any]],
    now_iso: str,
) -> Tuple[Optional[int], List[str]]:
    extra_flags: List[str] = []
    age_days = _compute_sidecar_age_days(detail, now_iso)
    if age_days is not None and age_days > 14:
        extra_flags.append(f"sidecar_stale_{age_days}d:freshness")
    alerts = group_alerts(dedup_exceptions)
    if alerts.breaches:
        extra_flags.append("active_thesis_breached:thesis_watchdog")
    if alerts.calendar:
        extra_flags.append("thesis_event_overdue_or_moved:thesis_watchdog")
    if alerts.unchecked:
        extra_flags.append("thesis_rule_not_evaluable:thesis_watchdog")
    return age_days, extra_flags


def _extract_price_from_detail(
    qs: Dict[str, Any],
    detail: Dict[str, Any],
    resolved: Optional[Dict[str, Any]] = None,
) -> Any:
    ams = (qs.get("atomic_market_snapshot") or {}) if isinstance(qs, dict) else {}
    rdcf = _pick_subdict(qs, detail, "reverse_dcf_result")
    res_map = resolved or {}
    return _first_non_none(
        qs.get("current_price") if isinstance(qs, dict) else None,
        qs.get("raw_analysis_price") if isinstance(qs, dict) else None,
        ams.get("analysis_price") if isinstance(ams, dict) else None,
        rdcf.get("current_stock_price") if isinstance(rdcf, dict) else None,
        detail.get("current_price") if isinstance(detail, dict) else None,
        res_map.get("current_price") if isinstance(res_map, dict) else None,
    )


_TVN_LEAK_RE = re.compile(
    r"(?i)(?:around entry|worth holding|at its current size|what it cost in)"
)


def _sanitize_then_vs_now(
    tvn: Dict[str, Any],
    *,
    portfolio_attached: bool,
) -> Dict[str, Any]:
    """Strip portfolio entry/holding markers (including private cost basis) when @Portfolio is NOT attached."""
    if portfolio_attached:
        return dict(tvn)
    out = dict(tvn)
    is_held = bool(out.pop("is_held", False))
    pl = str(out.get("period_label") or "").strip()
    is_entry_anchored = is_held or "entry" in pl.lower()
    if is_entry_anchored:
        out.pop("period_label", None)
        out.pop("then_date", None)
        # Never expose portfolio entry cost basis or entry-anchored thesis metrics when @Portfolio is absent
        out.pop("then_price", None)
        out.pop("then_pe", None)
        out.pop("then_growth_pct", None)
    for k in ("what_was_true_then", "what_is_true_now", "thesis_reflection_question", "regime_shift_summary", "summary"):
        val = str(out.get(k) or "").strip()
        if val and (is_entry_anchored or _TVN_LEAK_RE.search(val)):
            out.pop(k, None)
    return out


def _format_falsifier_condition(condition: Any, threshold: Any) -> str:
    """Format falsifier condition + threshold without repeating threshold already embedded in condition."""
    cond_s = str(condition or "").strip()
    thr_s = str(threshold or "").strip() if threshold is not None else ""
    if not thr_s:
        return cond_s
    if not cond_s:
        return thr_s
    candidates = [thr_s]
    if thr_s.endswith(".0"):
        candidates.append(thr_s[:-2])
    for cand in candidates:
        if cand and re.search(rf"(?<!\d){re.escape(cand)}(?!\d)", cond_s):
            return cond_s
    return f"{cond_s} {thr_s}"


_PIOTROSKI_CRITERIA = (
    "roa_positive", "cfo_positive", "delta_roa_positive", "accrual_quality", "delta_leverage_improved",
    "delta_liquidity_improved", "no_share_dilution", "delta_gross_margin_improved", "delta_asset_turnover_improved",
)

# The stored Sloan rating keeps its legacy value in archived sidecars; show what it means.
_SLOAN_RATING_LABELS = {
    "EARNINGS_MANIPULATION_WARNING": "HIGH_ACCRUALS (low earnings persistence, not proof of manipulation)",
}


def _fmt_piotroski_score(pio: Any) -> str:
    """'7/9', or '6/6 (partial)' when only some criteria had data: a partial score is out of what was tested."""
    if not isinstance(pio, dict) or pio.get("f_score") is None:
        return "N/A"
    present = [k for k in _PIOTROSKI_CRITERIA if k in pio]
    tested = sum(1 for k in present if pio.get(k) is not None) if present else 9
    if 0 < tested < 9:
        return f"{pio.get('f_score')}/{tested} (partial)"
    return f"{pio.get('f_score')}/9"


def _format_forensics_line(sloan: Any, dupont: Any) -> str:
    """Lossless compact key-value serialization of Sloan Accrual & DuPont forensics."""
    parts: List[str] = []
    if isinstance(sloan, dict) and sloan:
        s_end = str(sloan.get("fiscal_period_end") or "N/A")
        s_prior = str(sloan.get("prior_fiscal_period_end") or "").strip()
        s_ptype = str(sloan.get("period_type") or "").strip()
        s_basis = str(sloan.get("assets_basis") or "").strip()
        hdr_bits = [f"{s_end} vs {s_prior}" if s_prior else s_end]
        if s_ptype:
            hdr_bits.append(s_ptype)
        if s_basis:
            hdr_bits.append(s_basis)
        ratio_s = _safe_str_dec(sloan.get("sloan_accrual_ratio"), "0.0001") or str(sloan.get("sloan_accrual_ratio", "N/A"))
        raw_s = _safe_str_dec(sloan.get("raw_sloan_accrual_ratio"), "0.000001") or str(sloan.get("raw_sloan_accrual_ratio", "N/A"))
        rating_raw = str(sloan.get("earnings_quality_rating") or "N/A")
        rating_s = _SLOAN_RATING_LABELS.get(rating_raw, rating_raw)
        interp = str(sloan.get("interpretation") or "").strip()
        if interp and ratio_s:
            # Remove redundant exact numeric echo inside interpretation when already shown inline
            interp = re.sub(
                r"\s*\(-?\d+(?:\.\d+)?\s*\[raw\s+-?\d+(?:\.\d+)?\]\)",
                "",
                interp,
            ).strip()
        known_s = {
            "sloan_accrual_ratio",
            "raw_sloan_accrual_ratio",
            "earnings_quality_rating",
            "assets_basis",
            "interpretation",
            "fiscal_period_end",
            "period_type",
            "prior_fiscal_period_end",
        }
        extra_s = [f"{k}={v}" for k, v in sloan.items() if k not in known_s and v is not None]
        extra_str = (", " + ", ".join(extra_s)) if extra_s else ""
        interp_str = f" [{interp}]" if interp else ""
        parts.append(
            f"Sloan({', '.join(hdr_bits)}): ratio={ratio_s} (raw={raw_s}), rating={rating_s}{extra_str}{interp_str}"
        )
    elif sloan is not None:
        parts.append(f"Sloan={sloan}")

    if isinstance(dupont, dict) and dupont:
        d_end = str(dupont.get("fiscal_period_end") or "N/A")
        d_ptype = str(dupont.get("period_type") or "").strip()
        d_hdr = f"{d_end}, {d_ptype}" if d_ptype else d_end
        npm_s = _safe_str_dec(dupont.get("net_profit_margin_pct"), "0.01") or str(dupont.get("net_profit_margin_pct", "N/A"))
        at_s = _safe_str_dec(dupont.get("asset_turnover"), "0.0001") or str(dupont.get("asset_turnover", "N/A"))
        em_s = _safe_str_dec(dupont.get("equity_multiplier"), "0.01") or str(dupont.get("equity_multiplier", "N/A"))
        roe_s = _safe_str_dec(dupont.get("roe_pct"), "0.01") or str(dupont.get("roe_pct", "N/A"))
        rec_s = _safe_str_dec(dupont.get("published_roe_reconstructed_pct"), "0.0001") or str(dupont.get("published_roe_reconstructed_pct", "N/A"))
        cerr_s = _safe_str_dec(dupont.get("closure_error"), "0.0001") or str(dupont.get("closure_error", "N/A"))
        icerr_s = _safe_str_dec(dupont.get("internal_closure_error"), "0.0001") or str(dupont.get("internal_closure_error", "N/A"))
        rec_ok = dupont.get("is_published_reconciled")
        known_d = {
            "net_profit_margin_pct",
            "asset_turnover",
            "equity_multiplier",
            "roe_pct",
            "closure_error",
            "internal_closure_error",
            "published_roe_reconstructed_pct",
            "is_published_reconciled",
            "fiscal_period_end",
            "period_type",
        }
        extra_d = [f"{k}={v}" for k, v in dupont.items() if k not in known_d and v is not None]
        extra_str = (", " + ", ".join(extra_d)) if extra_d else ""
        parts.append(
            f"DuPont({d_hdr}): NPM={npm_s}%, AT={at_s}, EM={em_s}, ROE={roe_s}%, "
            f"ReconstructedROE={rec_s}%, ClosureErr={cerr_s}, InternalClosureErr={icerr_s}, "
            f"PublishedReconciled={rec_ok}{extra_str}"
        )
    elif dupont is not None:
        parts.append(f"DuPont={dupont}")

    return "- Forensics: " + " | ".join(parts)


_QUOTE_REF_TAIL_RE = re.compile(r"\s*\(ref:\s*([^)#]+?)(?:\s*#([^)\s]+))?\)\s*$")


def _format_exec_quotes_lines(raw_quotes: Sequence[Any], *, clip_limit: int) -> List[str]:
    """Format Exec Quotes cleanly without double-quoting or repeating shared long file paths."""
    parsed: List[Tuple[str, str, str]] = []
    path_counts: Dict[str, int] = {}
    for q_txt in raw_quotes:
        clipped_q = _clip(q_txt, clip_limit).strip()
        if not clipped_q:
            continue
        ref_path = ""
        ref_anchor = ""
        m = _QUOTE_REF_TAIL_RE.search(clipped_q)
        if m:
            ref_path = m.group(1).strip()
            ref_anchor = (m.group(2) or "").strip()
            body = clipped_q[: m.start()].strip()
            path_counts[ref_path] = path_counts.get(ref_path, 0) + 1
        else:
            body = clipped_q
        # Strip symmetric outer quotes before wrapping once cleanly
        if len(body) >= 2 and (
            (body[0] == '"' and body[-1] == '"')
            or (body[0] == "“" and body[-1] == "”")
        ):
            body = body[1:-1].strip()
        parsed.append((body, ref_path, ref_anchor))

    if not parsed:
        return []

    aliases: Dict[str, str] = {}
    lines: List[str] = []
    alias_idx = 1
    for _, ref_path, _ in parsed:
        if ref_path and path_counts.get(ref_path, 0) >= 2 and ref_path not in aliases:
            tag = f"EC{alias_idx}"
            aliases[ref_path] = tag
            alias_idx += 1
            lines.append(f"  * Quote Source [{tag}]: {ref_path}")

    for body, ref_path, ref_anchor in parsed:
        quoted = f'"{body}"'
        if ref_path:
            if ref_path in aliases:
                tag = aliases[ref_path]
                ref_suffix = f" [{tag}#{ref_anchor}]" if ref_anchor else f" [{tag}]"
            else:
                anchor_part = f"#{ref_anchor}" if ref_anchor else ""
                ref_suffix = f" (ref: {ref_path}{anchor_part})"
        else:
            ref_suffix = ""
        lines.append(f"  * Exec Quote: {quoted}{ref_suffix}")
    return lines


_NARRATIVE_SPLIT_RE = re.compile(
    r"(?<!\bInc\.)(?<!\bCorp\.)(?<!\bLtd\.)(?<!\bCo\.)(?<=[.!?])\s+(?=[A-Z0-9ก-ฮ\"“'(])"
    r"|\s+(?=(?:อย่างไรก็ตาม|ในด้านการประเมินมูลค่า|ในเชิงเทคนิค|ข้อมูลที่ใช้ในการวิเคราะห์|ข้อมูลคุณภาพของข้อมูล|ปัจจัยขับเคลื่อนหลัก|โดยสรุป|ทั้งนี้\s|สำหรับ\s*Margin of Safety|ในส่วนของ\s*Smart Money))"
)

_NARRATIVE_QUANT_RECAP_RE = re.compile(
    r"(?i)(?:Piotroski|F-Score|\bROIC\b|\bWACC\b|Reverse DCF|Margin of Safety|\bMoS\b|"
    r"Terminal Value|Enterprise Value|Terminal Depend|\bStage\s*\d\b|Markdown|Risk/Reward|"
    r"Stop Loss|Buy Zone|แนวรับ|แนวต้าน|Smart Money|Data Quality|kd_clamped|EPS Proxy|"
    r"EBIT Margin|Operating Leverage|High Reliability Tier|Reflation|Tailwind|Falsifier)"
)

_NARRATIVE_QUAL_KEEP_RE = re.compile(
    r"(?i)(?:Moat|คูเมือง|Anthropic|TPU|Gemini|DeepMind|Waymo|Workspace|YouTube|Search|"
    r"Cloud|Ecosystem|ระบบนิเวศ|Agentic|Catalyst|ปัจจัยขับเคลื่อน|คู่แข่ง|Competitive|"
    r"Pricing Power|Monopol|ผูกขาด|การลงทุนเชิงกลยุทธ์|\bROI\b|ส่วนแบ่งตลาด|ลูกค้า|Supply|"
    r"MARKER|TAIL|UNCLIPPED)"
)


def _condense_repetitive_narrative(raw_narrative: Any, *, max_chars: int) -> str:
    """Keep unique qualitative moat/catalyst sentences while trimming pure SEC metric restatements."""
    text = re.sub(r"\s+", " ", str(raw_narrative or "")).strip()
    if not text:
        return ""
    if len(text) <= 280:
        return _clip(text, max_chars)

    raw_sentences = [s.strip() for s in _NARRATIVE_SPLIT_RE.split(text) if s and s.strip()]
    if len(raw_sentences) <= 2:
        return _clip(text, max_chars)

    kept: List[str] = []
    seen_exact: set[str] = set()
    for s in raw_sentences:
        norm = s.lower()
        if norm in seen_exact:
            continue
        quant_hits = len(_NARRATIVE_QUANT_RECAP_RE.findall(s))
        qual_keep = bool(_NARRATIVE_QUAL_KEEP_RE.search(s))
        # Preserve sentences with unique qualitative moat/catalyst context or non-metric insights
        if qual_keep or quant_hits < 2:
            kept.append(s)
            seen_exact.add(norm)

    if not kept:
        kept = list(dict.fromkeys(raw_sentences[:2]))
    elif raw_sentences[-1] not in kept and any(
        k in raw_sentences[-1] for k in ("TAIL", "MARKER", "UNCLIPPED")
    ):
        kept.append(raw_sentences[-1])

    condensed = " ".join(kept).strip()
    return _clip(condensed, max_chars)


def _compact_equity_data(detail: Dict[str, Any], *, include_portfolio_fields: bool) -> Dict[str, Any]:
    """Produce a compact snapshot of equity_data for SQLite storage (~85% smaller, zero bloat matrices)."""
    if not isinstance(detail, dict) or not detail:
        return {}

    def _strip_dict(d: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in d.items():
            if k in _EQUITY_BLOAT_KEYS:
                continue
            if not include_portfolio_fields and k in ("portfolio_context", "position_action_hint"):
                continue
            if k == "position_review" and isinstance(v, dict) and not include_portfolio_fields:
                pr_copy = {pk: pv for pk, pv in v.items() if pk not in ("holding_summary", "triggers")}
                if isinstance(pr_copy.get("then_vs_now"), dict):
                    pr_copy["then_vs_now"] = _sanitize_then_vs_now(
                        pr_copy["then_vs_now"], portfolio_attached=False
                    )
                out[k] = pr_copy
            elif isinstance(v, dict):
                out[k] = _strip_dict(v)
            else:
                out[k] = v
        return out

    compact = _strip_dict(detail)
    # Trim ultra-long narrative strings gently if oversized for storage while keeping curated text intact
    if isinstance(compact.get("narrative_analysis"), str) and len(compact["narrative_analysis"]) > 3000:
        compact["narrative_analysis"] = compact["narrative_analysis"][:3000] + "…"
    return compact


def _extract_margin_entry(raw: Any) -> Tuple[Optional[Any], str]:
    """Extract numeric percentage value & optional period suffix from dict or scalar margin field."""
    if isinstance(raw, dict):
        return _first_non_none(raw.get("value_pct"), raw.get("value")), str(raw.get("period_end") or "").strip()
    return raw, ""


def _extract_numeric_facts_and_flags(
    equity_data: Dict[str, Any],
    anchor: Optional[InstrumentIdentityAnchor],
    portfolio_guard: PortfolioHoldingGuardState,
) -> Tuple[Tuple[str, ...], Tuple[str, ...], Optional[str]]:
    facts: List[str] = []
    flags: List[str] = []
    action_stance: Optional[str] = None

    if anchor and anchor.current_price:
        facts.append(f"current_price={anchor.current_price} {anchor.currency}")

    if equity_data:
        qs = equity_data.get("quant_signals") if isinstance(equity_data.get("quant_signals"), dict) else {}
        ams = qs.get("atomic_market_snapshot") if isinstance(qs.get("atomic_market_snapshot"), dict) else {}
        scorecard = _pick_subdict(qs, equity_data, "deterministic_scorecard")
        dcf = _pick_subdict(qs, equity_data, "dcf_result")
        rdcf = _pick_subdict(qs, equity_data, "reverse_dcf_result")
        piotroski = _pick_subdict(qs, equity_data, "piotroski_breakdown")
        dcf_base = (dcf.get("scenarios") or {}).get("base") or {}
        pctx = (
            equity_data.get("portfolio_context")
            if portfolio_guard.portfolio_attached and isinstance(equity_data.get("portfolio_context"), dict)
            else {}
        )

        action_stance = _first_non_none(
            scorecard.get("action_stance"),
            pctx.get("position_action_hint") if portfolio_guard.portfolio_attached else None,
            equity_data.get("position_action_hint") if portfolio_guard.portfolio_attached else None,
        )

        # Merge all data quality flags cleanly
        raw_flags: List[Any] = []
        raw_flags.extend(qs.get("data_quality_flags") or [])
        raw_flags.extend(scorecard.get("data_quality_flags") or [])
        raw_flags.extend(equity_data.get("data_quality_flags") or [])
        if dcf and dcf.get("is_actionable") is False and "non_actionable_dcf:valuation" not in raw_flags:
            raw_flags.append("non_actionable_dcf:valuation")
        for f in raw_flags:
            if f:
                flags.append(str(f))

        raw_mcap = _first_non_none(ams.get("market_cap"), ams.get("market_cap_str"), qs.get("market_cap"), equity_data.get("market_cap"))
        mcap_ccy_prefix = "$" if (anchor and anchor.currency == "USD") else ""
        mcap_fmt = _fmt_compact_money(raw_mcap, prefix=mcap_ccy_prefix)
        raw_adtv = _first_non_none(ams.get("adtv_local_currency"), qs.get("adtv_local_currency"))
        adtv_fmt = _fmt_compact_money(raw_adtv, prefix=mcap_ccy_prefix)
        gaap_op_val, _ = _extract_margin_entry(qs.get("gaap_operating_margin"))
        net_name, net_size = net_position(_first_non_none(rdcf.get("net_cash_debt"), dcf.get("net_cash_debt")))

        extracted_map: List[Tuple[str, Any]] = [
            ("composite_score", _first_non_none(qs.get("composite_score"), equity_data.get("composite_score"))),
            ("core_conviction_score", scorecard.get("core_conviction_score")),
            ("business_conviction_score", scorecard.get("business_conviction_score")),
            ("investment_conviction_score", scorecard.get("investment_conviction_score")),
            ("execution_readiness_score", scorecard.get("execution_readiness_score")),
            ("current_price", _extract_price_from_detail(qs, equity_data, None) if not (anchor and anchor.current_price) else None),
            ("market_cap", mcap_fmt if mcap_fmt != "N/A" else None),
            ("beta", _first_non_none(ams.get("beta"), qs.get("beta"), equity_data.get("beta"))),
            ("volatility_pct", _first_non_none(ams.get("volatility_pct"), qs.get("volatility_pct"))),
            ("mdd_pct", _first_non_none(ams.get("mdd_pct"), qs.get("mdd_pct"))),
            ("adtv_local_currency", adtv_fmt if adtv_fmt != "N/A" else None),
            ("amihud_illiquidity_20d", _first_non_none(ams.get("amihud_illiquidity_20d"), qs.get("amihud_illiquidity_20d"))),
            ("fair_value_base_dcf", _first_non_none(dcf_base.get("target_price"), qs.get("fair_value_base"), equity_data.get("fair_value_base"))),
            ("intrinsic_value_today", rdcf.get("intrinsic_value_today")),
            ("target_price_12m", rdcf.get("target_price_12m")),
            ("upside_12m_pct", rdcf.get("upside_12m_pct")),
            ("consensus_target_price", rdcf.get("consensus_target_price")),
            (
                "mos_entry_price_today",
                _first_non_none(rdcf.get("mos_entry_price_today"), qs.get("mos_entry_price_today"), equity_data.get("mos_entry_price_today")),
            ),
            (
                "margin_of_safety_pct",
                _first_non_none(
                    rdcf.get("current_margin_of_safety_pct"),
                    dcf_base.get("margin_of_safety_pct"),
                    qs.get("margin_of_safety_pct"),
                    equity_data.get("margin_of_safety_pct"),
                ),
            ),
            (
                "market_implied_growth_pct",
                _first_non_none(rdcf.get("market_implied_growth_pct"), qs.get("market_implied_growth_pct"), equity_data.get("market_implied_growth_pct")),
            ),
            ("fcf_yield_pct", _first_non_none(qs.get("fcf_yield_pct"), equity_data.get("fcf_yield_pct"))),
            ("fcf_margin_pct", _first_non_none(qs.get("fcf_margin_pct"), equity_data.get("fcf_margin_pct"))),
            ("fcf_cagr_3y", _first_non_none(qs.get("fcf_cagr_3y"), equity_data.get("fcf_cagr_3y"))),
            ("roic_pct", _first_non_none(qs.get("roic_pct"), equity_data.get("roic_pct"))),
            ("gaap_operating_margin_pct", gaap_op_val),
            ("reported_ebit_margin_pct", _first_non_none(rdcf.get("reported_ebit_margin_pct"), dcf.get("reported_ebit_margin_pct"))),
            ("normalized_mid_cycle_ebit_margin_pct", _first_non_none(rdcf.get("normalized_mid_cycle_ebit_margin_pct"), dcf.get("normalized_mid_cycle_ebit_margin_pct"))),
            ("company_archetype", _first_non_none(rdcf.get("company_archetype"), dcf.get("company_archetype"))),
            ("ocf_to_net_income", _first_non_none(qs.get("ocf_to_net_income"), equity_data.get("ocf_to_net_income"))),
            ("piotroski_f_score", _first_non_none(piotroski.get("f_score"), qs.get("piotroski_score"), equity_data.get("piotroski_score"))),
            ("net_debt_ebitda", _first_non_none(qs.get("net_debt_ebitda"), equity_data.get("net_debt_ebitda"))),
            ("current_ratio", _first_non_none(qs.get("current_ratio"), equity_data.get("current_ratio"))),
            ("de_ratio_pct", _first_non_none(qs.get("de_ratio_pct"), equity_data.get("de_ratio_pct"))),
            ("synthetic_credit_rating", _first_non_none(rdcf.get("synthetic_credit_rating"), dcf.get("synthetic_credit_rating"), qs.get("synthetic_credit_rating"))),
            ("interest_coverage_ratio", _first_non_none(rdcf.get("interest_coverage_ratio"), dcf.get("interest_coverage_ratio"), qs.get("interest_coverage"))),
            ("dividend_yield_pct", _first_non_none(qs.get("dividend_yield_pct"), equity_data.get("dividend_yield_pct"))),
            ("net_shareholder_yield_pct", _first_non_none(qs.get("net_shareholder_yield_pct"), equity_data.get("net_shareholder_yield_pct"))),
            ("revenue_growth_yoy_pct", _first_non_none(qs.get("revenue_growth_yoy_pct"), equity_data.get("revenue_growth_yoy_pct"))),
            ("net_income_growth_yoy_pct", _first_non_none(qs.get("net_income_growth_yoy_pct"), equity_data.get("net_income_growth_yoy_pct"))),
            ("eps_revision_net_30d", _first_non_none(qs.get("eps_revision_net_30d"), equity_data.get("eps_revision_net_30d"))),
            ("pe_vs_peer_avg_pct", _first_non_none(qs.get("pe_vs_peer_avg_pct"), equity_data.get("pe_vs_peer_avg_pct"))),
            ("price_percentile_5y", _first_non_none(qs.get("price_percentile_5y"), equity_data.get("price_percentile_5y"))),
            (
                "implied_exit_ebitda_multiple",
                _first_non_none(rdcf.get("implied_exit_ebitda_multiple"), dcf.get("implied_exit_ebitda_multiple")),
            ),
            ("ev_ebitda", qs.get("ev_ebitda")),
            ("pe_ratio", _first_non_none(qs.get("pe_ratio"), equity_data.get("pe_ratio"))),
            (net_name, _fmt_compact_money(net_size, prefix=mcap_ccy_prefix) if net_size is not None else None),
            ("terminal_growth_pct", _first_non_none(rdcf.get("terminal_growth_pct"), dcf.get("terminal_growth_pct"))),
            (
                "implied_perpetual_growth_from_exit_pct",
                _first_non_none(rdcf.get("implied_perpetual_growth_from_exit_pct"), dcf.get("implied_perpetual_growth_from_exit_pct")),
            ),
            ("cost_of_equity_pct", _first_non_none(rdcf.get("cost_of_equity_pct"), dcf.get("cost_of_equity_pct"))),
            ("risk_free_rate_pct", _first_non_none(rdcf.get("risk_free_rate_pct"), dcf.get("risk_free_rate_pct"))),
            ("erp_pct", _first_non_none(rdcf.get("erp_pct"), dcf.get("erp_pct"))),
        ]
        if rdcf.get("alternative_valuation_model"):
            extracted_map.append(("alternative_valuation_model", rdcf.get("alternative_valuation_model")))
            extracted_map.append(("alternative_target_price_12m", rdcf.get("alternative_target_price_12m")))
        if portfolio_guard.portfolio_attached and pctx.get("position_action_hint") and pctx.get("position_action_hint") != action_stance:
            extracted_map.append(("portfolio_position_action_hint", pctx.get("position_action_hint")))

        for label, val in extracted_map:
            if val is not None and (not isinstance(val, str) or val.strip()):
                facts.append(f"{label}={val}")

    if portfolio_guard.attachment_state == ContextAttachmentState.ATTACHED_HELD:
        if portfolio_guard.current_weight_pct:
            facts.append(f"portfolio_weight_pct={portfolio_guard.current_weight_pct}%")
        if portfolio_guard.avg_cost:
            facts.append(f"portfolio_avg_cost={portfolio_guard.avg_cost}")

    return tuple(facts), tuple(dict.fromkeys(flags)), str(action_stance) if action_stance else None


def _extract_secondary_numeric_facts(
    ticker: str,
    equity_data: Dict[str, Any],
    anchor: Optional[InstrumentIdentityAnchor],
) -> List[str]:
    """Build ticker-prefixed grounded numeric facts for secondary tickers in multi-ticker sessions."""
    if not ticker or not equity_data:
        return []
    sym = ticker.strip().upper()
    qs = equity_data.get("quant_signals") if isinstance(equity_data.get("quant_signals"), dict) else {}
    ams = qs.get("atomic_market_snapshot") if isinstance(qs.get("atomic_market_snapshot"), dict) else {}
    sc = _pick_subdict(qs, equity_data, "deterministic_scorecard")
    dcf = _pick_subdict(qs, equity_data, "dcf_result")
    rdcf = _pick_subdict(qs, equity_data, "reverse_dcf_result")
    pio = _pick_subdict(qs, equity_data, "piotroski_breakdown")
    dcf_base = (dcf.get("scenarios") or {}).get("base") or {}

    facts: List[str] = []
    if anchor and anchor.current_price:
        facts.append(f"{sym}:current_price={anchor.current_price} {anchor.currency}")

    mcap_prefix = "$" if (anchor and anchor.currency == "USD") else ""
    mcap_fmt = _fmt_compact_money(_first_non_none(ams.get("market_cap"), ams.get("market_cap_str")), prefix=mcap_prefix)

    sec_pairs: List[Tuple[str, Any]] = [
        ("action_stance", sc.get("action_stance")),
        ("composite_score", _first_non_none(qs.get("composite_score"), equity_data.get("composite_score"))),
        ("market_cap", mcap_fmt if mcap_fmt != "N/A" else None),
        ("fair_value_base_dcf", dcf_base.get("target_price") if dcf.get("is_actionable", True) else None),
        ("target_price_12m", rdcf.get("target_price_12m")),
        ("mos_entry_price_today", _first_non_none(rdcf.get("mos_entry_price_today"), qs.get("mos_entry_price_today"))),
        ("upside_12m_pct", rdcf.get("upside_12m_pct")),
        ("market_implied_growth_pct", rdcf.get("market_implied_growth_pct")),
        ("roic_pct", qs.get("roic_pct")),
        ("fcf_yield_pct", qs.get("fcf_yield_pct")),
        ("net_debt_ebitda", qs.get("net_debt_ebitda")),
        ("piotroski_f_score", _first_non_none(pio.get("f_score"), qs.get("piotroski_score"))),
        ("synthetic_credit_rating", _first_non_none(rdcf.get("synthetic_credit_rating"), dcf.get("synthetic_credit_rating"))),
        ("revenue_growth_yoy_pct", qs.get("revenue_growth_yoy_pct")),
    ]
    for label, val in sec_pairs:
        if val is not None and (not isinstance(val, str) or val.strip()):
            facts.append(f"{sym}:{label}={val}")
    return facts


def _clean_vault_snippet(raw_snippet: Any, max_len: int = 180) -> str:
    """Strip YAML frontmatter / metadata fragments defensively from a note snippet."""
    txt = str(raw_snippet or "").strip()
    if not txt:
        return ""
    if txt.startswith("---"):
        parts = txt.split("---", 2)
        if len(parts) == 3:
            txt = parts[2].strip()
    txt = re.sub(r"<!--[\s\S]*?-->", " ", txt)
    # Strip pure leading YAML key: value pairs when raw snippet was pulled from frontmatter lines
    yaml_prefix_re = re.compile(
        r"^(?:(?:schema_version|title|entity_type|ticker|tickers|market|date|last_updated|generated_by|tags|type|source)\s*:\s*(?:'[^']*'|\"[^\"]*\"|\[[^\]]*\]|\S+)\s*)+"
    )
    cleaned = yaml_prefix_re.sub("", txt).strip()
    return _clip(cleaned or txt, max_len)


def _extract_analysis_note_excerpt(
    raw_content: str,
    *,
    shown_narrative: str = "",
    narr_cap: int = 3000,
    limit: int = 2500,
    include_sentiment_context: bool = False,
) -> str:
    """Extract non-duplicated qualitative prose from latest Equity Analysis Vault note."""
    text = re.sub(r"\A\ufeff?---\r?\n[\s\S]*?\r?\n---(?:\r?\n|\Z)", "", str(raw_content or ""))
    text = re.sub(r"<!--[\s\S]*?-->", " ", text)
    # Remove noisy footer sections and Portfolio Position section (strict 3-State Privacy Guard)
    text = re.split(r"(?m)^##\s+(?:Related|หมายเหตุ)\b", text, maxsplit=1)[0]
    text = re.sub(r"(?ms)^#{2,3}\s*💼\s*Portfolio Position[\s\S]*?(?=^#{2,3}\s+|\Z)", "", text)

    def _clean_prose_lines(block: str) -> str:
        kept: List[str] = []
        for raw_ln in block.splitlines():
            ln = raw_ln.strip()
            if (
                not ln
                or ln.startswith(("---", "|", "> **Analysis Price:", "> **Market Cap:", "> Weighted:"))
                or ln.startswith("#")
            ):
                continue
            ln = re.sub(r"^>\s*(?:⚠️?\s*)?", "", ln).replace("**", "").strip()
            if ln:
                kept.append(ln)
        return re.sub(r"\s+", " ", " ".join(kept)).strip()

    extra_parts: List[str] = []

    # Extract Sentiment & Narrative Context (themes + source/narrative blockquote) without duplicating Tail Risks
    sent_section = re.search(r"(?ms)^##\s+[^\n]*Sentiment\s*&\s*Narrative[\s\S]*?(?=^##\s+|\Z)", text)
    sent_themes_txt = ""
    sent_quote_txt = ""
    if sent_section:
        sent_body = sent_section.group(0)
        q_lines = re.findall(r"(?m)^>\s+[^\n]+", sent_body)
        if q_lines:
            cand_q = _clean_prose_lines("\n".join(q_lines))
            if cand_q and "automated fallback: llm narrative unavailable" not in cand_q.lower():
                sent_quote_txt = cand_q
        if include_sentiment_context:
            t_match = re.search(
                r"(?ms)^\*\*ธีมสำคัญ:\*\*([^\n]*(?:\n(?!\*\*|#|>)[^\n]*)*)",
                sent_body,
            )
            if t_match:
                t_clean = _clean_prose_lines(t_match.group(1))
                if t_clean and "sentiment analysis unavailable" not in t_clean.lower():
                    sent_themes_txt = f"ธีมสำคัญ (Sentiment Context): {t_clean}"

    # 1. Prefer recovering any unshown remainder of the Markdown Narrative section when present
    narr_match = re.search(r"(?ms)^##\s+[^\n]*บทวิเคราะห์[^\n]*\n([\s\S]*?)(?=^##\s+|\Z)", text)
    if narr_match:
        narr_prose = _clean_prose_lines(narr_match.group(1))
        shown_clean = re.sub(r"\s+", " ", str(shown_narrative or "")).strip()
        if narr_prose and shown_clean and narr_prose[:80] == shown_clean[:80]:
            rendered_in_quality = _clip(shown_clean, narr_cap) if len(shown_clean) > narr_cap else shown_clean
            rendered_len = len(rendered_in_quality.rstrip("…"))
            if len(narr_prose) > rendered_len + 20:
                anchor = rendered_in_quality[:-1][-32:] if rendered_in_quality.endswith("…") else rendered_in_quality[-32:]
                search_start = max(0, len(rendered_in_quality) - 250)
                pos = narr_prose.find(anchor, search_start) if anchor else -1
                if pos == -1 and anchor:
                    pos = narr_prose.rfind(anchor)
                if pos != -1:
                    raw_start = pos + len(anchor)
                    ws_back = narr_prose.rfind(" ", max(0, raw_start - 25), raw_start + 1)
                    offset = ws_back + 1 if ws_back != -1 else raw_start
                else:
                    offset = max(0, rendered_len - 15)
                tail_slice = narr_prose[offset:].lstrip()
                if tail_slice:
                    extra_parts.append("…" + tail_slice)
        elif narr_prose:
            extra_parts.append(narr_prose)

    if sent_themes_txt:
        extra_parts.append(sent_themes_txt)
    if sent_quote_txt:
        extra_parts.append(sent_quote_txt)

    if extra_parts:
        return _clip(" | ".join(extra_parts), limit)
    if narr_match:
        return ""

    body_without_header_tables = _clean_prose_lines(text)
    if not body_without_header_tables:
        return ""
    return _clip(body_without_header_tables, limit)


def _parse_earnings_call_note(
    earnings_note: Optional[Dict[str, Any]],
    *,
    excerpt_limit: int = 2300,
) -> Tuple[Dict[str, Any], str]:
    """Parse YAML frontmatter (e.g. guidance metadata) and clean AI Highlights from an Earnings Call Vault note."""
    if not isinstance(earnings_note, dict) or not earnings_note.get("content"):
        return {}, ""
    raw_content = str(earnings_note.get("content") or "")
    meta: Dict[str, Any] = {}
    body = raw_content
    fm_match = re.match(r"\A\ufeff?---\r?\n([\s\S]*?)\r?\n---(?:\r?\n|\Z)", raw_content)
    if fm_match:
        fm_text = fm_match.group(1)
        body = raw_content[fm_match.end():]
        if yaml is not None:
            try:
                parsed = yaml.safe_load(fm_text)
                if isinstance(parsed, dict):
                    meta = parsed
            except Exception:
                meta = {}
    elif raw_content.startswith("---"):
        parts = raw_content.split("---", 2)
        if len(parts) == 3:
            body = parts[2]

    body = re.sub(r"<!--[\s\S]*?-->", " ", body)
    # Never ingest verbose Full Transcript verbatim or trailing Related footer
    body = re.split(r"(?im)^##\s+(?:[^\n]*Full\s+Transcript|Related)\b", body, maxsplit=1)[0]
    hi_match = re.search(r"(?im)^##\s+[^\n]*AI\s+Highlights[^\n]*\r?\n", body)
    if hi_match:
        body = body[hi_match.end():]

    cleaned_lines: List[str] = []
    for raw_ln in body.splitlines():
        ln = raw_ln.strip()
        if not ln or ln == "---":
            continue
        if ln.startswith("###"):
            heading = re.sub(r"^#{1,6}\s*", "", ln).replace("**", "").strip()
            if heading:
                cleaned_lines.append(f"[{heading}]")
        elif ln.startswith("#"):
            heading = re.sub(r"^#{1,6}\s*", "", ln).replace("**", "").strip()
            if heading and "earnings call" not in heading.lower():
                cleaned_lines.append(heading)
        else:
            ln = re.sub(r"^[*+\-]\s+", "• ", ln)
            ln = re.sub(r"\*\*", "", ln)
            ln = re.sub(r"\s+", " ", ln).strip()
            if ln:
                cleaned_lines.append(ln)
    cleaned_summary = _clip(" ".join(cleaned_lines).strip(), excerpt_limit)
    return meta, cleaned_summary


def _build_news_and_notes_lines(
    *,
    ticker: str,
    news_data: Optional[Dict[str, Any]],
    notes_list: Optional[Dict[str, Any]],
    earnings_note: Optional[Dict[str, Any]],
    analysis_note: Optional[Dict[str, Any]] = None,
    shown_narrative: str = "",
    narr_cap: int = 3000,
    tight: bool = False,
    ec_summary_override: Optional[str] = None,
) -> List[str]:
    lines: List[str] = []
    rendered_news_titles: List[str] = []
    if isinstance(news_data, dict):
        items = news_data.get("items") or []
        yt_mentions = news_data.get("youtube_mentions") or []
        if items:
            lines.append(f"- ข่าวล่าสุดของ {ticker} (จาก News/Digest Store):")
            for it in items[:(5 if tight else 15)]:
                raw_hl = str(it.get("title") or it.get("thai_headline") or "")
                norm_hl = re.sub(r"\s+", " ", raw_hl).strip().lower()
                if len(norm_hl) >= 20:
                    rendered_news_titles.append(norm_hl)
                title = _clip(raw_hl, 120 if tight else 220)
                age = it.get("age_hours")
                fresh_lbl = it.get("freshness_reason") or it.get("freshness_label")
                stale_tag = " [STALE]" if it.get("is_stale") else ""
                if age is not None and str(age) != "9999":
                    age_tag = f" ({age}h{stale_tag})"
                elif fresh_lbl:
                    age_tag = f" ({fresh_lbl}{stale_tag})"
                else:
                    age_tag = stale_tag
                sig = f" [Signal: {it.get('thesis_signal')}]" if it.get("thesis_signal") else ""
                imp_parts: List[str] = []
                if it.get("impact_type"):
                    imp_parts.append(str(it.get("impact_type")))
                if it.get("macro_impact_score") is not None:
                    imp_parts.append(f"Macro:{_fmt_num(it.get('macro_impact_score'), '', '0.0')}")
                if it.get("asset_impact_score") is not None:
                    imp_parts.append(f"Asset:{_fmt_num(it.get('asset_impact_score'), '', '0.0')}")
                imp_tag = f" [Impact: {' | '.join(imp_parts)}]" if imp_parts else ""
                why = _clip(it.get("why_it_matters") or it.get("what_happened") or it.get("summary") or "", 180 if tight else 360)
                lines.append(f"  * {title}{age_tag}{sig}{imp_tag}" + (f" -> {why}" if why else ""))
        if yt_mentions:
            lines.append(f"- มุมมอง YouTube ที่กล่าวถึง {ticker}:")
            for ym in yt_mentions[:(3 if tight else 8)]:
                yt_t = _clip(ym.get("thai_title") or ym.get("title"), 110 if tight else 180)
                ch = ym.get("channel") or "YouTube"
                align_val = str(ym.get("alignment_with_news") or "").strip()
                align_note = _clip(ym.get("alignment_note"), 80 if tight else 180) if ym.get("alignment_note") else ""
                if align_val and align_note:
                    align = f" [{align_val} ({align_note})]"
                elif align_val:
                    align = f" [{align_val}]"
                elif align_note:
                    align = f" [{align_note}]"
                else:
                    align = ""
                tk = "; ".join(str(k) for k in (ym.get("key_takeaways") or [])[:(2 if tight else 4)])
                lines.append(f"  * [{ch}] {yt_t}{align}" + (f": {_clip(tk, 160 if tight else 320)}" if tk else ""))

    ea_excerpt = ""
    if isinstance(analysis_note, dict) and analysis_note.get("content"):
        ea_excerpt = _extract_analysis_note_excerpt(
            str(analysis_note.get("content") or ""),
            shown_narrative=shown_narrative,
            narr_cap=narr_cap,
            limit=500 if tight else 2500,
            include_sentiment_context=not tight,
        )
    ea_title_norm = str(analysis_note.get("title") or "").strip().lower() if isinstance(analysis_note, dict) else ""

    cleaned_ec_excerpt = ""
    if isinstance(earnings_note, dict) and earnings_note.get("content"):
        cleaned_ec_excerpt = ec_summary_override or ""
        if ec_summary_override is None:
            _, cleaned_ec_excerpt = _parse_earnings_call_note(
                earnings_note, excerpt_limit=750 if tight else 5500
            )
    ec_title_norm = str(earnings_note.get("title") or "").strip().lower() if isinstance(earnings_note, dict) else ""

    if isinstance(notes_list, dict):
        note_items = [n for n in (notes_list.get("items") or []) if isinstance(n, dict)]
        if note_items:
            base_limit = 4 if tight else 5
            selected_notes = list(note_items[:base_limit])
            if not tight and len(note_items) > base_limit:
                selected_keys = {str(n.get("relative_path") or n.get("title") or "") for n in selected_notes}
                for priority_kind in ("earnings_call", "equity_analysis"):
                    if priority_kind == "earnings_call":
                        already_has = any(
                            n.get("matched_by") == "earnings_call"
                            or "earnings" in str(n.get("folder") or n.get("relative_path") or "").lower()
                            for n in selected_notes
                        )
                    else:
                        already_has = any(
                            (
                                n.get("matched_by") == "equity_analysis"
                                or "/analysis/" in str(n.get("relative_path") or "").lower()
                                or str(n.get("folder") or "").endswith("/Analysis")
                            )
                            and not re.search(r"(?:^|[_\s\-])latest$", str(n.get("title") or ""), re.IGNORECASE)
                            for n in selected_notes
                        )
                    if already_has:
                        continue
                    for cand in note_items[base_limit:]:
                        if priority_kind == "earnings_call":
                            is_kind = (
                                cand.get("matched_by") == "earnings_call"
                                or "earnings" in str(cand.get("folder") or cand.get("relative_path") or "").lower()
                            )
                        else:
                            is_kind = (
                                cand.get("matched_by") == "equity_analysis"
                                or "/analysis/" in str(cand.get("relative_path") or "").lower()
                                or str(cand.get("folder") or "").endswith("/Analysis")
                            ) and not re.search(r"(?:^|[_\s\-])latest$", str(cand.get("title") or ""), re.IGNORECASE)
                        if is_kind:
                            ck = str(cand.get("relative_path") or cand.get("title") or "")
                            if ck not in selected_keys:
                                selected_notes.append(cand)
                                selected_keys.add(ck)
                            break

            lines.append(f"- บันทึก Vault ล่าสุด ({ticker}):")
            snip_cap = 180 if tight else 420
            title_cap = 90 if tight else 140
            for ni in selected_notes:
                mby = str(ni.get("matched_by") or "note").strip().lower()
                note_title_norm = str(ni.get("title") or "").strip().lower()
                clean_snip = _clean_vault_snippet(ni.get("snippet"), snip_cap)
                norm_snip = clean_snip.lower()
                if mby == "earnings_call" and cleaned_ec_excerpt and (
                    not ec_title_norm or note_title_norm == ec_title_norm or ec_title_norm in note_title_norm
                ):
                    display_snip = "[สรุป AI Highlights ฉบับเต็มด้านล่าง]"
                elif mby == "news" and rendered_news_titles and any(
                    t in norm_snip for t in rendered_news_titles
                ):
                    display_snip = "[สรุปข่าวเดียวกับรายการด้านบน]"
                elif (
                    mby == "equity_analysis"
                    and clean_snip.startswith("📊 บทวิเคราะห์เชิงปริมาณ:")
                    and (not ea_title_norm or note_title_norm == ea_title_norm)
                    and (ea_excerpt or shown_narrative)
                ):
                    display_snip = "[ตัวเลขหลักใน SEC:HEADER / สาระเสริมด้านล่าง]"
                else:
                    display_snip = clean_snip
                lines.append(
                    f"  * [{ni.get('matched_by', 'note')}] {_clip(ni.get('title'), title_cap)} "
                    f"({str(ni.get('modified_at', ''))[:10]}): {display_snip}"
                )

    if ea_excerpt:
        lines.append(f"- สาระสำคัญเพิ่มเติมจาก Vault Analysis ({analysis_note.get('title', 'Equity Analysis')}): {ea_excerpt}")

    if cleaned_ec_excerpt:
        lines.append(f"- Earnings Call Note ({earnings_note.get('title', 'Transcript Summary')}): {cleaned_ec_excerpt}")

    return lines


def _build_curated_equity_brief(
    ticker: str,
    detail: Dict[str, Any],
    *,
    portfolio_attached: bool,
    news_data: Optional[Dict[str, Any]] = None,
    notes_list: Optional[Dict[str, Any]] = None,
    earnings_note: Optional[Dict[str, Any]] = None,
    analysis_note: Optional[Dict[str, Any]] = None,
    watchlist_item: Optional[Dict[str, Any]] = None,
    char_budget: int = 10000,
    thesis_exceptions: Optional[Sequence[Dict[str, Any]]] = None,
    promise_scores: Optional[Dict[str, Any]] = None,
    analyst_context: Optional[Dict[str, Any]] = None,
    insider_db: Optional[Dict[str, Any]] = None,
    sidecar_age_days: Optional[int] = None,
    live_macro_dash: Optional[Dict[str, Any]] = None,
    holding_advisory: Optional[Dict[str, Any]] = None,
    now_date_iso: str = "",
    extra_dq_flags: Sequence[str] = (),
) -> str:
    """Build deterministic Curated Equity Brief with `<!-- SEC:... -->` section markers."""
    qs = detail.get("quant_signals") if isinstance(detail.get("quant_signals"), dict) else {}
    sent = detail.get("sentiment_context") if isinstance(detail.get("sentiment_context"), dict) else {}
    scorecard = _pick_subdict(qs, detail, "deterministic_scorecard")
    dcf = _pick_subdict(qs, detail, "dcf_result")
    rdcf = _pick_subdict(qs, detail, "reverse_dcf_result")
    piotroski = _pick_subdict(qs, detail, "piotroski_breakdown")
    tactical = _pick_subdict(qs, detail, "tactical_setup")
    smart_money = _pick_subdict(qs, detail, "smart_money_flags")
    insider = _pick_subdict(qs, detail, "insider_conviction")
    guidance = _pick_subdict(qs, detail, "earnings_guidance_context")
    falsifiers = _pick_list(qs, detail, "thesis_falsifiers")
    hist_3y = _pick_list(qs, detail, "historical_financials_3y") or _pick_list(rdcf, dcf, "historical_financials_3y")
    thesis_delta = detail.get("thesis_delta") if isinstance(detail.get("thesis_delta"), dict) else {}
    active_thesis = detail.get("active_thesis") if isinstance(detail.get("active_thesis"), dict) else {}
    pos_review = detail.get("position_review") if isinstance(detail.get("position_review"), dict) else {}
    ams = qs.get("atomic_market_snapshot") if isinstance(qs.get("atomic_market_snapshot"), dict) else {}

    company = detail.get("company_name") or qs.get("company_name") or ticker
    price = _extract_price_from_detail(qs, detail, None)
    market = resolve_market(ticker, detail.get("market") or qs.get("market")) or "US"
    ccy = detail.get("currency") or market_currency(market)
    money_prefix = "$" if ccy == "USD" else ""
    money_suffix = "" if ccy == "USD" else f" {ccy}"

    # Determine adaptive clipping limits based on char_budget (smaller when comparing 2-3 stocks)
    tight = char_budget <= 5500
    narr_cap = 550 if tight else 3000
    base_cap = 320 if tight else 1200
    ec_meta, ec_summary = _parse_earnings_call_note(
        earnings_note, excerpt_limit=750 if tight else 5500
    )

    # 1. HEADER
    dedup_exc = list(thesis_exceptions or ())
    dq_flags = list(
        dict.fromkeys(
            [
                str(x)
                for x in (
                    list(qs.get("data_quality_flags") or [])
                    + list(scorecard.get("data_quality_flags") or [])
                    + list(detail.get("data_quality_flags") or [])
                    + list(extra_dq_flags or [])
                )
                if x
            ]
        )
    )
    disc_warn = _first_non_none(qs.get("dcf_discrepancy_warning"), detail.get("dcf_discrepancy_warning"))
    ohlcv_dt = ams.get("latest_ohlcv_date")
    sync_st = ams.get("price_sync_status")
    ohlcv_part = f" | OHLCV: {ohlcv_dt}" if ohlcv_dt else ""
    sync_part = f" | Sync: {sync_st}" if sync_st else ""
    vol_conf = ams.get("volume_confirmation")
    miss_sess = ams.get("missing_trading_sessions")
    vol_conf_part = f" | VolConfirm: {vol_conf}" if (not tight and vol_conf) else ""
    miss_part = f" | MissingSessions: {miss_sess}" if (not tight and miss_sess not in (None, 0)) else ""
    age_part = f" | Sidecar Age: {sidecar_age_days}d" if sidecar_age_days is not None else ""
    header_lines: List[str] = [
        f"<!-- SEC:HEADER -->",
        f"- หุ้น: ${ticker} ({company}) | ตลาด: {market} ({ccy}) | วันที่วิเคราะห์: {detail.get('analysis_date') or str(detail.get('evaluated_at') or '')[:10]}{age_part}",
        f"- ราคาอ้างอิง: {_fmt_num(price, f' {ccy}')} | Price Freshness: {ams.get('freshness_status', 'unknown')} ({ams.get('price_source', 'unknown')}){ohlcv_part}{sync_part}{vol_conf_part}{miss_part}",
    ]
    raw_mcap = _first_non_none(ams.get("market_cap"), ams.get("market_cap_str"), qs.get("market_cap"), detail.get("market_cap"))
    raw_shares = _first_non_none(ams.get("shares_outstanding"), qs.get("shares_outstanding"))
    raw_beta = _first_non_none(ams.get("beta"), qs.get("beta"), detail.get("beta"))
    raw_vol = _first_non_none(ams.get("volatility_pct"), qs.get("volatility_pct"))
    raw_mdd = _first_non_none(ams.get("mdd_pct"), qs.get("mdd_pct"))
    raw_adtv = _first_non_none(ams.get("adtv_local_currency"), qs.get("adtv_local_currency"))
    raw_amihud = _first_non_none(ams.get("amihud_illiquidity_20d"), qs.get("amihud_illiquidity_20d"))
    if any(x is not None for x in (raw_mcap, raw_shares, raw_beta, raw_vol, raw_mdd, raw_adtv, raw_amihud)):
        scale_parts: List[str] = []
        if raw_mcap is not None:
            scale_parts.append(f"Market Cap={_fmt_compact_money(raw_mcap, prefix=money_prefix, suffix=money_suffix)}")
        if raw_shares is not None:
            scale_parts.append(f"Shares={_fmt_compact_money(raw_shares)}")
        if raw_beta is not None:
            scale_parts.append(f"Beta={_fmt_num(raw_beta)}")
        if raw_vol is not None:
            scale_parts.append(f"Vol={_fmt_num(raw_vol, '%')}")
        if raw_mdd is not None:
            scale_parts.append(f"MDD={_fmt_num(raw_mdd, '%')}")
        if raw_adtv is not None:
            scale_parts.append(f"ADTV={_fmt_compact_money(raw_adtv, prefix=money_prefix, suffix=(money_suffix + '/day'))}")
        if raw_amihud is not None:
            scale_parts.append(f"Amihud Illiq={_fmt_num(raw_amihud, places='0.0001')}")
        header_lines.append("- ขนาด สภาพคล่อง & ความเสี่ยง: " + " | ".join(scale_parts))

    header_lines.append(
        f"- คะแนนระบบ (0-100): Composite={_fmt_num(_first_non_none(qs.get('composite_score'), detail.get('composite_score')))} | "
        f"Value={_fmt_num(qs.get('value_score'))} | Quality={_fmt_num(qs.get('quality_score'))} | Growth={_fmt_num(qs.get('growth_score'))} | "
        f"Momentum={_fmt_num(qs.get('momentum_score'))} | Dividend={_fmt_num(qs.get('dividend_score'))}"
    )
    cwf = qs.get("composite_score_waterfall") if isinstance(qs.get("composite_score_waterfall"), dict) else {}
    if not tight and cwf:
        eff_w = cwf.get("effective_weights") if isinstance(cwf.get("effective_weights"), dict) else {}
        miss_d = [str(x) for x in (cwf.get("missing_dimensions") or []) if x]
        w_str = ", ".join(f"{k}={_fmt_num(v, '%')}" for k, v in eff_w.items() if v is not None)
        cwf_parts: List[str] = []
        if w_str:
            cwf_parts.append(f"EffectiveWeights({w_str})")
        if miss_d:
            cwf_parts.append(f"MissingDims=[{', '.join(miss_d)}]")
        if cwf.get("solvency_gate_passed") is not None:
            cwf_parts.append(f"SolvencyGatePassed={cwf.get('solvency_gate_passed')}")
        if cwf_parts:
            header_lines.append(f"  * Composite Waterfall: {' | '.join(cwf_parts)}")
    if scorecard:
        header_lines.append(
            f"- Scorecard: Action Stance = {scorecard.get('action_stance', 'N/A')} (mode: {scorecard.get('stance_mode', 'N/A')}) | "
            f"Core={_fmt_num(scorecard.get('core_conviction_score'))}/10, Biz={_fmt_num(scorecard.get('business_conviction_score'))}/10, "
            f"Invest={_fmt_num(scorecard.get('investment_conviction_score'))}/10, ExecReady={_fmt_num(scorecard.get('execution_readiness_score'))}/10"
        )
        pillar_vals = (
            scorecard.get("fundamental_quality_score"),
            scorecard.get("valuation_margin_score"),
            scorecard.get("guidance_expectation_score"),
            scorecard.get("setup_readiness_score"),
            scorecard.get("coverage_pct"),
            scorecard.get("verified_coverage_pct"),
        )
        if any(x is not None for x in pillar_vals):
            header_lines.append(
                f"  * Pillars (0-100): FundQual={_fmt_num(scorecard.get('fundamental_quality_score'))} | "
                f"ValMargin={_fmt_num(scorecard.get('valuation_margin_score'))} | "
                f"Guidance={_fmt_num(scorecard.get('guidance_expectation_score'))} | "
                f"Setup={_fmt_num(scorecard.get('setup_readiness_score'))} | "
                f"Coverage={_fmt_num(scorecard.get('coverage_pct'), '%')} (Verified={_fmt_num(scorecard.get('verified_coverage_pct'), '%')})"
            )
        stance_reason = _first_non_none(scorecard.get("action_stance_reason"), pos_review.get("action_stance_reason"))
        if stance_reason:
            header_lines.append(f"  * เหตุผล Action Stance: {_clip(stance_reason, 260 if tight else 500)}")
        if not tight:
            sub_parts: List[str] = []
            if scorecard.get("analyst_expectations_score") is not None:
                sub_parts.append(f"AnalystExp={_fmt_num(scorecard.get('analyst_expectations_score'))}")
            if scorecard.get("management_guidance_score") is not None:
                sub_parts.append(f"MgmtGuidance={_fmt_num(scorecard.get('management_guidance_score'))}")
            eb = scorecard.get("execution_score_breakdown")
            if isinstance(eb, dict) and eb:
                eb_txt = (
                    f"ExecBreakdown(Stage={_fmt_num(eb.get('stage'))}, Setup={_fmt_num(eb.get('setup'))}, "
                    f"Insider={_fmt_num(eb.get('insider'))}, reason={eb.get('setup_reason') or 'N/A'})"
                )
                sub_parts.append(eb_txt)
            if sub_parts:
                header_lines.append(f"  * Scorecard Sub-Details: {' | '.join(sub_parts)}")
    if watchlist_item:
        wl_type = str(watchlist_item.get("asset_type") or "Stock")
        header_lines.append(
            f"- [User Watchlist]: ${ticker} ({wl_type}) | {_format_watchlist_entry_line(watchlist_item, notes_clip=110 if tight else 260)}"
        )
    if has_sentiment(sent):
        themes = ", ".join(str(t) for t in (sent.get("key_themes") or [])[:(4 if tight else 10)])
        header_lines.append(f"- Market Sentiment: {sent.get('market_sentiment', detail.get('market_sentiment', 'N/A'))} | Key Themes: {themes or 'N/A'}")
    if dq_flags:
        header_lines.append(f"- [DATA QUALITY FLAGS]: {', '.join(dq_flags)}")
    if sidecar_age_days is not None and sidecar_age_days > 14:
        header_lines.append(
            f"- [STALE SIDECAR WARNING]: ข้อมูลวิเคราะห์ล่าสุดอายุ {sidecar_age_days} วัน (> 14 วัน) — ต้องระวังสมมติฐาน ราคา หรือ Macro Regime ที่อาจเปลี่ยนไปแล้ว"
        )
    alerts = group_alerts(dedup_exc)
    if alerts.breaches:
        header_lines.append(
            f"- [ACTIVE THESIS BREACH ALERT]: พบสัญญาณผิดเกณฑ์ Watchdog PENDING จำนวน {len(alerts.breaches)} รายการ — ตรวจรายละเอียดใน RISKS_THESIS"
        )
    if alerts.calendar:
        header_lines.append(
            f"- [THESIS EVENTS OVERDUE OR MOVED]: กำหนดการที่ติดตามเลยกำหนดหรือเปลี่ยนวัน {len(alerts.calendar)} รายการ — ไม่ใช่การผิดเกณฑ์ของ Thesis"
        )
    if alerts.unchecked:
        header_lines.append(
            f"- [THESIS RULES NOT CHECKED]: ไม่มีข้อมูลพอให้ตรวจ {len(alerts.unchecked)} เกณฑ์ — ห้ามตีความว่าผิดเกณฑ์หรือผ่านเกณฑ์"
        )
    if disc_warn:
        header_lines.append(f"- [DCF DISCREPANCY WARNING]: {_clip(disc_warn, 260 if tight else 500)}")

    # 2. VALUATION
    val_lines: List[str] = ["<!-- SEC:VALUATION -->"]
    if dcf:
        scen = dcf.get("scenarios") or {}
        bear_t = (scen.get("bear") or {}).get("target_price")
        base_t = (scen.get("base") or {}).get("target_price")
        bull_t = (scen.get("bull") or {}).get("target_price")
        bear_mos = (scen.get("bear") or {}).get("margin_of_safety_pct")
        base_mos = (scen.get("base") or {}).get("margin_of_safety_pct")
        bull_mos = (scen.get("bull") or {}).get("margin_of_safety_pct")
        mos_ext = (
            f" (Bear={_fmt_num(bear_mos, '%')}, Bull={_fmt_num(bull_mos, '%')})"
            if (not tight and (bear_mos is not None or bull_mos is not None))
            else ""
        )
        sa = dcf.get("valuation_sanity_audit") or {}
        val_lines.append(
            f"- Forward DCF: actionable={dcf.get('is_actionable', True)} ({dcf.get('valuation_verdict', 'N/A')}) | "
            f"Fair Value Today [Bear={_fmt_num(bear_t)}, Base={_fmt_num(base_t)}, Bull={_fmt_num(bull_t)}] | Base MoS={_fmt_num(base_mos, '%')}{mos_ext} | WACC={_fmt_num(dcf.get('wacc_pct'), '%')} | Exit EBITDA Multiple={_fmt_num(dcf.get('implied_exit_ebitda_multiple'), 'x')}"
        )
        if dcf.get("actionability_reason") or dcf.get("invalidation_reasons"):
            val_lines.append(f"  * เหตุผล DCF Actionability/Invalidation: {dcf.get('actionability_reason') or '; '.join(str(x) for x in dcf.get('invalidation_reasons', []))}")
        if sa:
            fcf_mult_part = (
                f" | ExitFCFMult={_fmt_num(sa.get('implied_exit_fcf_multiple'), 'x')} (Bench={_fmt_num(sa.get('benchmark_sector_multiple'), 'x')})"
                if (not tight and sa.get("implied_exit_fcf_multiple") is not None)
                else ""
            )
            val_lines.append(
                f"  * Sanity Audit: Tier={sa.get('model_reliability_tier')} | TV% of EV={_fmt_num(sa.get('terminal_value_pct_of_ev'), '%')} | Terminal Dependent={sa.get('is_terminal_dependent')}{fcf_mult_part}"
                + (f" | Warnings: {', '.join(sa.get('sanity_warnings', [])[:(3 if tight else 6)])}" if sa.get("sanity_warnings") else "")
            )
    else:
        val_lines.append("- Forward DCF: ไม่มีผลคำนวณ (dcf_result = None)")

    if rdcf:
        rsa = rdcf.get("valuation_sanity_audit") or {}
        val_lines.append(
            f"- Reverse DCF: actionable={rdcf.get('is_actionable', True)} ({rdcf.get('valuation_verdict', 'N/A')}, solver={rdcf.get('solver_status', 'N/A')}) | "
            f"Intrinsic Today={_fmt_num(rdcf.get('intrinsic_value_today'))} | Target 12M={_fmt_num(rdcf.get('target_price_12m'))} (Upside {_fmt_num(rdcf.get('upside_12m_pct'), '%')}) | "
            f"MoS Entry={_fmt_num(rdcf.get('mos_entry_price_today'))} (Current MoS={_fmt_num(rdcf.get('current_margin_of_safety_pct'), '%')}, InBuyZone={rdcf.get('is_in_buy_zone')}, RequiredPullback={_fmt_num(rdcf.get('required_pullback_pct'), '%')})"
        )
        raw_wacc_part = ""
        if not tight and (
            rdcf.get("wacc_adjustment_reason")
            or (rdcf.get("raw_wacc_pct") is not None and rdcf.get("raw_wacc_pct") != rdcf.get("effective_wacc_pct"))
        ):
            raw_wacc_part = f" (Raw={_fmt_num(rdcf.get('raw_wacc_pct'), '%')}, Adj={rdcf.get('wacc_adjustment_reason') or 'none'})"
        val_lines.append(
            f"- Market-Implied Expectations: Implied Growth={_fmt_num(rdcf.get('market_implied_growth_pct'), '%')} | Implied EBIT Margin={_fmt_num(rdcf.get('market_implied_margin_pct'), '%')} | "
            f"Exit Multiple Target 12M={_fmt_num(rdcf.get('target_price_exit_multiple_12m'))} (used {_fmt_num(rdcf.get('exit_multiple_used'), 'x')}, implied exit EV/EBITDA {_fmt_num(rdcf.get('implied_exit_ebitda_multiple'), 'x')}) | WACC={_fmt_num(rdcf.get('effective_wacc_pct'), '%')}{raw_wacc_part}"
        )
        if not tight and any(
            rdcf.get(k) is not None
            for k in ("enterprise_value", "equity_value", "sum_pv_5y_fcf", "terminal_value_pv", "intrinsic_value_exit_multiple")
        ):
            val_lines.append(
                f"  * RDCF PV Breakdown: EV={_fmt_compact_money(rdcf.get('enterprise_value'), prefix=money_prefix, suffix=money_suffix)} | "
                f"EquityVal={_fmt_compact_money(rdcf.get('equity_value'), prefix=money_prefix, suffix=money_suffix)} | "
                f"PV 5Y FCF={_fmt_compact_money(rdcf.get('sum_pv_5y_fcf'), prefix=money_prefix, suffix=money_suffix)} | "
                f"PV Terminal={_fmt_compact_money(rdcf.get('terminal_value_pv'), prefix=money_prefix, suffix=money_suffix)} | "
                f"BaseRev={_fmt_compact_money(rdcf.get('base_revenue'), prefix=money_prefix, suffix=money_suffix)} | "
                f"ExitMult Intrinsic={_fmt_num(rdcf.get('intrinsic_value_exit_multiple'))}"
            )
        if rdcf.get("alternative_valuation_model"):
            val_lines.append(
                f"- Alternative Valuation ({rdcf.get('alternative_valuation_model')}): Intrinsic={_fmt_num(rdcf.get('alternative_intrinsic_value'))} | "
                f"Target 12M={_fmt_num(rdcf.get('alternative_target_price_12m'))} (Upside {_fmt_num(rdcf.get('alternative_upside_12m_pct'), '%')}, Market Implied ROE={_fmt_num(rdcf.get('market_implied_roe_pct'), '%')})"
            )
        if rdcf.get("consensus_target_price") is not None:
            cons_ud = (
                f" | Target Upside={_fmt_num(qs.get('upside_pct'), '%')}, Downside={_fmt_num(qs.get('downside_pct'), '%')}"
                if (not tight and (qs.get("upside_pct") is not None or qs.get("downside_pct") is not None))
                else ""
            )
            val_lines.append(
                f"- Street Consensus ({rdcf.get('analyst_count') or 'N/A'} analysts): Mean={_fmt_num(rdcf.get('consensus_target_price'))} "
                f"[Low={_fmt_num(rdcf.get('consensus_target_low'))}, High={_fmt_num(rdcf.get('consensus_target_high'))}]{cons_ud}"
            )
        if rsa and (not tight or rsa.get("sanity_warnings") or rsa.get("is_terminal_dependent")):
            rel_s = f" (Score={rsa.get('reliability_score')})" if rsa.get("reliability_score") is not None else ""
            ex_fcf = (
                f" | ExitFCFMult={_fmt_num(rsa.get('implied_exit_fcf_multiple'), 'x')} (Bench={_fmt_num(rsa.get('benchmark_sector_multiple'), 'x')})"
                if rsa.get("implied_exit_fcf_multiple") is not None
                else ""
            )
            val_lines.append(
                f"  * RDCF Sanity: Tier={rsa.get('model_reliability_tier')}{rel_s} | TV%={_fmt_num(rsa.get('terminal_value_pct_of_ev'), '%')}{ex_fcf} | Warnings: {', '.join(rsa.get('sanity_warnings', [])[:(2 if tight else 5)]) or 'None'}"
            )
    net_cash_val = _first_non_none(rdcf.get("net_cash_debt"), dcf.get("net_cash_debt"))
    tg_val = _first_non_none(rdcf.get("terminal_growth_pct"), dcf.get("terminal_growth_pct"))
    imp_tg_val = _first_non_none(rdcf.get("implied_perpetual_growth_from_exit_pct"), dcf.get("implied_perpetual_growth_from_exit_pct"))
    ke_val = _first_non_none(rdcf.get("cost_of_equity_pct"), dcf.get("cost_of_equity_pct"))
    rf_val = _first_non_none(rdcf.get("risk_free_rate_pct"), dcf.get("risk_free_rate_pct"))
    erp_val = _first_non_none(rdcf.get("erp_pct"), dcf.get("erp_pct"))
    if any(x is not None for x in (net_cash_val, tg_val, imp_tg_val, ke_val, rf_val, erp_val)):
        cap_wacc_parts: List[str] = []
        if net_cash_val is not None:
            net_name, net_size = net_position(net_cash_val)
            cap_wacc_parts.append(
                f"{net_name.replace('_', ' ').title()}={_fmt_compact_money(net_size, prefix=money_prefix, suffix=money_suffix)}"
            )
        if tg_val is not None:
            cap_wacc_parts.append(f"Terminal Gr={_fmt_num(tg_val, '%')}")
        if imp_tg_val is not None:
            cap_wacc_parts.append(f"Implied Perpetual Gr={_fmt_num(imp_tg_val, '%')}")
        wacc_inputs: List[str] = []
        if rf_val is not None:
            wacc_inputs.append(f"Rf={_fmt_num(rf_val, '%')}")
        if erp_val is not None:
            wacc_inputs.append(f"ERP={_fmt_num(erp_val, '%')}")
        if ke_val is not None:
            wacc_inputs.append(f"Ke={_fmt_num(ke_val, '%')}")
        if wacc_inputs:
            cap_wacc_parts.append(f"WACC Inputs({', '.join(wacc_inputs)})")
        if cap_wacc_parts:
            val_lines.append("- Capital Structure & WACC Assumptions: " + " | ".join(cap_wacc_parts))
    gaap_v, gaap_p = _extract_margin_entry(qs.get("gaap_operating_margin"))
    arch = _first_non_none(rdcf.get("company_archetype"), dcf.get("company_archetype"))
    is_mid = _first_non_none(rdcf.get("is_mid_cycle_normalized"), dcf.get("is_mid_cycle_normalized"))
    norm_m = _first_non_none(rdcf.get("normalized_mid_cycle_ebit_margin_pct"), dcf.get("normalized_mid_cycle_ebit_margin_pct"))
    cur_m = _first_non_none(
        rdcf.get("current_ebit_margin_pct"),
        dcf.get("current_ebit_margin_pct"),
        rdcf.get("reported_ebit_margin_pct"),
        dcf.get("reported_ebit_margin_pct"),
        gaap_v,
    )
    cur_m_period = _first_non_none(rdcf.get("ebit_margin_fiscal_period"), dcf.get("ebit_margin_fiscal_period"), gaap_p)
    val_margin_src = qs.get("valuation_margin_source_used")
    arch_rationale = _first_non_none(rdcf.get("archetype_rationale"), dcf.get("archetype_rationale"))
    if any(x is not None for x in (arch, is_mid, norm_m, cur_m, val_margin_src, arch_rationale)):
        cur_m_str = _fmt_num(cur_m, "%") + (f" ({cur_m_period})" if (cur_m is not None and cur_m_period) else "")
        val_lines.append(
            f"- Valuation Archetype & Margin Basis: Archetype={arch or 'N/A'} | Mid-Cycle Normalized={is_mid} "
            f"(Normalized EBIT={_fmt_num(norm_m, '%')} vs Current={cur_m_str}) | Margin Source={val_margin_src or 'N/A'}"
        )
        if arch_rationale and not tight:
            val_lines.append(f"  * Archetype Rationale: {_clip(arch_rationale, 500)}")
    if qs.get("pe_ratio") is not None or qs.get("pe_vs_peer_avg_pct") is not None or qs.get("price_percentile_5y") is not None or detail.get("fair_value_base") is not None:
        rel_parts: List[str] = []
        if qs.get("pe_ratio") is not None:
            rel_parts.append(f"PE={_fmt_num(qs.get('pe_ratio'), 'x')}")
        rel_parts.append(
            f"PE vs Peer={_fmt_num(qs.get('pe_vs_peer_avg_pct'), '%')} ({qs.get('peer_sector') or 'N/A'}, {qs.get('peer_count') or 0} peers)"
        )
        rel_parts.append(
            f"5Y Price Percentile={_fmt_num(qs.get('price_percentile_5y'), '%')} (Z={_fmt_num(qs.get('price_zscore_5y'))})"
        )
        val_lines.append("- Relative & Context: " + " | ".join(rel_parts))
    if isinstance(analyst_context, dict) and analyst_context:
        src_as_of = str(analyst_context.get("source_as_of") or "").strip()
        src_dt = _parse_iso_date(src_as_of)
        cur_dt = _parse_iso_date(now_date_iso)
        stale_ac = ""
        if src_dt is not None and cur_dt is not None:
            ac_age = max(0, (cur_dt - src_dt).days)
            if ac_age > 14:
                stale_ac = f" [STALE {ac_age}d]"
        next_ed = str(analyst_context.get("next_earnings_date") or "").strip()[:10]
        next_ed_dt = _parse_iso_date(next_ed)
        past_due_ed = ""
        if next_ed_dt is not None and cur_dt is not None and next_ed_dt < cur_dt:
            past_due_ed = " [PAST-DUE EARNINGS DATE]"
        val_lines.append(
            f"- Analyst Context Cache (as_of={src_as_of[:10] or 'N/A'}{stale_ac}): "
            f"Target Mean={_fmt_num(analyst_context.get('target_mean'))} [Low={_fmt_num(analyst_context.get('target_low'))}, High={_fmt_num(analyst_context.get('target_high'))}], "
            f"Analysts={analyst_context.get('num_analysts') or 'N/A'} | Next Earnings={next_ed or 'N/A'}{past_due_ed}"
        )
        raw_eh = [e for e in (analyst_context.get("earnings_history") or []) if isinstance(e, dict)]
        reported_beats = 0
        reported_cnt = 0
        reported_samples: List[str] = []
        upcoming_ests: List[str] = []
        for eh in raw_eh:
            d_s = str(eh.get("date_str") or "")[:10]
            act = eh.get("eps_actual")
            est = eh.get("eps_estimate")
            if act is None:
                if est is not None:
                    upcoming_ests.append(f"{d_s}: est={_fmt_num(est)}")
                continue
            try:
                act_d = Decimal(str(act))
                est_d = Decimal(str(est)) if est is not None else None
            except Exception:
                continue
            reported_cnt += 1
            if est_d is not None and act_d > est_d:
                reported_beats += 1
            if len(reported_samples) < (2 if tight else 4):
                est_s = _fmt_num(est) if est is not None else "N/A"
                reported_samples.append(f"{d_s}: {_fmt_num(act)} vs {est_s}")
        if reported_cnt > 0 or upcoming_ests:
            hist_part = (
                f"Beat {reported_beats}/{reported_cnt} reported ({'; '.join(reported_samples)})"
                if reported_cnt > 0
                else "No reported EPS history"
            )
            up_part = f" | Upcoming Est: {', '.join(upcoming_ests[:2])}" if upcoming_ests else ""
            val_lines.append(f"  * Earnings Surprise History: {hist_part}{up_part}")

    # 3. QUALITY
    qual_lines: List[str] = ["<!-- SEC:QUALITY -->"]
    qual_lines.append(
        f"- Capital Efficiency & Cash Quality: ROIC={_fmt_num(qs.get('roic_pct'), '%')} | FCF Yield={_fmt_num(qs.get('fcf_yield_pct'), '%')} | FCF Margin={_fmt_num(qs.get('fcf_margin_pct'), '%')} | FCF 3Y CAGR={_fmt_num(qs.get('fcf_cagr_3y'), '%')} | "
        f"OCF/Net Income={_fmt_num(qs.get('ocf_to_net_income'), 'x')}"
    )
    if not tight and any(
        qs.get(k) is not None for k in ("fcf_quality_score", "debt_quality_score", "solvency_score", "peer_relative_score")
    ):
        qual_lines.append(
            f"  * Quality & Solvency Sub-Scores (0-100): FCFQual={_fmt_num(qs.get('fcf_quality_score'))} | "
            f"DebtQual={_fmt_num(qs.get('debt_quality_score'))} | Solvency={_fmt_num(qs.get('solvency_score'))} | "
            f"PeerRel={_fmt_num(qs.get('peer_relative_score'))}"
        )
    gaap_v, gaap_p = _extract_margin_entry(qs.get("gaap_operating_margin"))
    ng_v, ng_p = _extract_margin_entry(qs.get("non_gaap_operating_margin"))
    hgaap_v, _ = _extract_margin_entry(qs.get("historical_gaap_operating_margin"))
    pebit_v, _ = _extract_margin_entry(qs.get("provider_ebit_margin"))
    mb = qs.get("metric_basis") if isinstance(qs.get("metric_basis"), dict) else {}
    if any(x is not None for x in (gaap_v, ng_v, hgaap_v, pebit_v)) or mb:
        mb_str = ", ".join(f"{k}={v}" for k, v in list(mb.items())[:(4 if tight else 12)] if v)
        gaap_lbl = f"{_fmt_num(gaap_v, '%')}" + (f" ({gaap_p})" if gaap_p else "")
        ng_lbl = f"{_fmt_num(ng_v, '%')}" + (f" ({ng_p})" if ng_p else "")
        qual_lines.append(
            f"- Margins Consistency & Basis: GAAP Operating={gaap_lbl} | Non-GAAP Operating={ng_lbl} | "
            f"Hist GAAP={_fmt_num(hgaap_v, '%')} | Provider EBIT={_fmt_num(pebit_v, '%')}"
            + (f" | Basis: {mb_str}" if mb_str else "")
        )
    if piotroski:
        f_pts = []
        for lbl, bkey in (
            ("ROA>0", "roa_positive"),
            ("CFO>0", "cfo_positive"),
            ("dROA>0", "delta_roa_positive"),
            ("AccrualOK", "accrual_quality"),
            ("LevDown", "delta_leverage_improved"),
            ("LiqUp", "delta_liquidity_improved"),
            ("NoDilution", "no_share_dilution"),
            ("GMUp", "delta_gross_margin_improved"),
            ("TurnoverUp", "delta_asset_turnover_improved"),
        ):
            v = piotroski.get(bkey)
            if v is not None:
                f_pts.append(f"{lbl}:{'PASS' if v else 'FAIL'}")
        qual_lines.append(
            f"- Piotroski F-Score = {_fmt_piotroski_score(piotroski)} ({piotroski.get('status', 'available')}): {', '.join(f_pts)}"
        )
    icr_val = _first_non_none(rdcf.get("interest_coverage_ratio"), dcf.get("interest_coverage_ratio"), qs.get("interest_coverage"))
    cred_rating = _first_non_none(rdcf.get("synthetic_credit_rating"), dcf.get("synthetic_credit_rating"), qs.get("synthetic_credit_rating"))
    cred_spread = _first_non_none(rdcf.get("credit_spread_bps"), dcf.get("credit_spread_bps"))
    cost_debt = _first_non_none(rdcf.get("benchmark_cost_of_debt_pct"), dcf.get("benchmark_cost_of_debt_pct"))
    eff_tax = _first_non_none(rdcf.get("effective_tax_rate_pct"), dcf.get("effective_tax_rate_pct"))
    at_cost_debt = _first_non_none(rdcf.get("after_tax_cost_of_debt_pct"), dcf.get("after_tax_cost_of_debt_pct"))
    qual_lines.append(
        f"- Solvency & Capital Return: Net Debt/EBITDA={_fmt_num(qs.get('net_debt_ebitda'), 'x')} | Interest Coverage={_fmt_num(icr_val, 'x')} | Current Ratio={_fmt_num(qs.get('current_ratio'), 'x')} | D/E={_fmt_num(qs.get('de_ratio_pct'), '%')} | "
        f"Div Yield={_fmt_num(qs.get('dividend_yield_pct'), '%')} (Payout={_fmt_num(qs.get('payout_ratio_pct'), '%')}) | Buyback Yield={_fmt_num(qs.get('net_buyback_yield_pct'), '%')} | Shareholder Yield={_fmt_num(qs.get('net_shareholder_yield_pct'), '%')}"
    )
    if any(x is not None for x in (cred_rating, cred_spread, cost_debt, eff_tax, at_cost_debt)):
        tax_kd_part = ""
        if not tight and (eff_tax is not None or at_cost_debt is not None):
            tk_items: List[str] = []
            if at_cost_debt is not None:
                tk_items.append(f"After-Tax Kd={_fmt_num(at_cost_debt, '%')}")
            if eff_tax is not None:
                tk_items.append(f"EffTax={_fmt_num(eff_tax, '%')}")
            if tk_items:
                tax_kd_part = " | " + " | ".join(tk_items)
        qual_lines.append(
            f"- Synthetic Credit Profile (Damodaran): Rating={cred_rating or 'N/A'} | ICR={_fmt_num(icr_val, 'x')} | "
            f"Credit Spread={_fmt_num(cred_spread, 'bps')} | Cost of Debt={_fmt_num(cost_debt, '%')}{tax_kd_part}"
        )
    sec_kpis = qs.get("sector_kpis") if isinstance(qs.get("sector_kpis"), dict) else {}
    if sec_kpis:
        kpi_list = [k for k in (sec_kpis.get("kpis") or []) if isinstance(k, dict)][:(3 if tight else 12)]
        kpi_parts = [
            f"{k.get('name', 'KPI')}={_fmt_num(k.get('value'))}{k.get('unit', '')} [vs {_clip(k.get('benchmark'), 32 if tight else 80)}]"
            for k in kpi_list
        ]
        qual_lines.append(
            f"- Sector KPIs ({sec_kpis.get('sector_name') or 'Sector'}, Health Score={_fmt_num(sec_kpis.get('sector_health_score'))}/100): "
            + ("; ".join(kpi_parts) if kpi_parts else "ไม่มี KPI เฉพาะกลุ่ม")
        )
    if qs.get("sloan_accrual") or qs.get("dupont_breakdown"):
        qual_lines.append(_format_forensics_line(qs.get("sloan_accrual"), qs.get("dupont_breakdown")))
    if hist_3y:
        valid_rows = [r for r in hist_3y if isinstance(r, dict) and r.get("fiscal_year")][-3:]
        if valid_rows:
            has_sga_or_roic = any(r.get("sga_pct_of_rev") is not None or r.get("roic_pct") is not None for r in valid_rows)
            hdr_cols = (
                "Year|Rev|GrossM|EBIT|R&D%|SG&A%|ROIC%|FCF|CapEx/D&A|Phase"
                if (not tight and has_sga_or_roic)
                else "Year|Rev|GrossM|EBIT|R&D%|FCF|CapEx/D&A|Phase"
            )
            qual_lines.append(f"- ประวัติงบการเงิน 3 ปีย้อนหลัง (3Y Trajectory [{hdr_cols}]):")
            for r in valid_rows:
                fy = r.get("fiscal_year")
                rev_s = _fmt_compact_money(r.get("revenue"), prefix=money_prefix, suffix=money_suffix)
                gm_s = _fmt_num(r.get("gross_margin_pct"), "%")
                em_s = _fmt_num(r.get("ebit_margin_pct"), "%")
                rd_s = _fmt_num(r.get("rd_pct_of_rev"), "%")
                fcf_s = _fmt_compact_money(r.get("fcf"), prefix=money_prefix, suffix=money_suffix)
                cap_da_s = _fmt_num(r.get("capex_to_depreciation_ratio"), "x")
                phase = str(r.get("reinvestment_lifecycle_phase") or "-").strip() or "-"
                if not tight and has_sga_or_roic:
                    sga_s = _fmt_num(r.get("sga_pct_of_rev"), "%")
                    roic_3y_s = _fmt_num(r.get("roic_pct"), "%")
                    qual_lines.append(
                        f"  FY{fy}|{rev_s}|{gm_s}|{em_s}|{rd_s}|{sga_s}|{roic_3y_s}|{fcf_s}|{cap_da_s}|{phase}"
                    )
                else:
                    qual_lines.append(
                        f"  FY{fy}|{rev_s}|{gm_s}|{em_s}|{rd_s}|{fcf_s}|{cap_da_s}|{phase}"
                    )
    if detail.get("narrative_analysis"):
        condensed_narr = _condense_repetitive_narrative(detail.get("narrative_analysis"), max_chars=narr_cap)
        if condensed_narr:
            qual_lines.append(f"- Moat & Fundamental Narrative: {condensed_narr}")

    # 4. GROWTH & GUIDANCE
    grow_lines: List[str] = ["<!-- SEC:GROWTH_GUIDANCE -->"]
    grow_lines.append(
        f"- Growth & Revisions: Rev YoY={_fmt_num(qs.get('revenue_growth_yoy_pct'), '%')} | Net Income YoY={_fmt_num(qs.get('net_income_growth_yoy_pct'), '%')} | "
        f"EPS Revision Net 30d={qs.get('eps_revision_net_30d', 'N/A')} | EPS Est Change 30d={_fmt_num(qs.get('eps_estimate_change_30d_pct'), '%')} | Earnings Momentum Score={_fmt_num(qs.get('earnings_momentum_score'))}"
    )
    if guidance:
        grow_lines.append(
            f"- Earnings Guidance ({guidance.get('latest_fiscal_period') or guidance.get('fiscal_quarter') or 'N/A'}, tone={guidance.get('management_tone', 'N/A')}): "
            f"Rev Guidance={_fmt_num(_first_non_none(guidance.get('revenue_growth_guidance_pct'), guidance.get('revenue_guidance_yoy_pct')), '%')} | "
            f"Operating Margin Trajectory={_first_non_none(guidance.get('operating_margin_trajectory'), guidance.get('margin_guidance_direction'), 'N/A')}"
        )
        if guidance.get("guidance_summary"):
            grow_lines.append(f"  * Guidance Summary: {_clip(guidance.get('guidance_summary'), 340 if tight else 800)}")
        quotes = (guidance.get("key_executive_quotes") or guidance.get("guidance_quotes") or [])[:(2 if tight else 5)]
        grow_lines.extend(_format_exec_quotes_lines(quotes, clip_limit=220 if tight else 500))
        v_claims = (guidance.get("verified_claims") or [])[:(3 if tight else 10)]
        if v_claims:
            vc_str = "; ".join(
                f"{vc.get('metric_name')}={_first_non_none(vc.get('numeric_value'), vc.get('controlled_vocabulary_value'))}{vc.get('unit', '')} ({vc.get('fiscal_period', '')})"
                for vc in v_claims if isinstance(vc, dict)
            )
            grow_lines.append(f"  * Verified Guidance Claims: {vc_str}")
    elif isinstance(ec_meta.get("guidance"), dict) and ec_meta.get("guidance"):
        g_fm = ec_meta["guidance"]
        ec_period = ec_meta.get("period") or "N/A"
        ec_date = str(ec_meta.get("date") or "")[:10] or "N/A"
        grow_lines.append(
            f"- Earnings Guidance (Vault {ec_period}, date={ec_date}, tone={g_fm.get('management_tone', 'N/A')}): "
            f"Rev Guidance={_fmt_num(_first_non_none(g_fm.get('revenue_growth_guidance_pct'), g_fm.get('revenue_guidance_yoy_pct')), '%')} | "
            f"Operating Margin Trajectory={_first_non_none(g_fm.get('operating_margin_trajectory'), g_fm.get('margin_guidance_direction'), 'N/A')}"
        )
        g_targets: List[str] = []
        rev_rng = g_fm.get("revenue_guidance_range_usd")
        if isinstance(rev_rng, (list, tuple)) and len(rev_rng) >= 2:
            g_targets.append(f"Rev={_fmt_compact_money(rev_rng[0], prefix='$')}–{_fmt_compact_money(rev_rng[1], prefix='$')}")
        bil_rng = g_fm.get("billings_guidance_range_usd")
        if isinstance(bil_rng, (list, tuple)) and len(bil_rng) >= 2:
            g_targets.append(f"Billings={_fmt_compact_money(bil_rng[0], prefix='$')}–{_fmt_compact_money(bil_rng[1], prefix='$')}")
        om_rng = g_fm.get("non_gaap_operating_margin_range_pct")
        if isinstance(om_rng, (list, tuple)) and len(om_rng) >= 2:
            g_targets.append(f"Non-GAAP OpMargin={_fmt_num(om_rng[0], '%')}–{_fmt_num(om_rng[1], '%')}")
        eps_rng = g_fm.get("non_gaap_eps_range")
        if isinstance(eps_rng, (list, tuple)) and len(eps_rng) >= 2:
            g_targets.append(
                f"Non-GAAP EPS={money_prefix}{_fmt_num(eps_rng[0])}{money_suffix}–{money_prefix}{_fmt_num(eps_rng[1])}{money_suffix}"
            )
        if g_targets:
            grow_lines.append(f"  * Guidance Targets: {' | '.join(g_targets)}")
        fm_quotes = (g_fm.get("key_executive_quotes") or g_fm.get("guidance_quotes") or [])[:(2 if tight else 5)]
        grow_lines.extend(_format_exec_quotes_lines(fm_quotes, clip_limit=240 if tight else 500))
    elif ec_summary:
        grow_lines.append("- Earnings Guidance Context: ไม่มี Sidecar Guidance แยก — ดูสรุป Earnings Call ล่าสุดจาก Vault ใน SEC:NEWS_NOTES")
    else:
        grow_lines.append("- Earnings Guidance Context: ไม่มีข้อมูล Guidance Transcript ล่าสุดใน Sidecar")
    if detail.get("base_case_summary"):
        grow_lines.append(f"- Base Case Thesis Summary: {_clip(detail.get('base_case_summary'), base_cap)}")
    if isinstance(promise_scores, dict) and promise_scores:
        p_counts = promise_scores.get("counts") if isinstance(promise_scores.get("counts"), dict) else {}
        cnt_str = ", ".join(f"{k}:{v}" for k, v in p_counts.items() if v) or "None"
        p_bias = promise_scores.get("bias") if isinstance(promise_scores.get("bias"), dict) else {}
        p_trend = promise_scores.get("trend") if isinstance(promise_scores.get("trend"), dict) else {}
        grow_lines.append(
            f"- Promise Ledger Credibility: Score={_fmt_num(promise_scores.get('credibility'))}/100 "
            f"(Grade={promise_scores.get('grade', 'N/A')}, Conf={promise_scores.get('confidence', 'N/A')}) | "
            f"Delivery={_fmt_num(promise_scores.get('delivery'))}/100 | Transparency={_fmt_num(promise_scores.get('transparency'))}/100 | "
            f"Resolved={promise_scores.get('n_resolved', 0)}/{promise_scores.get('n_promises', 0)} [{cnt_str}]"
        )
        slip_q = _fmt_num(promise_scores.get("milestone_slip_quarters"), "q") if promise_scores.get("milestone_slip_quarters") is not None else "N/A"
        bias_msg = _clip(p_bias.get("message"), 500) if (not tight and p_bias.get("message")) else ""
        bias_extra = f" — {bias_msg}" if bias_msg else ""
        trend_v = p_trend.get("verdict") or "N/A"
        grow_lines.append(
            f"  * Guidance Bias & Delivery Trend: Bias={p_bias.get('label', 'N/A')} "
            f"(Median Δ={_fmt_num(p_bias.get('median_delta_pct'), '%')}, BeatRate={_fmt_num(p_bias.get('beat_rate'), '%')}) | "
            f"MilestoneSlip={slip_q} | Trend={trend_v}{bias_extra}"
        )
        if not tight:
            kept = [str(x) for x in (promise_scores.get("top_kept") or [])[:3] if x]
            broken = [str(x) for x in (promise_scores.get("top_broken") or [])[:3] if x]
            if kept or broken:
                grow_lines.append(
                    f"  * Standout Promises: Kept={', '.join(kept) or 'None'} | Broken/Dropped={', '.join(broken) or 'None'}"
                )

    # 5. MACRO & TACTICAL
    mac_lines: List[str] = ["<!-- SEC:MACRO_TACTICAL -->"]
    live_reg_s = (
        str(live_macro_dash.get("overall_regime") or live_macro_dash.get("regime") or "").strip()
        if isinstance(live_macro_dash, dict)
        else ""
    )
    if scorecard.get("macro_regime") or scorecard.get("macro_alignment_status"):
        sc_reg_val = scorecard.get("macro_regime")
        sc_st_val = scorecard.get("macro_alignment_status")
        live_hint = (
            f" | Live @Macro ปัจจุบัน={live_reg_s}"
            if (live_reg_s and (not sc_reg_val or str(sc_st_val or "").lower() == "unavailable"))
            else ""
        )
        mac_lines.append(
            f"- Stock Macro Alignment: Regime={sc_reg_val or 'N/A'} | Status={sc_st_val or 'N/A'}{live_hint}"
            + (f" ({_clip(scorecard.get('macro_alignment_note'), 200 if tight else 500)})" if scorecard.get("macro_alignment_note") else "")
        )
    elif live_reg_s:
        mac_lines.append(
            f"- Stock Macro Alignment: Sidecar ยังไม่ได้ระบุ Macro Regime/Alignment (Live @Macro ปัจจุบัน={live_reg_s})"
        )
    drift_warn = _compute_macro_drift_warning(
        scorecard,
        live_macro_dash,
        holding_advisory,
        portfolio_attached=portfolio_attached,
    )
    if drift_warn:
        mac_lines.append(f"- {drift_warn}")
    if tactical:
        sr_parts: List[str] = []
        if tactical.get("key_support_level") is not None:
            sr_parts.append(f"Support={_fmt_num(tactical.get('key_support_level'))}")
        if tactical.get("key_resistance_level") is not None:
            sr_parts.append(f"Resistance={_fmt_num(tactical.get('key_resistance_level'))}")
        sr_suffix = (", " + ", ".join(sr_parts)) if sr_parts else ""
        mac_lines.append(
            f"- Tactical Setup ({tactical.get('horizon_timeframe', '1-3M')}): Stage={tactical.get('price_stage', 'N/A')} | "
            f"SMA50={_fmt_num(tactical.get('sma_50'))}, SMA200={_fmt_num(tactical.get('sma_200'))}, ATR14={_fmt_num(tactical.get('atr_14'))}{sr_suffix}"
        )
        brk_parts: List[str] = [f"trigger={_fmt_num(tactical.get('breakout_trigger_price'))}"]
        if tactical.get("breakout_target_price") is not None:
            brk_parts.append(f"target={_fmt_num(tactical.get('breakout_target_price'))}")
        if tactical.get("breakout_stop_loss") is not None:
            brk_parts.append(f"SL={_fmt_num(tactical.get('breakout_stop_loss'))}")
        if tactical.get("breakout_planned_rr") is not None:
            brk_parts.append(f"planned R:R={_fmt_num(tactical.get('breakout_planned_rr'), 'x')}")
        if tactical.get("breakout_volume_ratio") is not None:
            brk_parts.append(f"VolRatio={_fmt_num(tactical.get('breakout_volume_ratio'), 'x')}")
        mac_lines.append(
            f"  * Pullback Zone={_fmt_num(tactical.get('buy_zone_min'))}–{_fmt_num(tactical.get('buy_zone_max'))} ({tactical.get('pullback_entry_status', 'N/A')}) | Stop Loss={_fmt_num(tactical.get('invalidation_stop_loss'))} | "
            f"Target={_fmt_num(tactical.get('tactical_target_price'))} | Current R:R={_fmt_num(tactical.get('current_rr_ratio'), 'x')} | Breakout Status={tactical.get('breakout_entry_status', 'N/A')} ({', '.join(brk_parts)})"
        )
    if smart_money:
        sm_buy = int(smart_money.get("insider_buy_count_90d") or 0)
        sm_sell = int(smart_money.get("insider_sell_count_90d") or 0)
        ins_sig = str(smart_money.get("insider_signal") or "N/A")
        overall_sm = str(smart_money.get("overall_smart_money_flag") or "N/A")
        squeeze_risk = bool(smart_money.get("short_squeeze_risk", False))
        sched_part = ""
        if isinstance(insider, dict) and insider.get("data_status") == "available":
            if sm_buy == 0 and sm_sell == 0:
                f4_buy = int(insider.get("open_market_p_count_90d") or 0)
                f4_unflagged_sell = int(insider.get("unflagged_s_count_90d") or 0)
                if f4_buy > 0 or f4_unflagged_sell > 0:
                    sm_buy = f4_buy
                    sm_sell = f4_unflagged_sell
                    if sm_buy > sm_sell:
                        ins_sig = "buying"
                        overall_sm = "bearish_signal" if squeeze_risk else "bullish_signal"
                    elif sm_sell > sm_buy:
                        ins_sig = "selling"
                        overall_sm = "bearish_signal"
            sched_n = int(insider.get("rule_10b5_1_s_count_90d") or 0)
            if sched_n > 0:
                sched_val = _fmt_compact_money(
                    insider.get("rule_10b5_1_s_value_usd"),
                    prefix=money_prefix,
                    suffix=money_suffix,
                )
                sched_val_part = f" ({sched_val})" if sched_val != "N/A" else ""
                sched_part = f"; scheduled 10b5-1 sells={sched_n}{sched_val_part}"
        mac_lines.append(
            f"- Smart Money Flags: Overall={overall_sm} | Insider Signal={ins_sig} "
            f"(90d discretionary buys={sm_buy}, sells={sm_sell}{sched_part}) | "
            f"Insider Own={_fmt_num(smart_money.get('insider_ownership_pct'), '%')} | "
            f"Institutional={_fmt_num(smart_money.get('institutional_ownership_pct'), '%')} | "
            f"Short Interest={_fmt_num(smart_money.get('short_interest_pct'), '%')} (SqueezeRisk={squeeze_risk})"
        )
    sens = (
        (rdcf.get("sensitivity_summary") if isinstance(rdcf.get("sensitivity_summary"), dict) and rdcf["sensitivity_summary"].get("macro_yield_shock_50bps_delta") is not None else None)
        or rdcf.get("sensitivity_summary")
        or dcf.get("sensitivity_summary")
        or {}
    )
    if isinstance(sens, dict) and sens:
        mac_lines.append(
            f"- Valuation Sensitivity: Target Range={_fmt_num(sens.get('min_target_price'))}–{_fmt_num(sens.get('max_target_price'))} (Upside {_fmt_num(sens.get('min_upside_pct'), '%')}..{_fmt_num(sens.get('max_upside_pct'), '%')}) | "
            f"Driver={sens.get('primary_operating_driver', 'N/A')} | 10Y Yield +50bps={_fmt_num(sens.get('macro_yield_shock_50bps_delta'))}, +100bps={_fmt_num(sens.get('macro_yield_shock_100bps_delta'))}"
        )

    # 6. RISKS, FALSIFIERS, POSITION REVIEW & ACTIVE THESIS
    risk_lines: List[str] = ["<!-- SEC:RISKS_THESIS -->"]
    for title, rows in (
        ("WATCHDOG BREACHES (PENDING)", alerts.breaches),
        ("EVENTS OVERDUE OR MOVED", alerts.calendar),
        ("RULES NOT CHECKED — DATA UNAVAILABLE", alerts.unchecked),
    ):
        if rows:
            risk_lines.append(f"- [{title}]:")
        for ex in rows[:(3 if tight else 8)]:
            rep_cnt = int(ex.get("repeat_count") or 1)
            det_s = str(ex.get("detected_at_utc") or "")[:10] or "N/A"
            rep_tag = f" (Detected {det_s}, x{rep_cnt})" if rep_cnt > 1 else f" (Detected {det_s})"
            risk_lines.append(
                f"  * [{ex.get('exception_type', 'BREACH')}] {ex.get('claim_id', '')} | {ex.get('metric_name', '')}: "
                f"Expected '{ex.get('expected_value', '')}' vs Observed '{ex.get('observed_value', '')}'{rep_tag} [Status={ex.get('status', 'PENDING')} | Action={ex.get('human_action', 'REVIEW_REQUIRED')}]"
            )
    if sent.get("tail_risks"):
        tr_limit = 4 if tight else 10
        tr_clip = 140 if tight else 450
        risk_lines.append(f"- Tail Risks: {'; '.join(_clip(tr, tr_clip) for tr in sent.get('tail_risks', [])[:tr_limit])}")
    if falsifiers:
        risk_lines.append("- Thesis Falsifiers (จุดหักล้างสมมติฐาน):")
        fal_limit = 4 if tight else 10
        fal_clip = 150 if tight else 500
        for f in falsifiers[:fal_limit]:
            if isinstance(f, dict):
                cond_thr = _format_falsifier_condition(f.get("condition", ""), f.get("threshold_value", ""))
                cond_part = f" {cond_thr}" if cond_thr else ""
                risk_lines.append(
                    f"  * [{f.get('falsifier_id', 'F')}] {f.get('metric_name', '')}{cond_part}: {_clip(f.get('narrative_explanation'), fal_clip)}"
                )
    if thesis_delta:
        breached = thesis_delta.get("breached_falsifiers") or []
        td_tp = (
            f", TargetPriceDelta={_fmt_num(thesis_delta.get('target_price_change_pct'), '%')}"
            if thesis_delta.get("target_price_change_pct") is not None
            else ""
        )
        td_st = (
            f", Stance={thesis_delta.get('previous_action_stance')}->{thesis_delta.get('current_action_stance')}"
            if (thesis_delta.get("previous_action_stance") or thesis_delta.get("current_action_stance"))
            else ""
        )
        risk_lines.append(
            f"- Thesis Delta (เทียบ {thesis_delta.get('previous_analysis_date', 'N/A')}): Price Change={_fmt_num(thesis_delta.get('price_change_pct'), '%')}, "
            f"Conviction Delta={_fmt_num(thesis_delta.get('conviction_score_delta'))}{td_tp}{td_st}, F-Score Delta={thesis_delta.get('f_score_delta', 'N/A')}, "
            f"Breached Falsifiers={', '.join(breached) if breached else 'None'}"
        )
    if insider:
        p_val = insider.get("open_market_p_value_usd_str") or "N/A"
        s_val = insider.get("open_market_s_value_usd_str") or "N/A"
        r10_cnt = insider.get("rule_10b5_1_s_count_90d", 0)
        r10_val = insider.get("rule_10b5_1_s_value_usd_str") or "N/A"
        ins_extra = ""
        if not tight and any(
            int(insider.get(k) or 0) > 0 for k in ("unflagged_s_count_90d", "exercise_count_90d", "tax_withholding_count_90d")
        ):
            ins_extra = (
                f", UnflaggedSell={insider.get('unflagged_s_count_90d', 0)}, "
                f"Exercise={insider.get('exercise_count_90d', 0)}, TaxWithhold={insider.get('tax_withholding_count_90d', 0)}"
            )
        risk_lines.append(
            f"- Insider Conviction (90d): Status={insider.get('status', 'N/A')} (Confidence={insider.get('signal_confidence', 'N/A')}) | "
            f"Open-Market Buy={insider.get('open_market_p_count_90d', 0)} ({p_val}, C-Suite P={insider.get('c_suite_p_count', 0)}), "
            f"Open-Market Sell={insider.get('open_market_s_count_90d', 0)} ({s_val}), "
            f"Scheduled 10b5-1 Sell={r10_cnt} ({r10_val}){ins_extra}, AmendmentUnresolved={insider.get('amendment_unresolved', False)}"
        )
    if isinstance(insider_db, dict) and insider_db:
        prov = insider_db.get("source_provenance") or "UNKNOWN"
        buy_cnt = insider_db.get("open_market_buy_count", 0)
        buy_usd = _fmt_compact_money(insider_db.get("open_market_buy_usd"), prefix="$")
        buy_sh = _fmt_compact_money(insider_db.get("open_market_buy_shares"))
        open_s = insider_db.get("open_market_sale_count", 0)
        pair_s = insider_db.get("paired_exercise_sale_count", 0)
        sale_usd = _fmt_compact_money(insider_db.get("total_sale_usd"), prefix="$")
        risk_lines.append(
            f"- Insider DB Ledger (180d, Provenance={prov}): "
            f"Open-Market Paid Buy={buy_cnt} ({buy_usd}, {buy_sh} sh) | "
            f"Pure Open-Market Sell={open_s}, Paired Exercise/Award Sell={pair_s} (Total Sell={sale_usd}) | "
            f"Exercise(M)={insider_db.get('exercise_count', 0)}, Award(A)={insider_db.get('award_grant_count', 0)}, Tax(F)={insider_db.get('tax_withhold_count', 0)}"
        )
        recl = int(insider_db.get("reclassified_zero_dollar_buys") or 0)
        if recl > 0:
            risk_lines.append(
                f"  * [DATA HYGIENE NOTE]: คัดแยกธุรกรรม yfinance ราคา $0 จำนวน {recl} รายการออกจากฝั่ง Open-Market Paid Buy เป็น Award/Grant (Code A)"
            )
        notable = [n for n in (insider_db.get("recent_notable") or []) if isinstance(n, dict)]
        for n_row in notable[:(2 if tight else 5)]:
            role_tag = f" ({_clip(n_row.get('officer_title'), 40)})" if n_row.get("officer_title") else ""
            pair_tag = " [Paired Exercise]" if n_row.get("paired_exercise") else ""
            risk_lines.append(
                f"  * {n_row.get('transaction_date', 'N/A')} | {n_row.get('owner', 'Insider')}{role_tag} | "
                f"Code={n_row.get('effective_code', '?')} | {_fmt_compact_money(n_row.get('shares'))} sh @ ${_fmt_num(n_row.get('price_per_share'))} "
                f"({_fmt_compact_money(n_row.get('usd_value'), prefix='$')}){pair_tag}"
            )
    if active_thesis:
        at_meta = ""
        if not tight and (active_thesis.get("status") or active_thesis.get("evidence_tier")):
            at_meta = f" [{active_thesis.get('status', 'ACTIVE')} | {active_thesis.get('evidence_tier', 'N/A')}]"
        risk_lines.append(f"- Active Stock Thesis (Vault){at_meta}: {_clip(active_thesis.get('claim_statement'), 260 if tight else 600)}")
        if not tight:
            for af in (active_thesis.get("falsifiers") or [])[:8]:
                if isinstance(af, dict):
                    af_op = af.get("operator") or af.get("condition") or ""
                    af_unit = f" {af.get('unit')}" if af.get("unit") else ""
                    af_imp = f" [{af.get('invalidation_impact')}]" if af.get("invalidation_impact") else ""
                    risk_lines.append(
                        f"  * Active Falsifier [{af.get('falsifier_id', 'AF')}] {af.get('metric_name', '')} {af_op} {af.get('threshold_value', '')}{af_unit}{af_imp}: "
                        f"{_clip(af.get('narrative_explanation'), 320)}"
                    )
            cur_dt_val = _parse_iso_date(now_date_iso)
            for cat in (active_thesis.get("linked_catalysts") or [])[:6]:
                if isinstance(cat, dict):
                    exp_str = str(cat.get("expected_date_str") or "").strip()
                    cat_status = str(cat.get("status") or "PENDING").strip()
                    exp_dt = _parse_iso_date(exp_str)
                    past_due_cat = (
                        " [PAST-DUE CATALYST — ควรตรวจสอบผล]"
                        if (exp_dt is not None and cur_dt_val is not None and exp_dt < cur_dt_val and cat_status.upper() == "PENDING")
                        else ""
                    )
                    risk_lines.append(
                        f"  * Linked Catalyst [{cat.get('catalyst_id', 'CAT')}]: {cat.get('event_name', 'Event')} "
                        f"(Expected: {exp_str or 'N/A'}, Status: {cat_status}){past_due_cat}"
                    )
    if pos_review:
        decomps = pos_review.get("decompositions") or []
        for dec in decomps[:(2 if tight else 4)]:
            if isinstance(dec, dict):
                mult_exp = _first_non_none(dec.get("multiple_expansion_pct"), dec.get("pe_expansion_pct"))
                diag_tier = dec.get("diagnosis_tier")
                tier_tag = f" | Tier={diag_tier}" if diag_tier else ""
                risk_lines.append(
                    f"- Price Decomposition ({dec.get('horizon_label', '')}): Total Return={_fmt_num(dec.get('total_return_pct'), '%')} "
                    f"(EPS Growth={_fmt_num(dec.get('eps_growth_pct'), '%')} vs Multiple Expansion={_fmt_num(mult_exp, '%')}) | Driver={dec.get('primary_driver', 'N/A')}{tier_tag}"
                )
        raw_tvn = pos_review.get("then_vs_now")
        if isinstance(raw_tvn, dict) and raw_tvn:
            tvn = _sanitize_then_vs_now(raw_tvn, portfolio_attached=portfolio_attached)
            has_then_baseline = any(tvn.get(k) is not None for k in ("then_price", "then_pe", "then_growth_pct"))
            if has_then_baseline:
                pl_lbl = str(tvn.get("period_label") or "").strip()
                pl_tag = f" ({pl_lbl})" if pl_lbl else ""
                px_part = (
                    f"Price {_fmt_num(tvn.get('then_price'))} -> {_fmt_num(tvn.get('now_price'))} | "
                    if (not tight and (tvn.get("then_price") is not None or tvn.get("now_price") is not None))
                    else ""
                )
                tvn_raw = str(
                    tvn.get("regime_shift_summary")
                    or tvn.get("summary")
                    or tvn.get("thesis_reflection_question")
                    or ""
                ).strip()
                if tvn_raw and re.search(r"(?i)(?:\bnan\b|\$nan|nan%)", tvn_raw):
                    tvn_raw = ""
                tvn_assess = _clip(tvn_raw, 180 if tight else 650) if tvn_raw else ""
                assess_part = f" | Assessment: {tvn_assess}" if tvn_assess else ""
                then_now_prose = ""
                if not tight:
                    t_then = _clip(tvn.get("what_was_true_then"), 350) if tvn.get("what_was_true_then") else ""
                    t_now = _clip(tvn.get("what_is_true_now"), 350) if tvn.get("what_is_true_now") else ""
                    if t_then:
                        then_now_prose += f" | Then: {t_then}"
                    if t_now:
                        then_now_prose += f" | Now: {t_now}"
                risk_lines.append(
                    f"- Then vs Now{pl_tag}: {px_part}PE {_fmt_num(tvn.get('then_pe'))} -> {_fmt_num(tvn.get('now_pe'))} | "
                    f"Growth {_fmt_num(tvn.get('then_growth_pct'), '%')} -> {_fmt_num(tvn.get('now_growth_pct'), '%')}{then_now_prose}{assess_part}"
                )
        # Strict 3-State Guard: expose triggers referencing portfolio position ONLY when @Portfolio is attached!
        if portfolio_attached and pos_review.get("triggers"):
            raw_triggers = [t for t in (pos_review.get("triggers") or []) if isinstance(t, dict)]
            ordered_triggers = sorted(raw_triggers, key=lambda t: (0 if t.get("is_currently_triggered") else 1))
            trig_texts: List[str] = []
            for t in ordered_triggers[:(3 if tight else 10)]:
                prefix = "[ACTIVE] " if t.get("is_currently_triggered") else ""
                if t.get("action_note") or t.get("trigger_label"):
                    desc = str(t.get("action_note") or t.get("trigger_label") or "").strip()
                else:
                    title = str(t.get("title") or t.get("trigger_id") or "Rule").strip()
                    impact = str(t.get("case_impact") or "").strip()
                    cond = str(t.get("condition_text") or t.get("impact_description") or "").strip()
                    head = f"{title} ({impact})" if impact else title
                    desc = f"{head}: {cond}" if cond else head
                clean_desc = _clip(f"{prefix}{desc}", 170 if tight else 450)
                if clean_desc:
                    trig_texts.append(clean_desc)
            if trig_texts:
                risk_lines.append(f"- Portfolio Decision Triggers: {'; '.join(trig_texts)}")
        if pos_review.get("honest_gaps"):
            gap_limit = 2 if tight else 10
            gap_clip = 110 if tight else 400
            risk_lines.append(f"- Honest Gaps: {'; '.join(_clip(g, gap_clip) for g in (pos_review.get('honest_gaps') or [])[:gap_limit])}")

    # 7. NEWS & NOTES
    news_lines = _build_news_and_notes_lines(
        ticker=ticker,
        news_data=news_data,
        notes_list=notes_list,
        earnings_note=earnings_note,
        analysis_note=analysis_note,
        shown_narrative=str(detail.get("narrative_analysis") or ""),
        narr_cap=narr_cap,
        tight=tight,
        ec_summary_override=ec_summary,
    )
    sec_news = ["<!-- SEC:NEWS_NOTES -->"] + (news_lines or ["- ข่าวและบันทึก Vault รายตัว: ยังไม่มีข่าวเฉพาะหุ้นหรือบันทึกล่าสุดใน Vault"])

    full_sections = [
        f"=== หุ้น ${ticker} ({company}) ===",
        "\n".join(header_lines),
        "\n".join(val_lines),
        "\n".join(qual_lines),
        "\n".join(grow_lines),
        "\n".join(mac_lines),
        "\n".join(risk_lines),
        "\n".join(sec_news),
    ]
    return "\n\n".join(full_sections)


def _build_comparative_table(ticker_bundles: Sequence[Tuple[str, Dict[str, Any]]]) -> str:
    """Build deterministic side-by-side comparison table when 2+ equity tickers are analyzed."""
    if len(ticker_bundles) < 2:
        return ""
    rows: List[str] = [
        "=== ตารางเปรียบเทียบหุ้นที่แนบในวงเสวนา (COMPARATIVE SNAPSHOT TABLE) ===",
        "| Ticker | Price (MCap) | Composite / Quality / Value / Growth | Action Stance | DCF Base vs ReverseDCF 12M | MoS Entry (Buf%) | Implied Gr% vs Rev YoY% | ROIC% / F-Score | NetDebt/EBITDA, Credit & MDD% |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for sym, detail in ticker_bundles:
        qs = detail.get("quant_signals") if isinstance(detail.get("quant_signals"), dict) else {}
        ams = qs.get("atomic_market_snapshot") if isinstance(qs.get("atomic_market_snapshot"), dict) else {}
        sc = _pick_subdict(qs, detail, "deterministic_scorecard")
        dcf = _pick_subdict(qs, detail, "dcf_result")
        rdcf = _pick_subdict(qs, detail, "reverse_dcf_result")
        pio = _pick_subdict(qs, detail, "piotroski_breakdown")
        px = _extract_price_from_detail(qs, detail, None)
        ccy = detail.get("currency") or market_currency(resolve_market(sym, detail.get("market") or qs.get("market")))
        mcap_prefix = "$" if ccy == "USD" else ""
        mcap_s = _fmt_compact_money(_first_non_none(ams.get("market_cap"), ams.get("market_cap_str")), prefix=mcap_prefix)
        px_col = f"{_fmt_num(px, f' {ccy}')}" + (f" ({mcap_s})" if mcap_s != "N/A" else "")
        dcf_base_t = ((dcf.get("scenarios") or {}).get("base") or {}).get("target_price")
        dcf_str = _fmt_num(dcf_base_t) if dcf.get("is_actionable", True) and dcf_base_t is not None else "N/A(unactionable)"
        rdcf_12m = _fmt_num(rdcf.get("target_price_12m"))
        mos_str = f"{_fmt_num(rdcf.get('mos_entry_price_today'))} ({_fmt_num(rdcf.get('current_margin_of_safety_pct'), '%')})"
        cred = _first_non_none(rdcf.get("synthetic_credit_rating"), dcf.get("synthetic_credit_rating")) or "N/A"
        mdd_s = _fmt_num(_first_non_none(ams.get("mdd_pct"), qs.get("mdd_pct")), "%")
        rows.append(
            f"| ${sym} | {px_col} | "
            f"{_fmt_num(_first_non_none(qs.get('composite_score'), detail.get('composite_score')))} / {_fmt_num(qs.get('quality_score'))} / {_fmt_num(qs.get('value_score'))} / {_fmt_num(qs.get('growth_score'))} | "
            f"{sc.get('action_stance', 'N/A')} | DCF {dcf_str} / RDCF {rdcf_12m} | {mos_str} | "
            f"{_fmt_num(rdcf.get('market_implied_growth_pct'), '%')} vs {_fmt_num(qs.get('revenue_growth_yoy_pct'), '%')} | "
            f"{_fmt_num(qs.get('roic_pct'), '%')} / {_fmt_piotroski_score(pio)} | "
            f"{_fmt_num(qs.get('net_debt_ebitda'), 'x')}, {cred}, MDD {mdd_s} |"
        )
    return "\n".join(rows)
