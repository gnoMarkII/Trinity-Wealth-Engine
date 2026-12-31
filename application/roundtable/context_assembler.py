"""Deterministic Context Assembler for Trinity Guru Roundtable.

Architecture Layer: application/roundtable/ (depends ONLY on core/, schemas/, ports).
Implements:
- Unanalyzed Ticker Prerequisite Guard (`missing_prerequisite_tickers`)
- Deterministic Instrument Identity Anchor (`InstrumentIdentityAnchor`) with full nested schema fallbacks
- 3-State Portfolio Guard (`NOT_ATTACHED_DO_NOT_ASSUME` vs `ATTACHED_FLAT_BOOK` vs `ATTACHED_HELD`)
  plus curated Portfolio Overview, Concentration Diagnostics & Bucket Room
- Explicit `report_or_absent` markers for unattached Context Cards
- Curated, role-sectioned Briefs (`<!-- SEC:... -->`) for `$Equity` (single & multi-ticker),
  `@Macro`, `@Digest`, full 8-section `@Essence` + Financial Context, and Ticker News/Vault Notes
- Closed-loop settlement scorecard evaluation via Python Decimal
- Deterministic `packet_fingerprint_sha256` for Drift Detection
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from application.roundtable.context_equity import (
    _analysis_price,
    _build_comparative_table,
    _build_curated_equity_brief,
    _collect_ticker_extra_flags,
    _compact_equity_data,
    _extract_numeric_facts_and_flags,
    _extract_secondary_numeric_facts,
)
from application.roundtable.context_format import (
    _clip,
    _first_non_none,
    _safe_str_dec,
)
from application.roundtable.context_macro import (
    _extract_macro_numeric_facts,
    _format_macro_brief,
)
from application.roundtable.context_portfolio import (
    _build_portfolio_guard,
    _deduplicate_pending_exceptions,
    _normalize_symbol_key,
)
from application.roundtable.ports import (
    ContextDataProvidersPort,
    RoundtableSessionRepoPort,
    SettlementPricePort,
)
from core.portfolio.security_identity import resolve_market
from core.roundtable.models import (
    FrozenContextPacket,
    InstrumentIdentityAnchor,
    PastRoundtableScorecard,
    match_prioritized_speakers,
    normalize_debate_depth,
    normalize_debate_intensity,
)
from core.roundtable.settlement import compute_settlement_scorecard, default_benchmark_for_ticker
from schemas.analysis_fields import fields_of_detail

_DOLLAR_TICKER_RE = re.compile(r"\$([A-Za-z0-9]{1,10}(?:\.[A-Za-z]{1,4})?)")


def extract_context_tags(
    context_refs: Sequence[str], agenda_prompt: str = ""
) -> Tuple[Tuple[str, ...], List[str], Dict[str, bool]]:
    """Normalize context refs and extract referenced tickers & @card flags."""
    normalized_refs: List[str] = []
    seen_lower: set[str] = set()
    tickers: List[str] = []
    cards = {
        "portfolio": False,
        "macro": False,
        "digest": False,
        "essence": False,
    }

    def _add_ref(raw: str) -> None:
        clean = raw.strip()
        if not clean:
            return
        low = clean.lower()
        if low in ("@portfolio", "@macro", "@digest", "@essence"):
            key = low[1:]
            cards[key] = True
            canon = f"@{key.capitalize()}"
            if low not in seen_lower:
                seen_lower.add(low)
                normalized_refs.append(canon)
        elif clean.startswith("$") and len(clean) > 1:
            sym = clean[1:].strip().upper()
            if sym and f"${sym.lower()}" not in seen_lower:
                seen_lower.add(f"${sym.lower()}")
                normalized_refs.append(f"${sym}")
                tickers.append(sym)
        elif re.match(r"^[A-Za-z0-9]{1,10}(?:\.[A-Za-z]{1,4})?$", clean):
            sym = clean.upper()
            if f"${sym.lower()}" not in seen_lower:
                seen_lower.add(f"${sym.lower()}")
                normalized_refs.append(f"${sym}")
                tickers.append(sym)

    for r in context_refs:
        _add_ref(r)

    for match in _DOLLAR_TICKER_RE.finditer(agenda_prompt or ""):
        _add_ref(f"${match.group(1)}")

    return tuple(normalized_refs), tickers, cards


def report_or_absent(card_name: str, is_attached: bool, content_text: str) -> str:
    """Anti-hallucination guard marking unattached context cards explicitly absent."""
    if not is_attached:
        return f"[ABSENT: การ์ด {card_name} ไม่ได้ถูกแนบในห้องประชุมนี้ — ห้ามเดาหรือสมมติข้อมูลในส่วนนี้ขึ้นเอง]"
    stripped = (content_text or "").strip()
    if not stripped:
        return f"[UNAVAILABLE: แนบการ์ด {card_name} แล้ว แต่ยังไม่มีข้อมูลในระบบขณะนี้]"
    return stripped


def _format_digest_brief(digest: Optional[Dict[str, Any]], tickers: Sequence[str] = (), *, detailed: bool = True) -> str:
    """Curate Daily Digest payload including transmission_chain, news items & YouTube highlights."""
    if not digest or not isinstance(digest, dict):
        return ""
    if not any(k in digest for k in ("market_mood", "transmission_chain", "items", "youtube_highlights", "market_mood_summary")):
        return json.dumps(digest, ensure_ascii=False, indent=2, default=str)

    lines: List[str] = [
        f"- Digest Date: {digest.get('date', 'N/A')} ({digest.get('period', '')}) | Generated At: {str(digest.get('generated_at', 'N/A'))[:19]}",
        f"- Market Mood: {digest.get('market_mood', 'N/A')} — {_clip(digest.get('market_mood_summary', ''), 700 if detailed else 320)}",
        f"- Transmission Chain: {digest.get('transmission_chain') or digest.get('macro_transmission') or 'N/A'}",
    ]
    if digest.get("top_portfolio_focus"):
        lines.append(f"- Top Portfolio Focus: {_clip(digest.get('top_portfolio_focus'), 600 if detailed else 280)}")

    items = list(digest.get("items") or [])
    if items:
        ticker_set = {t.upper() for t in tickers}

        def _score_item(it: Dict[str, Any]) -> Tuple[int, int]:
            blob = f"{it.get('thai_headline', '')} {it.get('what_happened', '')} {it.get('why_it_matters', '')}".upper()
            hit = 1 if any(sym in blob for sym in ticker_set) else 0
            return (-hit, int(it.get("age_hours") or 0))

        items.sort(key=_score_item)
        lines.append("- ข่าวเด่นประจำวัน:")
        for it in items[:(16 if detailed else 8)]:
            if isinstance(it, dict):
                hl = _clip(it.get("thai_headline") or it.get("title", ""), 240 if detailed else 120)
                wh = _clip(it.get("what_happened") or it.get("summary", ""), 450 if detailed else 170)
                why = _clip(it.get("why_it_matters", ""), 400 if detailed else 160)
                meta_part = ""
                cor_part = ""
                if detailed:
                    sig = str(it.get("thesis_signal") or "").strip()
                    aff = ", ".join(str(x) for x in (it.get("affected_tickers") or [])[:6] if x)
                    if sig and aff:
                        meta_part = f" ({sig}, Tickers: {aff})"
                    elif sig:
                        meta_part = f" ({sig})"
                    elif aff:
                        meta_part = f" (Tickers: {aff})"
                    if it.get("youtube_corroboration"):
                        cor_part = f" [YT Corroboration: {_clip(it.get('youtube_corroboration'), 200)}]"
                lines.append(
                    f"  * {hl} [{it.get('freshness_label', 'N/A')}]{meta_part}: {wh}"
                    + (f" -> กระทบพอร์ต: {why}" if why else "")
                    + cor_part
                )

    yts = list(digest.get("youtube_highlights") or [])
    if yts:
        lines.append("- YouTube & Analyst Takeaways:")
        for yh in yts[:(10 if detailed else 5)]:
            if isinstance(yh, dict):
                title = _clip(yh.get("thai_title") or yh.get("title", ""), 200 if detailed else 100)
                ch = yh.get("channel") or "Channel"
                tks = ", ".join(str(x) for x in (yh.get("mentioned_tickers") or [])[:(8 if detailed else 5)])
                tak = "; ".join(
                    _clip(k, 260 if detailed else 110)
                    for k in (yh.get("key_takeaways") or [])[:(6 if detailed else 2)]
                )
                align = yh.get("alignment_with_news") or ""
                align_note = (
                    f" ({_clip(yh.get('alignment_note'), 200)})"
                    if (detailed and yh.get("alignment_note"))
                    else ""
                )
                lines.append(
                    f"  * [{ch}] {title}"
                    + (f" (Tickers: {tks})" if tks else "")
                    + (f" [{align}{align_note}]" if (align or align_note) else "")
                    + (f": {tak}" if tak else "")
                )

    return "\n".join(lines)


def _format_essence_brief(
    *,
    axis_raw: Dict[str, Any],
    sections: Dict[str, Any],
    role_models: Tuple[str, ...],
    axis_hash: str,
    financial_context: Optional[Dict[str, Any]] = None,
    bucket_policy: Optional[List[Dict[str, Any]]] = None,
    investor_essence: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], str]:
    """Extract all 8 Investment Axis sections + Investor Essence + Financial Context & format crisp prompt brief."""
    alloc_rows = axis_raw.get("allocation_rows") or sections.get("allocation_rows") or []
    alloc_basis = axis_raw.get("allocation_basis") or sections.get("allocation_basis")

    axis_summary: Dict[str, Any] = {
        "has_confirmed_axis": bool(axis_raw),
        "basic_policy": sections.get("basic_policy"),
        "investment_horizon": sections.get("investment_horizon"),
        "risk_limits": sections.get("risk_limits"),
        "invest_targets": sections.get("invest_targets") or [],
        "exclude_targets": sections.get("exclude_targets") or [],
        "primary_methods": sections.get("primary_methods") or [],
        "secondary_methods": sections.get("secondary_methods") or [],
        "allocation_basis": alloc_basis,
        "allocation_rows": alloc_rows,
        "rebalance_frequency": sections.get("rebalance_frequency"),
        "non_actions": sections.get("non_actions") or [],
        "role_models": list(role_models),
        "financial_context": financial_context or {},
        "investor_essence": investor_essence or {},
        "content_hash": axis_hash,
    }

    if not axis_raw and not financial_context and not investor_essence:
        return axis_summary, ""

    lines: List[str] = []
    if isinstance(investor_essence, dict) and investor_essence:
        stmt = str(investor_essence.get("statement") or "").strip()
        conf_at = str(investor_essence.get("confirmed_at_iso") or "")[:10]
        if stmt:
            conf_tag = f" (ยืนยัน {conf_at})" if conf_at else ""
            lines.append(f"0. แก่นแท้การลงทุนที่ยืนยันแล้ว (Confirmed Investor Essence{conf_tag}): {_clip(stmt, 1000)}")
        claims = [c for c in (investor_essence.get("accepted_claims") or []) if isinstance(c, dict) and c.get("text")]
        if claims:
            shown_claims = claims[:10]
            claim_tags = [
                (str(c.get("fit_rating") or ""), str(c.get("source_kind") or ""))
                for c in shown_claims
            ]
            uniform_tag = (
                len(shown_claims) >= 3
                and len(set(claim_tags)) == 1
                and (claim_tags[0][0] or claim_tags[0][1])
            )
            if uniform_tag:
                u_fit, u_skind = claim_tags[0]
                claim_strs = [_clip(c.get("text"), 180) for c in shown_claims]
                lines.append(f"   * หลักยึดหลักที่ยอมรับ (Accepted Claims [{u_fit}/{u_skind}]): " + " | ".join(claim_strs))
            else:
                claim_strs = []
                for c, (fit, skind) in zip(shown_claims, claim_tags):
                    tag = f" [{fit}/{skind}]" if (fit or skind) else ""
                    claim_strs.append(f"{_clip(c.get('text'), 180)}{tag}")
                lines.append("   * หลักยึดหลักที่ยอมรับ (Accepted Claims): " + " | ".join(claim_strs))
    if axis_raw:
        if sections.get("basic_policy"):
            lines.append(f"1. นโยบายพื้นฐาน: {_clip(sections.get('basic_policy'), 1200)}")
        rl = sections.get("risk_limits")
        if isinstance(rl, dict) and rl:
            _rl_alias = {
                "mdd_max_annual": "mdd",
                "mdd_percent": "mdd",
                "max_loss_per_trade": "max_loss_per_trade",
                "max_loss_per_trade_percent": "max_loss_per_trade",
            }
            seen_rl: Dict[str, str] = {}
            rl_parts = []
            for rk, rv in rl.items():
                if isinstance(rv, dict):
                    raw_val = f"{rv.get('value')}{rv.get('unit', '')}"
                else:
                    raw_val = str(rv)
                norm_val = re.sub(r"\s*percent\b", "%", raw_val.strip(), flags=re.IGNORECASE)
                canon_k = _rl_alias.get(str(rk or "").strip().lower(), str(rk or "").strip().lower())
                if canon_k in seen_rl and seen_rl[canon_k] == norm_val:
                    continue
                seen_rl.setdefault(canon_k, norm_val)
                rl_parts.append(f"{rk}={norm_val}")
            lines.append(f"2. กรอบความเสี่ยง (Risk Limits): {', '.join(rl_parts)}")
        elif rl:
            lines.append(f"2. กรอบความเสี่ยง (Risk Limits): {rl}")
        inv_t = sections.get("invest_targets") or []
        exc_t = sections.get("exclude_targets") or []
        if inv_t or exc_t:
            lines.append(f"3. เป้าหมายที่ลงทุน: {', '.join(str(x) for x in inv_t) or 'N/A'} | สิ่งที่ห้ามลงทุน (Exclude): {', '.join(str(x) for x in exc_t) or 'ไม่มี'}")
        pm = sections.get("primary_methods") or []
        sm = sections.get("secondary_methods") or []
        if pm or sm:
            lines.append(f"4. วิธีการลงทุนหลัก: {', '.join(str(x) for x in pm) or 'N/A'} | วิธีเสริม: {', '.join(str(x) for x in sm) or 'ไม่มี'}")
        if sections.get("investment_horizon"):
            lines.append(f"5. กรอบเวลาการลงทุน: {sections.get('investment_horizon')}")
        if alloc_rows or sections.get("rebalance_frequency"):
            row_txt = ", ".join(
                f"{r.get('category_name', r.get('allocation_id', ''))}={r.get('target_percent')}%"
                for r in alloc_rows if isinstance(r, dict)
            )
            lines.append(
                f"6. แผนจัดสรรสินทรัพย์ ({alloc_basis or 'N/A'} | Rebalance: {sections.get('rebalance_frequency', 'N/A')}): {row_txt or 'ตามแผนพอร์ต'}"
            )
        lines.append(f"7. นักลงทุนต้นแบบ (Role Models): {', '.join(role_models) if role_models else 'ไม่ระบุบุคคล'}")
        nas = sections.get("non_actions") or []
        if nas:
            lines.append(f"8. กฎเหล็กสิ่งที่จะไม่ทำ (Non-Actions): {'; '.join(str(x) for x in nas)}")

    if isinstance(financial_context, dict) and financial_context:
        fc_parts: List[str] = []
        if financial_context.get("horizon_years"):
            fc_parts.append(f"Horizon={financial_context.get('horizon_years')} ปี")
        if financial_context.get("target_use_amount"):
            range_note = f", range={financial_context.get('target_use_range')}" if financial_context.get("target_use_range") else ""
            fc_parts.append(f"Target={financial_context.get('target_use_amount')} THB ({financial_context.get('target_use_timeline') or 'N/A'}{range_note})")
        elif financial_context.get("target_use_range"):
            fc_parts.append(f"Target Range={financial_context.get('target_use_range')} ({financial_context.get('target_use_timeline') or 'N/A'})")
        if financial_context.get("emergency_reserves_months") is not None:
            fc_parts.append(f"EmergencyReserve={financial_context.get('emergency_reserves_months')} เดือน ({financial_context.get('emergency_reserves_amount') or 'N/A'} THB)")
        if financial_context.get("reserves_outside_portfolio") is not None:
            fc_parts.append(f"OutsideReserves={financial_context.get('reserves_outside_portfolio')} THB")
        if financial_context.get("obligations_monthly") is not None:
            fc_parts.append(f"Obligations/mo={financial_context.get('obligations_monthly')} THB")
        if financial_context.get("obligations_description"):
            fc_parts.append(f"ObligationsNote={_clip(financial_context.get('obligations_description'), 350)}")
        if financial_context.get("essential_monthly_expense") is not None:
            fc_parts.append(f"EssentialExpense/mo={financial_context.get('essential_monthly_expense')} THB")
        if financial_context.get("monthly_investable_contribution") is not None:
            fc_parts.append(f"Investable/mo={financial_context.get('monthly_investable_contribution')} THB")
        if financial_context.get("withdrawal_frequency"):
            w_amt = f" ({financial_context.get('withdrawal_amount')} THB)" if financial_context.get("withdrawal_amount") is not None else ""
            fc_parts.append(f"Withdrawal={_clip(financial_context.get('withdrawal_frequency'), 250)}{w_amt}")
        elif financial_context.get("withdrawal_amount") is not None:
            fc_parts.append(f"WithdrawalAmt={financial_context.get('withdrawal_amount')} THB")
        if financial_context.get("experience_description"):
            fc_parts.append(f"Experience={_clip(financial_context.get('experience_description'), 350)}")
        if financial_context.get("unknown_fields"):
            fc_parts.append(f"UnknownFields={', '.join(financial_context.get('unknown_fields'))}")
        if fc_parts:
            lines.append(f"9. บริบททางการเงินจริง (Financial Context): {' | '.join(fc_parts)}")

    if bucket_policy:
        bp_str = ", ".join(
            f"{b.get('name', b.get('id', ''))}={_first_non_none(b.get('target_pct'), b.get('target_percent'))}%"
            for b in bucket_policy if isinstance(b, dict)
        )
        if bp_str:
            lines.append(f"10. นโยบายถังเงินที่ยืนยันแล้ว (Bucket Policy): {bp_str}")

    return axis_summary, "\n".join(lines)


def compute_packet_fingerprint(
    *,
    normalized_refs: Sequence[str],
    primary_ticker: Optional[str],
    equity_data: Dict[str, Any],
    macro_text: str,
    digest_text: str,
    portfolio_state_hash: str,
    axis_hash: str,
    essence_text: str = "",
    all_equity_stamps: Optional[Sequence[str]] = None,
    watchlist_stamp: str = "",
    extra_stamps: Optional[Dict[str, str]] = None,
) -> str:
    stamps = list(all_equity_stamps) if all_equity_stamps else [
        str(
            (equity_data or {}).get("evaluated_at")
            or (equity_data or {}).get("as_of_date")
            or (equity_data or {}).get("composite_score")
            or ""
        )
    ]
    payload: Dict[str, Any] = {
        "refs": list(normalized_refs),
        "primary_ticker": primary_ticker,
        "equity_stamp": stamps[0] if len(stamps) == 1 else stamps,
        "macro_sha": hashlib.sha256((macro_text or "").encode("utf-8")).hexdigest()[:12],
        "digest_sha": hashlib.sha256((digest_text or "").encode("utf-8")).hexdigest()[:12],
        "essence_sha": hashlib.sha256((essence_text or "").encode("utf-8")).hexdigest()[:12],
        "portfolio_hash": portfolio_state_hash,
        "axis_hash": axis_hash,
    }
    if watchlist_stamp:
        payload["watchlist_stamp"] = watchlist_stamp
    if extra_stamps:
        payload["extra_stamps"] = extra_stamps
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


@dataclass
class _LoadedTickers:
    """What the providers know about each stock of the session."""

    news: Dict[str, Optional[Dict[str, Any]]] = field(default_factory=dict)
    notes: Dict[str, Optional[Dict[str, Any]]] = field(default_factory=dict)
    earnings_note: Dict[str, Optional[Dict[str, Any]]] = field(default_factory=dict)
    analysis_note: Dict[str, Optional[Dict[str, Any]]] = field(default_factory=dict)
    exceptions: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    promises: Dict[str, Optional[Dict[str, Any]]] = field(default_factory=dict)
    analysts: Dict[str, Optional[Dict[str, Any]]] = field(default_factory=dict)
    insiders: Dict[str, Optional[Dict[str, Any]]] = field(default_factory=dict)
    missing: List[str] = field(default_factory=list)
    bundles: List[Tuple[str, Dict[str, Any]]] = field(default_factory=list)
    stamps: List[str] = field(default_factory=list)


def _find_watchlist(
    portfolio_id: str, cards: Dict[str, bool], tickers: Sequence[str],
    watchlist_reader: Optional[Callable[[str], Any]], loaded: _LoadedTickers,
    portfolio_state: Optional[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Dict[str, Any]], str]:
    raw_watchlist: List[Dict[str, Any]] = []
    if cards["portfolio"] and isinstance(portfolio_state, dict) and isinstance(portfolio_state.get("watchlist_items"), list):
        raw_watchlist = [w for w in portfolio_state["watchlist_items"] if isinstance(w, dict)]
    elif (cards["portfolio"] or bool(tickers)) and callable(watchlist_reader):
        raw_watchlist = [w for w in (watchlist_reader(portfolio_id) or []) if isinstance(w, dict)]
        if cards["portfolio"] and isinstance(portfolio_state, dict) and raw_watchlist and "watchlist_items" not in portfolio_state:
            portfolio_state = {**portfolio_state, "watchlist_items": raw_watchlist}

    watchlist_by_symbol: Dict[str, Dict[str, Any]] = {}
    for wl in raw_watchlist:
        w_sym = str(wl.get("symbol") or "").strip().upper()
        if w_sym:
            watchlist_by_symbol[w_sym] = wl
            base_k = _normalize_symbol_key(w_sym)
            if base_k and base_k not in watchlist_by_symbol:
                watchlist_by_symbol[base_k] = wl

    matched_watchlist_items: List[Dict[str, Any]] = []
    for sym, _ in loaded.bundles:
        wl_m = watchlist_by_symbol.get(sym.upper()) or watchlist_by_symbol.get(_normalize_symbol_key(sym))
        if wl_m:
            matched_watchlist_items.append(wl_m)
    watchlist_stamp = ""
    if matched_watchlist_items:
        watchlist_stamp = hashlib.sha256(
            json.dumps(
                [
                    (
                        str(w.get("symbol", "")).upper(),
                        str(w.get("target_price", "")),
                        str(w.get("target_currency", "")),
                        str(w.get("target_price_basis", "")),
                        str(w.get("suggested_bucket_id", "")),
                        str(w.get("notes", "")),
                    )
                    for w in matched_watchlist_items
                ],
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()[:12]
    return portfolio_state, watchlist_by_symbol, watchlist_stamp


def _advice_by_symbol(
    cards: Dict[str, bool], advisory_summary: Optional[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    holding_advisory_by_sym: Dict[str, Dict[str, Any]] = {}
    if cards["portfolio"] and isinstance(advisory_summary, dict):
        for ha in advisory_summary.get("holdings_advisory") or []:
            if isinstance(ha, dict) and ha.get("symbol"):
                h_sym = str(ha["symbol"]).strip().upper()
                holding_advisory_by_sym[h_sym] = ha
                hk = _normalize_symbol_key(h_sym)
                if hk and hk not in holding_advisory_by_sym:
                    holding_advisory_by_sym[hk] = ha
    return holding_advisory_by_sym


def _write_equity_text(
    now_iso: str, cards: Dict[str, bool], tickers: Sequence[str], loaded: _LoadedTickers,
    watchlist_by_symbol: Dict[str, Dict[str, Any]], holding_advisory_by_sym: Dict[str, Dict[str, Any]],
    dash: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, List[str]], str]:
    equity_sections: List[str] = []
    if len(loaded.bundles) > 1:
        comp_tbl = _build_comparative_table(loaded.bundles)
        if comp_tbl:
            equity_sections.append(comp_tbl)
    per_ticker_budget = 18000 if len(loaded.bundles) <= 1 else (6200 if len(loaded.bundles) == 2 else 4400)
    ticker_extra_flags_map: Dict[str, List[str]] = {}
    for sym, combined in loaded.bundles:
        wl_entry = watchlist_by_symbol.get(sym.upper()) or watchlist_by_symbol.get(_normalize_symbol_key(sym))
        dedup_exc = loaded.exceptions.get(sym, [])
        age_days, extra_flags = _collect_ticker_extra_flags(combined, dedup_exc, now_iso)
        ticker_extra_flags_map[sym] = extra_flags
        h_adv = (
            holding_advisory_by_sym.get(sym.upper()) or holding_advisory_by_sym.get(_normalize_symbol_key(sym))
            if cards["portfolio"]
            else None
        )
        equity_sections.append(
            _build_curated_equity_brief(
                sym,
                combined,
                portfolio_attached=cards["portfolio"],
                news_data=loaded.news.get(sym),
                notes_list=loaded.notes.get(sym),
                earnings_note=loaded.earnings_note.get(sym),
                analysis_note=loaded.analysis_note.get(sym),
                watchlist_item=wl_entry,
                char_budget=per_ticker_budget,
                thesis_exceptions=dedup_exc,
                promise_scores=loaded.promises.get(sym),
                analyst_context=loaded.analysts.get(sym),
                insider_db=loaded.insiders.get(sym),
                sidecar_age_days=age_days,
                live_macro_dash=dash,
                holding_advisory=h_adv,
                now_date_iso=now_iso[:10],
                extra_dq_flags=extra_flags,
            )
        )
    equity_text = (
        "\n\n".join(equity_sections)
        if equity_sections
        else report_or_absent("$Equity", bool(tickers), "")
    )
    return ticker_extra_flags_map, equity_text


def _collect_facts(
    cards: Dict[str, bool], primary_ticker: Optional[str], loaded: _LoadedTickers,
    raw_primary_bundle: Dict[str, Any], anchor_map: Dict[str, InstrumentIdentityAnchor],
    anchor: Optional[InstrumentIdentityAnchor], portfolio_guard: Any, dash: Optional[Dict[str, Any]],
    live_macro: Optional[Dict[str, Any]], ticker_extra_flags_map: Dict[str, List[str]],
) -> Tuple[Tuple[str, ...], Tuple[str, ...], Dict[str, Tuple[str, ...]], Any]:
    """The figures and the warnings about the data, kept apart by stock."""
    facts_list: List[str] = []
    primary_facts, base_dq_flags, action_stance = _extract_numeric_facts_and_flags(
        raw_primary_bundle, anchor, portfolio_guard
    )
    facts_list.extend(primary_facts)
    if loaded.bundles:
        prim_sym = loaded.bundles[0][0]
        prim_promise = loaded.promises.get(prim_sym)
        if isinstance(prim_promise, dict):
            if prim_promise.get("credibility") is not None:
                facts_list.append(f"promise_credibility_score={prim_promise.get('credibility')}")
            if prim_promise.get("grade"):
                facts_list.append(f"promise_grade={prim_promise.get('grade')}")
        prim_ac = loaded.analysts.get(prim_sym)
        if isinstance(prim_ac, dict) and prim_ac.get("target_mean") is not None:
            facts_list.append(f"analyst_cache_target_mean={prim_ac.get('target_mean')}")
        prim_ins = loaded.insiders.get(prim_sym)
        if isinstance(prim_ins, dict):
            facts_list.append(f"insider_db_180d_open_buy_count={prim_ins.get('open_market_buy_count', 0)}")
            facts_list.append(f"insider_db_180d_open_sale_count={prim_ins.get('open_market_sale_count', 0)}")
            facts_list.append(f"insider_db_180d_paired_sale_count={prim_ins.get('paired_exercise_sale_count', 0)}")

    prim_extra = ticker_extra_flags_map.get(primary_ticker or (loaded.bundles[0][0] if loaded.bundles else ""), [])
    dq_flags = tuple(dict.fromkeys(list(base_dq_flags) + list(prim_extra)))

    ticker_dq_flags: Dict[str, Tuple[str, ...]] = {}
    for idx, (sym, bdl) in enumerate(loaded.bundles):
        sym_anc = anchor_map.get(sym)
        sym_extra = ticker_extra_flags_map.get(sym, [])
        if idx == 0 and sym == (primary_ticker or sym):
            sym_flags = dq_flags
        else:
            _, raw_sym_flags, _ = _extract_numeric_facts_and_flags(bdl, sym_anc, portfolio_guard)
            sym_flags = tuple(dict.fromkeys(list(raw_sym_flags) + list(sym_extra)))
            facts_list.extend(_extract_secondary_numeric_facts(sym, bdl, sym_anc))
        if sym_flags:
            ticker_dq_flags[sym.upper()] = sym_flags
    if cards["macro"] and (isinstance(dash, dict) or isinstance(live_macro, dict)):
        facts_list.extend(_extract_macro_numeric_facts(dash, live_observables=live_macro))
    facts = tuple(facts_list)
    return facts, dq_flags, ticker_dq_flags, action_stance


def _extra_stamps(loaded: _LoadedTickers, investor_essence: Optional[Dict[str, Any]]) -> Dict[str, str]:
    extra_stamps: Dict[str, str] = {}
    if any(loaded.exceptions.values()):
        extra_stamps["exceptions"] = hashlib.sha256(
            json.dumps(loaded.exceptions, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:12]
    if any(v is not None for v in loaded.promises.values()):
        extra_stamps["promises"] = hashlib.sha256(
            json.dumps(loaded.promises, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:12]
    if any(v is not None for v in loaded.analysts.values()):
        extra_stamps["analyst"] = hashlib.sha256(
            json.dumps(loaded.analysts, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:12]
    if any(v is not None for v in loaded.insiders.values()):
        extra_stamps["insider_db"] = hashlib.sha256(
            json.dumps(loaded.insiders, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:12]
    if isinstance(investor_essence, dict) and investor_essence:
        extra_stamps["investor_essence"] = str(
            investor_essence.get("content_hash")
            or hashlib.sha256(json.dumps(investor_essence, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]
        )
    return extra_stamps


class RoundtableContextAssembler:
    """Assembles an immutable FrozenContextPacket from attached cards and domain services."""

    def __init__(
        self,
        *,
        providers: ContextDataProvidersPort,
        repo: Optional[RoundtableSessionRepoPort] = None,
        settlement_prices: Optional[SettlementPricePort] = None,
    ) -> None:
        self._providers = providers
        self._repo = repo
        self._settlement_prices = settlement_prices

    def _build_anchor(self, ticker: str, raw_bundle: Dict[str, Any]) -> InstrumentIdentityAnchor:
        resolved = self._providers.resolve_instrument(ticker) or {}
        qs = fields_of_detail(raw_bundle)
        market = str(resolve_market(ticker, resolved.get("market") or raw_bundle.get("market")) or "US")
        currency = str(
            resolved.get("currency")
            or raw_bundle.get("currency")
            or ("THB" if market == "TH" else "USD")
        )
        raw_price = _first_non_none(_analysis_price(qs), resolved.get("current_price"))
        current_price = _safe_str_dec(raw_price, "0.01")
        return InstrumentIdentityAnchor(
            ticker=ticker,
            company_name=str(
                raw_bundle.get("company_name")
                or resolved.get("company_name")
                or ticker
            ),
            market=market,
            sector=str(
                raw_bundle.get("sector")
                or qs.get("peer_sector")
                or resolved.get("sector")
                or "Unknown"
            ),
            industry=str(raw_bundle.get("industry") or resolved.get("industry") or "Unknown"),
            currency=currency,
            benchmark_ticker=default_benchmark_for_ticker(ticker),
            current_price=current_price,
            verified=bool(raw_bundle or resolved.get("company_name")),
        )

    def _lookup_past_scorecard(
        self,
        *,
        ticker: str,
        anchor: Optional[InstrumentIdentityAnchor],
        exclude_session_id: str,
        now_iso: str,
    ) -> Optional[PastRoundtableScorecard]:
        if not ticker or self._repo is None:
            return None
        prior_sessions = self._repo.list_sessions_by_ticker(ticker, limit=5)
        for prev in prior_sessions:
            if prev.session_id == exclude_session_id:
                continue
            if prev.settlement_status == "settled" and prev.settled_return_pct is not None:
                prev_dt = datetime.fromtimestamp(prev.created_at, tz=timezone.utc).date().isoformat()
                return PastRoundtableScorecard(
                    previous_session_id=prev.session_id,
                    previous_date=prev_dt,
                    primary_ticker=ticker,
                    benchmark_ticker=prev.benchmark_ticker or default_benchmark_for_ticker(ticker),
                    entry_price=prev.entry_price_at_session,
                    settlement_price=None,
                    raw_return_pct=prev.settled_return_pct,
                    benchmark_return_pct=None,
                    alpha_pct=prev.settled_alpha_pct,
                    previous_final_rating=prev.final_rating,
                    outcome_label="outperformed" if Decimal(prev.settled_alpha_pct or "0") > 0 else "lagged",
                    reflection_lesson=prev.reflection_lesson,
                    settlement_status="settled",
                )
            if prev.entry_price_at_session:
                bench = prev.benchmark_ticker or default_benchmark_for_ticker(ticker)
                settled_date = now_iso[:10]
                settled_px: Optional[Decimal] = None
                b_entry_px: Optional[Decimal] = None
                b_settled_px: Optional[Decimal] = None
                if self._settlement_prices is not None:
                    latest_pair = self._settlement_prices.get_latest_close(ticker)
                    if latest_pair:
                        settled_date, settled_px = latest_pair
                    prev_date_iso = datetime.fromtimestamp(prev.created_at, tz=timezone.utc).date().isoformat()
                    b_start_pair = self._settlement_prices.get_close_on_or_after(bench, prev_date_iso)
                    if b_start_pair:
                        _, b_entry_px = b_start_pair
                    b_end_pair = self._settlement_prices.get_latest_close(bench)
                    if b_end_pair:
                        _, b_settled_px = b_end_pair
                elif anchor and anchor.current_price:
                    try:
                        settled_px = Decimal(anchor.current_price)
                    except Exception:
                        settled_px = None

                return compute_settlement_scorecard(
                    previous_session_id=prev.session_id,
                    previous_created_at=prev.created_at,
                    previous_final_rating=prev.final_rating,
                    primary_ticker=ticker,
                    benchmark_ticker=bench,
                    entry_price=prev.entry_price_at_session,
                    settled_price=settled_px,
                    settled_date_iso=settled_date,
                    benchmark_entry_price=b_entry_px,
                    benchmark_settled_price=b_settled_px,
                    reflection_lesson=prev.reflection_lesson,
                )
        return None

    def _load_tickers(self, portfolio_id: str, cards: Dict[str, bool], tickers: Sequence[str]) -> _LoadedTickers:
        loaded = _LoadedTickers()
        news_reader = getattr(self._providers, "get_equity_news", None)
        notes_lister = getattr(self._providers, "list_equity_notes", None)
        note_reader = getattr(self._providers, "read_equity_note", None)
        exc_reader = getattr(self._providers, "get_thesis_pending_exceptions", None)
        promise_reader = getattr(self._providers, "get_promise_ledger_scores", None)
        analyst_reader = getattr(self._providers, "get_analyst_context", None)
        insider_reader = getattr(self._providers, "get_insider_db_summary", None)
        for ticker in tickers:
            detail = self._providers.get_equity_detail(ticker)
            if not detail:
                loaded.missing.append(ticker)
                continue
            review_pid = portfolio_id if cards["portfolio"] else ""
            review = self._providers.get_equity_position_review(ticker, portfolio_id=review_pid)
            thesis = self._providers.get_active_thesis(ticker)
            combined = dict(detail)
            if review:
                combined["position_review"] = review
            if thesis:
                combined["active_thesis"] = thesis
            loaded.bundles.append((ticker, combined))
            loaded.stamps.append(
                f"{ticker}:"
                + str(
                    combined.get("evaluated_at")
                    or combined.get("analysis_date")
                    or combined.get("as_of_date")
                    or combined.get("composite_score")
                    or ""
                )
            )

            # Fail-open specialized intelligence lookups per ticker
            raw_exc = exc_reader(ticker) if callable(exc_reader) else None
            loaded.exceptions[ticker] = _deduplicate_pending_exceptions(raw_exc)
            loaded.promises[ticker] = promise_reader(ticker) if callable(promise_reader) else None
            loaded.analysts[ticker] = analyst_reader(ticker) if callable(analyst_reader) else None
            loaded.insiders[ticker] = insider_reader(ticker) if callable(insider_reader) else None

            # WP-3: Company News & Vault / Earnings / Equity Analysis Notes (strictly fail-open on stub providers)
            n_data = news_reader(ticker) if callable(news_reader) else None
            nl_data = notes_lister(ticker, 180) if callable(notes_lister) else None
            loaded.news[ticker] = n_data
            loaded.notes[ticker] = nl_data
            if callable(note_reader) and isinstance(nl_data, dict):
                ec_item = next(
                    (
                        it
                        for it in (nl_data.get("items") or [])
                        if isinstance(it, dict)
                        and it.get("relative_path")
                        and (it.get("matched_by") == "earnings_call" or "earnings" in str(it.get("folder") or it.get("relative_path")).lower())
                    ),
                    None,
                )
                if ec_item:
                    try:
                        loaded.earnings_note[ticker] = note_reader(str(ec_item["relative_path"]))
                    except Exception:
                        loaded.earnings_note[ticker] = None

            if callable(note_reader) and isinstance(nl_data, dict):
                ea_candidates = [
                    it
                    for it in (nl_data.get("items") or [])
                    if isinstance(it, dict)
                    and it.get("relative_path")
                    and (
                        it.get("matched_by") == "equity_analysis"
                        or "/analysis/" in str(it.get("relative_path") or "").lower()
                        or str(it.get("folder") or "").endswith("/Analysis")
                    )
                ]
                ea_item = next(
                    (
                        it
                        for it in ea_candidates
                        if not re.search(r"(?:^|[_\s\-])latest$", str(it.get("title") or ""), re.IGNORECASE)
                    ),
                    ea_candidates[0] if ea_candidates else None,
                )
                if ea_item:
                    try:
                        loaded.analysis_note[ticker] = note_reader(str(ea_item["relative_path"]))
                    except Exception:
                        loaded.analysis_note[ticker] = None
        return loaded

    def _build_anchors(
        self, primary_ticker: Optional[str], loaded: _LoadedTickers, raw_primary_bundle: Dict[str, Any],
    ) -> Tuple[Dict[str, InstrumentIdentityAnchor], Optional[InstrumentIdentityAnchor], Tuple[InstrumentIdentityAnchor, ...]]:
        """Who each stock is, so that the speakers never mix two of them up."""
        ticker_anchors: List[Tuple[str, InstrumentIdentityAnchor]] = []
        for sym, bdl in loaded.bundles:
            ticker_anchors.append((sym, self._build_anchor(sym, bdl)))
        anchor_map: Dict[str, InstrumentIdentityAnchor] = {sym: anc for sym, anc in ticker_anchors}

        anchor: Optional[InstrumentIdentityAnchor] = None
        if primary_ticker:
            if primary_ticker in anchor_map:
                anchor = anchor_map[primary_ticker]
            elif ticker_anchors:
                anchor = ticker_anchors[0][1]
            else:
                anchor = self._build_anchor(primary_ticker, raw_primary_bundle)
        secondary_anchors = tuple(anc for sym, anc in ticker_anchors if anchor is None or sym != anchor.ticker)
        return anchor_map, anchor, secondary_anchors

    def _read_macro(
        self, cards: Dict[str, bool], is_single_or_empty: bool,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], str]:
        dash: Optional[Dict[str, Any]] = None
        live_macro: Optional[Dict[str, Any]] = None
        macro_raw = ""
        if cards["macro"]:
            dash = self._providers.get_macro_dashboard()
            live_macro_reader = getattr(self._providers, "get_live_macro_observables", None)
            if callable(live_macro_reader):
                try:
                    cand_live = live_macro_reader()
                    if isinstance(cand_live, dict) and cand_live:
                        live_macro = cand_live
                except Exception:
                    live_macro = None
            macro_raw = (
                _format_macro_brief(dash, live_observables=live_macro, detailed=is_single_or_empty)
                if (dash or live_macro)
                else ""
            )
        return dash, live_macro, macro_raw

    def _past_scorecards(
        self, session_id: str, now_iso: str, primary_ticker: Optional[str], loaded: _LoadedTickers,
        anchor_map: Dict[str, InstrumentIdentityAnchor], anchor: Optional[InstrumentIdentityAnchor],
    ) -> Tuple[Optional[PastRoundtableScorecard], List[PastRoundtableScorecard]]:
        past_scorecard = (
            self._lookup_past_scorecard(
                ticker=primary_ticker,
                anchor=anchor,
                exclude_session_id=session_id,
                now_iso=now_iso,
            )
            if primary_ticker
            else None
        )
        sec_scorecards_list: List[PastRoundtableScorecard] = []
        for sym, _ in loaded.bundles[1:]:
            sc_item = self._lookup_past_scorecard(
                ticker=sym,
                anchor=anchor_map.get(sym),
                exclude_session_id=session_id,
                now_iso=now_iso,
            )
            if sc_item is not None:
                sec_scorecards_list.append(sc_item)
        return past_scorecard, sec_scorecards_list

    def assemble(
        self,
        *,
        session_id: str,
        agenda_prompt: str,
        context_refs: Sequence[str],
        portfolio_id: str = "default",
        debate_intensity: str = "balanced",
        debate_depth: str = "concise",
    ) -> FrozenContextPacket:
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        normalized_refs, tickers, cards = extract_context_tags(context_refs, agenda_prompt)
        primary_ticker = tickers[0] if tickers else None

        fin_ctx_reader = getattr(self._providers, "get_financial_context", None)
        bucket_policy_reader = getattr(self._providers, "get_bucket_policy", None)
        watchlist_reader = getattr(self._providers, "get_watchlist", None)
        advisory_reader = getattr(self._providers, "get_portfolio_advisory_summary", None)
        investor_essence_reader = getattr(self._providers, "get_investor_essence", None)

        loaded = self._load_tickers(portfolio_id, cards, tickers)

        raw_primary_bundle = loaded.bundles[0][1] if loaded.bundles else {}
        equity_bundle = _compact_equity_data(raw_primary_bundle, include_portfolio_fields=cards["portfolio"])
        if len(loaded.bundles) > 1:
            equity_bundle["secondary_bundles"] = {
                sym: _compact_equity_data(bdl, include_portfolio_fields=cards["portfolio"])
                for sym, bdl in loaded.bundles[1:]
            }

        # Deterministic Instrument Identity Anchors across all loaded tickers (WP-A)
        anchor_map, anchor, secondary_anchors = self._build_anchors(primary_ticker, loaded, raw_primary_bundle)

        bucket_policy = bucket_policy_reader(portfolio_id) if callable(bucket_policy_reader) else None

        # 3-State Portfolio Guard + Overview + Per-Equity Watchlist Resolution (WP-D)
        portfolio_state = self._providers.get_portfolio_state(portfolio_id) if cards["portfolio"] else None
        portfolio_state, watchlist_by_symbol, watchlist_stamp = _find_watchlist(
            portfolio_id, cards, tickers, watchlist_reader, loaded, portfolio_state,
        )

        advisory_summary = (
            advisory_reader(portfolio_id)
            if (cards["portfolio"] and callable(advisory_reader))
            else None
        )
        holding_advisory_by_sym = _advice_by_symbol(cards, advisory_summary)

        portfolio_guard = _build_portfolio_guard(
            is_attached=cards["portfolio"],
            primary_ticker=primary_ticker,
            portfolio_state=portfolio_state,
            bucket_policy=bucket_policy,
            session_tickers=tickers,
            advisory_summary=advisory_summary,
        )

        # @Macro & @Digest via curated formatters + report_or_absent
        is_single_or_empty = len(tickers) <= 1
        dash, live_macro, macro_raw = self._read_macro(cards, is_single_or_empty)
        macro_text = report_or_absent("@Macro", cards["macro"], macro_raw)

        digest_raw = ""
        if cards["digest"]:
            digest = self._providers.get_daily_digest()
            digest_raw = _format_digest_brief(digest, tickers=tickers, detailed=is_single_or_empty) if digest else ""
        digest_text = report_or_absent("@Digest", cards["digest"], digest_raw)

        # Full 8-Section Personal Investment Axis + Investor Essence + Financial Context + Bucket Policy
        axis_raw = self._providers.get_confirmed_investment_axis(portfolio_id) or {}
        sections = axis_raw.get("complete_sections") if isinstance(axis_raw.get("complete_sections"), dict) else axis_raw
        raw_role_models = (sections or {}).get("role_models") or []
        role_models = tuple(str(r).strip() for r in raw_role_models if str(r).strip())
        prioritized = match_prioritized_speakers(role_models)
        axis_hash = str(axis_raw.get("content_hash") or "")
        fin_ctx = fin_ctx_reader(portfolio_id) if callable(fin_ctx_reader) else None
        investor_essence = investor_essence_reader(portfolio_id) if callable(investor_essence_reader) else None

        axis_summary, essence_raw = _format_essence_brief(
            axis_raw=axis_raw,
            sections=sections or {},
            role_models=role_models,
            axis_hash=axis_hash,
            financial_context=fin_ctx,
            bucket_policy=bucket_policy,
            investor_essence=investor_essence,
        )
        essence_text = report_or_absent(
            "@Essence",
            cards["essence"] or bool(axis_raw) or bool(fin_ctx) or bool(investor_essence),
            essence_raw,
        )

        # Curated Multi-Ticker Equity Brief (per-ticker Watchlist attached right under each $Equity even without @Portfolio!)
        ticker_extra_flags_map, equity_text = _write_equity_text(
            now_iso, cards, tickers, loaded, watchlist_by_symbol, holding_advisory_by_sym, dash,
        )

        # Primary + Per-Ticker Scoped Flags & Secondary Facts (WP-A + WP-B)
        facts, dq_flags, ticker_dq_flags, action_stance = _collect_facts(
            cards, primary_ticker, loaded, raw_primary_bundle, anchor_map, anchor, portfolio_guard, dash, live_macro,
            ticker_extra_flags_map,
        )

        # Closed-Loop Settlement Scorecards for primary + secondary tickers (WP-A)
        past_scorecard, sec_scorecards_list = self._past_scorecards(
            session_id, now_iso, primary_ticker, loaded, anchor_map, anchor,
        )
        extra_stamps = _extra_stamps(loaded, investor_essence)

        fingerprint = compute_packet_fingerprint(
            normalized_refs=normalized_refs,
            primary_ticker=primary_ticker,
            equity_data=raw_primary_bundle,
            macro_text=macro_raw,
            digest_text=digest_raw,
            portfolio_state_hash=portfolio_guard.state_hash,
            axis_hash=axis_hash,
            essence_text=essence_raw,
            all_equity_stamps=loaded.stamps,
            watchlist_stamp=watchlist_stamp,
            extra_stamps=extra_stamps or None,
        )

        return FrozenContextPacket(
            session_id=session_id,
            created_at_iso=now_iso,
            agenda_prompt=agenda_prompt,
            context_refs=normalized_refs,
            primary_ticker=primary_ticker,
            instrument_anchor=anchor,
            missing_prerequisite_tickers=tuple(loaded.missing),
            portfolio_guard=portfolio_guard,
            equity_report_text=equity_text,
            equity_data=equity_bundle,
            macro_report_text=macro_text,
            digest_report_text=digest_text,
            essence_report_text=essence_text,
            user_role_models=role_models,
            prioritized_speakers=prioritized,
            confirmed_axis_summary=axis_summary,
            past_scorecard=past_scorecard,
            data_quality_flags=dq_flags,
            action_stance_hint=action_stance,
            verified_numeric_facts=facts,
            packet_fingerprint_sha256=fingerprint,
            secondary_anchors=secondary_anchors,
            secondary_scorecards=tuple(sec_scorecards_list),
            ticker_data_quality_flags=ticker_dq_flags,
            portfolio_id=portfolio_id or "default",
            debate_intensity=normalize_debate_intensity(debate_intensity, default="balanced"),
            debate_depth=normalize_debate_depth(debate_depth, default="concise"),
        )
