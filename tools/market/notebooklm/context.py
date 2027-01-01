"""The research guide with the portfolio, economy, thesis and digest around the stock."""
from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Sequence, Tuple

from application.equity.notebooklm_export_ports import EquityCorpusSnapshot
from tools.market.notebooklm.shared import _fmt_num, _present


def _clean_num_val(val: Any) -> Any:
    """Return val if finite (or non-numeric string without NaN); else None."""
    if val is None:
        return None
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return val if math.isfinite(float(val)) else None
    if isinstance(val, str) and val.strip().lower() in {"nan", "inf", "-inf", "none", "null"}:
        return None
    return val


def _add_portfolio_overview(lines: List[str], po: Dict[str, Any]) -> None:
    if isinstance(po, dict) and po:
        adv_sum = po.get("advisory_summary") if isinstance(po.get("advisory_summary"), dict) else {}
        rr = adv_sum.get("risk_radar") if isinstance(adv_sum.get("risk_radar"), dict) else {}
        cp = adv_sum.get("cash_plan") if isinstance(adv_sum.get("cash_plan"), dict) else {}
        lines.extend([
            "---",
            "",
            "## 8. @Portfolio Overview & Investor Policy Parity (Roundtable Context)",
            f"- **Total Portfolio NAV:** `{_fmt_num(po.get('total_value_thb'), fmt=',.0f', prefix='฿')}` | "
            f"**Cost Basis:** `{_fmt_num(po.get('total_cost_basis_thb'), fmt=',.0f', prefix='฿')}` | "
            f"**Unrealized P&L:** `{_fmt_num(po.get('total_unrealized_profit_thb'), fmt=',.0f', prefix='฿')}`",
            f"- **Cash Liquidity:** `{_fmt_num(po.get('cash_thb'), fmt=',.0f', prefix='฿')}` (`{_fmt_num(po.get('cash_pct'), suffix='%')}` of NAV | "
            f"THB `{_fmt_num(po.get('cash_thb_only'), fmt=',.0f', prefix='฿')}` / USD Val `{_fmt_num(po.get('cash_usd_val_thb'), fmt=',.0f', prefix='฿')}` | "
            f"FX USD/THB: `{_fmt_num(po.get('fx_usd_thb'))}`)",
        ])
        if rr:
            lines.append(
                f"- **Portfolio Risk Radar:** Beta=`{_fmt_num(rr.get('weighted_beta'))}` | Vol=`{_fmt_num(rr.get('total_portfolio_volatility_pct'), suffix='%')}` | "
                f"HHI=`{_fmt_num(rr.get('hhi'), fmt=',.3f')}` (Eff N=`{_fmt_num(rr.get('effective_holdings_count'), fmt=',.1f')}`) | "
                f"Top-1=`{_fmt_num(rr.get('top_1_weight_pct'), suffix='%')}` | Top-3=`{_fmt_num(rr.get('top_3_weight_pct'), suffix='%')}` | "
                f"Concentration=`{rr.get('concentration_risk_level', 'N/A')}` | Drawdown Posture=`{rr.get('drawdown_posture_tier', 'N/A')}`"
            )
        if cp:
            lines.append(
                f"- **Capital Deployment Plan:** Immediate THB `{_fmt_num(cp.get('immediate_deploy_thb'), fmt=',.0f', prefix='฿')}` / "
                f"USD `{_fmt_num(cp.get('immediate_deploy_usd'), fmt=',.0f', prefix='$')}` | "
                f"Limit Orders THB `{_fmt_num(cp.get('conditional_limit_order_thb'), fmt=',.0f', prefix='฿')}` / "
                f"USD `{_fmt_num(cp.get('conditional_limit_order_usd'), fmt=',.0f', prefix='$')}`"
            )
        anom_warnings = [w for w in (adv_sum.get("anomaly_warnings") or []) if isinstance(w, dict)]
        if anom_warnings:
            lines.append("- **Portfolio Advisory Anomaly Warnings:**")
            for aw in anom_warnings:
                lines.append(
                    f"  - ⚠️ `[{_present(aw.get('severity'), 'INFO')}] {_present(aw.get('guardrail_code'), 'GUARD')}` "
                    f"(`{_present(aw.get('ticker'), 'PORTFOLIO')}`): {aw.get('message', '')}"
                )

        targets = [t for t in (po.get("allocation_targets") or []) if isinstance(t, dict)]
        if targets:
            t_str = " | ".join(f"{t.get('name') or t.get('bucket_id')}: `{_present(t.get('target_percent'), 0)}%`" for t in targets)
            lines.append(f"- **Allocation Bucket Targets:** {t_str}")

        holdings = [h for h in (po.get("holdings") or []) if isinstance(h, dict)]
        if holdings:
            lines.extend([
                "",
                "### Top Portfolio Holdings (Weight & Bucket)",
                "| Symbol | Asset Type | Currency | Weight % | Unrealized PnL % | Bucket |",
                "| :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            for h in holdings:
                lines.append(
                    f"| `{_present(h.get('symbol'))}` | `{_present(h.get('asset_type'))}` | `{_present(h.get('currency'))}` | "
                    f"`{_fmt_num(h.get('current_weight_pct'), suffix='%')}` | `{_fmt_num(h.get('unrealized_pnl_percent'), suffix='%')}` | "
                    f"`{_present(h.get('bucket_id'))}` |"
                )

        lt = po.get("look_through_summary")
        if isinstance(lt, dict) and lt:
            overlaps = [o for o in (lt.get("top_overlapped_stocks") or []) if isinstance(o, dict)]
            if overlaps:
                ov_str = ", ".join(
                    f"{o.get('ticker')}: `{_fmt_num(o.get('total_weight_pct'), suffix='%')}` (Dir `{_fmt_num(o.get('direct_weight_pct'), suffix='%')}` + Fund `{_fmt_num(o.get('indirect_weight_pct'), suffix='%')}`)"
                    for o in overlaps
                )
                lines.append(f"- **Look-Through Stock Overlap:** {ov_str}")
            for warn_txt in (lt.get("hidden_concentration_warnings") or []):
                lines.append(f"  - ⚠️ *Look-Through Warning:* {warn_txt}")

        goals = [g for g in (po.get("goals_progress") or []) if isinstance(g, dict)]
        if goals:
            lines.extend(["", "### Financial Goals Progress"])
            for g in goals:
                lines.append(
                    f"- **{g.get('name', 'Goal')}** (`{g.get('priority_tier', 'wants')}`): "
                    f"Progress `{_fmt_num(g.get('progress_pct'), suffix='%')}` of `{_fmt_num(g.get('target_amount_thb'), fmt=',.0f', prefix='฿')}` | "
                    f"Required Return `{_fmt_num(g.get('required_return_pct'), suffix='%')}` | Tension `{g.get('tension_level', 'N/A')}`"
                )
        lines.append("")


def _add_investor_essence(lines: List[str], es: Dict[str, Any]) -> None:
    if isinstance(es, dict) and es:
        if not lines:
            lines.extend(["---", "", "## 8. @Essence & Investor Policy Parity (Roundtable Context)"])
        else:
            lines.append("### @Essence, 8-Section Axis & Purpose Bucket Policy")
        ess_core = es.get("investor_essence")
        if isinstance(ess_core, dict) and ess_core:
            if ess_core.get("statement"):
                lines.append(f"- **Confirmed Investor Essence:** {ess_core['statement']}")
            for cl in (ess_core.get("accepted_claims") or []):
                if isinstance(cl, dict) and cl.get("text"):
                    lines.append(f"  - *[{cl.get('source_kind', 'claim')} | {cl.get('fit_rating', 'fit')}]:* {cl['text']}")
            if ess_core.get("unresolved_topics"):
                lines.append(f"- **Unresolved Essence Topics:** {', '.join(str(x) for x in ess_core['unresolved_topics'])}")

        axis = es.get("confirmed_axis")
        if isinstance(axis, dict) and axis:
            axis_bits: List[str] = []
            for ak, av in axis.items():
                if ak in ("portfolio_id", "content_hash", "confirmed_at_iso", "sections") or av in (None, "", [], {}):
                    continue
                if isinstance(av, (str, int, float, bool)):
                    axis_bits.append(f"{ak}=`{av}`")
                elif isinstance(av, (list, tuple)):
                    axis_bits.append(f"{ak}=`{', '.join(str(x) for x in av)}`")
                elif isinstance(av, dict):
                    axis_bits.append(f"{ak}=`{json.dumps(av, ensure_ascii=False, default=str)}`")
            if isinstance(axis.get("sections"), dict):
                for sk, sv in list(axis["sections"].items()):
                    if isinstance(sv, dict):
                        val_txt = sv.get("summary") or sv.get("selected_option") or sv.get("answer") or json.dumps(sv, ensure_ascii=False, default=str)
                        if val_txt:
                            axis_bits.append(f"{sk}: {val_txt}")
                    elif sv:
                        axis_bits.append(f"{sk}: {sv}")
            if axis_bits:
                lines.append("- **Confirmed 8-Section Investment Axis:** " + " | ".join(axis_bits))

        fc = es.get("financial_context")
        if isinstance(fc, dict) and fc:
            fc_bits = [
                f"{fk}=`{fv}`"
                for fk, fv in fc.items()
                if fv not in (None, "", [], {}) and fk not in ("portfolio_id", "updated_at")
            ]
            if fc_bits:
                lines.append("- **Financial Context:** " + " | ".join(fc_bits))

        bp = es.get("bucket_policy")
        if isinstance(bp, list) and bp:
            bp_str = " | ".join(
                f"{b.get('name') or b.get('id', 'Bucket')}: `{b.get('target_pct', b.get('target_percent', 'N/A'))}%`"
                + (f" ({b.get('role')})" if b.get("role") else "")
                for b in bp if isinstance(b, dict)
            )
            if bp_str:
                lines.append(f"- **Purpose Bucket Policy:** {bp_str}")
        lines.append("")


def _add_macro_context(
    analysis_date: Any, macro_alignment: Any, macro_note: str, lines: List[str], mc: Dict[str, Any],
) -> None:
    if isinstance(mc, dict) and mc:
        macro_dt = (
            mc.get("evaluated_at")
            or mc.get("as_of_date")
            or mc.get("generated_at")
            or mc.get("date")
            or mc.get("updated_at")
            or "N/A"
        )
        lines.append(
            f"- **Macro Drift Check:** Sidecar Analysis Date=`{analysis_date or 'N/A'}` (Embedded Macro Status: `{macro_alignment}` {f'— {macro_note}' if macro_note else ''}) "
            f"vs Live `@Macro` Timestamp=`{macro_dt}`"
        )
        regime = mc.get("macro_regime") or mc.get("regime") or mc.get("overall_regime") or mc.get("regime_summary")
        if isinstance(regime, dict):
            regime = (
                regime.get("current_regime")
                or regime.get("label")
                or regime.get("regime")
                or json.dumps(regime, default=str)
            )
        elif not regime:
            regime = mc.get("overall_regime")
        if regime:
            conv_str = f" | Conviction: `{mc.get('conviction_level')}`" if mc.get("conviction_level") else ""
            align_str = f" | Alignment: `{mc.get('quant_narrative_alignment')}`" if mc.get('quant_narrative_alignment') else ""
            lines.append(f"- **Live Macro Regime:** `{regime}`{conv_str}{align_str}")
        if mc.get("summary") or mc.get("conviction_rationale"):
            lines.append(f"- **Live Macro Summary:** {mc.get('summary') or mc.get('conviction_rationale')}")

        reg_assess = mc.get("regional_assessments")
        if isinstance(reg_assess, dict) and reg_assess:
            reg_bits: List[str] = []
            for rname, rval in reg_assess.items():
                if isinstance(rval, dict):
                    reg_bits.append(
                        f"{rname}=`{rval.get('economic_state', 'Unknown')}` "
                        f"(G:{rval.get('growth_score', '-')}, I:{rval.get('inflation_score', '-')}, M:{rval.get('monetary_score', '-')})"
                    )
            if reg_bits:
                lines.append("- **Live Regional Assessments:** " + " | ".join(reg_bits))

        macro_scalars: List[str] = []
        dash_inds = mc.get("dashboard_indicators")
        if isinstance(dash_inds, list):
            for di in dash_inds:
                if isinstance(di, dict):
                    lbl = di.get("label") or di.get("indicator_id") or "ind"
                    val = di.get("display_value") if di.get("display_value") not in (None, "") else di.get("value")
                    unit = f" {di.get('unit')}" if di.get("unit") else ""
                    reg_tag = f" [{di['region']}]" if di.get("region") else ""
                    macro_scalars.append(f"{lbl}{reg_tag}=`{val}{unit}`")
        ind_source = mc.get("indicators") if isinstance(mc.get("indicators"), dict) else (dash_inds if isinstance(dash_inds, dict) else mc)
        if isinstance(ind_source, dict):
            skip_keys = {
                "as_of_date", "generated_at", "date", "updated_at", "evaluated_at",
                "indicators", "dashboard_indicators", "regional_assessments", "news_feed",
                "calendar", "history", "asset_allocation", "allocations", "focus_themes",
                "themes", "pair_trades", "risk_scenarios", "regime", "macro_regime",
                "overall_regime", "regime_summary", "summary", "conviction_rationale",
                "thailand_market_stance", "key_assumptions",
            }
            for mk, mv in ind_source.items():
                if mk in skip_keys:
                    continue
                if isinstance(mv, (int, float, str)) and not isinstance(mv, bool):
                    macro_scalars.append(f"{mk}=`{mv}`")
                elif isinstance(mv, dict) and mv.get("value") is not None:
                    macro_scalars.append(f"{mk}=`{mv.get('value')}`")
        if macro_scalars:
            lines.append("- **Live Macro Telemetry:** " + " | ".join(macro_scalars))

        allocs = mc.get("asset_allocation") or mc.get("allocations")
        if allocs:
            if isinstance(allocs, list):
                alloc_str = " | ".join(
                    f"{a.get('asset_class', a.get('name', 'Asset'))} ({a.get('region', 'Global')}): `{a.get('stance', 'N/A')}`"
                    if isinstance(a, dict) else str(a)
                    for a in allocs
                )
                lines.append(f"- **Live Asset Allocation:** {alloc_str}")
            elif isinstance(allocs, dict):
                lines.append(f"- **Live Asset Allocation:** `{json.dumps(allocs, ensure_ascii=False, default=str)}`")

        themes = mc.get("focus_themes") or mc.get("themes")
        if themes:
            t_items = [
                (t.get("theme_name") or t.get("theme") or t.get("name") or str(t)) if isinstance(t, dict) else str(t)
                for t in themes
            ] if isinstance(themes, list) else [str(themes)]
            lines.append(f"- **Live Focus Themes:** {', '.join(t_items)}")

        pairs = mc.get("pair_trades")
        if pairs:
            if isinstance(pairs, list):
                p_items = [
                    f"Long `{p.get('long_leg', '')}` vs Short `{p.get('short_leg', '')}` ({p.get('rationale', '')})"
                    if isinstance(p, dict) else str(p)
                    for p in pairs
                ]
                lines.append(f"- **Live Pair Trades:** {' | '.join(p_items)}")
            else:
                lines.append(f"- **Live Pair Trades:** `{json.dumps(pairs, ensure_ascii=False, default=str)}`")

        risks = mc.get("risk_scenarios")
        if risks:
            lines.append(f"- **Live Risk Scenarios:** `{json.dumps(risks, ensure_ascii=False, default=str)}`")
        if mc.get("thailand_market_stance"):
            lines.append(f"- **Thailand Market Stance:** `{json.dumps(mc['thailand_market_stance'], ensure_ascii=False, default=str)}`")
        if mc.get("key_assumptions"):
            lines.append(f"- **Macro Key Assumptions:** `{json.dumps(mc['key_assumptions'], ensure_ascii=False, default=str)}`")


def _add_daily_digest(snapshot: EquityCorpusSnapshot, lines: List[str], dg: Dict[str, Any]) -> None:
    if isinstance(dg, dict) and dg:
        dg_date = dg.get("digest_date") or dg.get("date") or dg.get("as_of_date") or dg.get("generated_at") or dg.get("digest_id") or "N/A"
        dg_period = f" | {dg['period']}" if dg.get("period") else ""
        headline = (
            dg.get("market_mood_summary")
            or dg.get("market_mood")
            or dg.get("headline")
            or dg.get("summary")
            or dg.get("executive_summary")
        )
        lines.append(f"- **Live @Digest ({dg_date}{dg_period}):** {headline or 'Loaded'}")
        if dg.get("transmission_chain"):
            lines.append(f"  - **Transmission Chain:** {dg['transmission_chain']}")
        if dg.get("top_portfolio_focus"):
            lines.append(f"  - **Top Portfolio Focus:** {dg['top_portfolio_focus']}")
        for tk in (dg.get("key_takeaways") or dg.get("highlights") or dg.get("action_items") or []):
            if isinstance(tk, dict):
                lines.append(f"  - {tk.get('title') or tk.get('headline') or tk.get('summary') or json.dumps(tk, default=str)}")
            elif tk:
                lines.append(f"  - {tk}")
        dg_items = dg.get("items") or []
        if isinstance(dg_items, list) and dg_items:
            clean_tk = (snapshot.ticker or "").strip().upper()
            sorted_items = sorted(
                [it for it in dg_items if isinstance(it, dict)],
                key=lambda it: (0 if clean_tk in [str(t).upper() for t in (it.get("affected_tickers") or [])] else 1),
            )
            for it in sorted_items:
                hl = it.get("thai_headline") or it.get("headline") or it.get("title") or "Untitled"
                tks = ", ".join(str(t) for t in (it.get("affected_tickers") or [])) or "Macro"
                what = it.get("what_happened") or it.get("summary") or ""
                imp_note = f" — {it['portfolio_impact_note']}" if it.get("portfolio_impact_note") else ""
                meta_bits: List[str] = []
                if it.get("source"):
                    meta_bits.append(f"Source={it['source']}")
                if it.get("published_at"):
                    meta_bits.append(f"Pub={it['published_at']}")
                if it.get("age_hours") is not None:
                    meta_bits.append(f"Age={it['age_hours']}h")
                if it.get("thesis_signal"):
                    meta_bits.append(f"Signal={it['thesis_signal']}")
                if it.get("impact_type"):
                    meta_bits.append(f"Impact={it['impact_type']}")
                if it.get("macro_impact_score") is not None or it.get("asset_impact_score") is not None:
                    meta_bits.append(
                        f"Scores=Macro:{_present(it.get('macro_impact_score'))}/Asset:{_present(it.get('asset_impact_score'))}"
                    )
                if it.get("link") or (isinstance(it.get("links"), list) and it["links"]):
                    lnk = it.get("link") or it["links"][0]
                    meta_bits.append(f"URL={lnk}")
                meta_str = f" (`{' | '.join(meta_bits)}`)" if meta_bits else ""
                why_str = f" | *Why It Matters:* {it['why_it_matters']}" if it.get("why_it_matters") else ""
                lines.append(f"  - **[{tks}] {hl}:** {what}{why_str}{imp_note}{meta_str}")
        dg_yt = dg.get("youtube_highlights") or []
        if isinstance(dg_yt, list) and dg_yt:
            for yh in dg_yt:
                if isinstance(yh, dict):
                    yt_t = yh.get("thai_title") or yh.get("title") or "Video"
                    yt_notes = "; ".join(str(k) for k in (yh.get("key_takeaways") or []))
                    yt_tks = ", ".join(str(t) for t in (yh.get("mentioned_tickers") or []))
                    tks_part = f" [`{yt_tks}`]" if yt_tks else ""
                    lines.append(f"  - **YouTube (`{yh.get('channel', 'YouTube')}`){tks_part}: {yt_t}** — {yt_notes}")


def _add_weekly_digest(lines: List[str], wdg: Dict[str, Any]) -> None:
    if isinstance(wdg, dict) and wdg:
        wdg_range = (
            f"{wdg['from_date']} -> {wdg['to_date']}"
            if wdg.get("from_date") or wdg.get("to_date")
            else (wdg.get("digest_date") or wdg.get("date") or wdg.get("generated_at") or wdg.get("digest_id") or "N/A")
        )
        wdg_summary = wdg.get("portfolio_health_summary") or wdg.get("market_mood_summary") or wdg.get("summary") or "Loaded"
        lines.append(f"- **Live Weekly @Digest ({wdg_range}):** {wdg_summary}")
        if wdg.get("executive_themes"):
            lines.append(f"  - **Executive Themes:** `{json.dumps(wdg['executive_themes'], ensure_ascii=False, default=str)}`")
        if wdg.get("consensus_narratives"):
            lines.append(f"  - **Consensus Narratives:** `{json.dumps(wdg['consensus_narratives'], ensure_ascii=False, default=str)}`")
        if wdg.get("contrarian_and_pitches"):
            lines.append(f"  - **Contrarian & Pitches:** `{json.dumps(wdg['contrarian_and_pitches'], ensure_ascii=False, default=str)}`")
        if wdg.get("week_ahead_checklist"):
            lines.append(f"  - **Week-Ahead Checklist:** `{json.dumps(wdg['week_ahead_checklist'], ensure_ascii=False, default=str)}`")
        if wdg.get("portfolio_matrix"):
            lines.append(f"  - **Portfolio Matrix:** `{json.dumps(wdg['portfolio_matrix'], ensure_ascii=False, default=str)}`")
        for it in (wdg.get("items") or []):
            if isinstance(it, dict):
                wtks = ", ".join(str(t) for t in (it.get("affected_tickers") or []))
                t_prefix = f"[{wtks}] " if wtks else ""
                w_why = f" | *Why:* {it['why_it_matters']}" if it.get("why_it_matters") else ""
                w_sig = f" (`Signal={_present(it.get('thesis_signal'))} | Macro={_present(it.get('macro_impact_score'))} | Asset={_present(it.get('asset_impact_score'))}`)" if (it.get("thesis_signal") or it.get("macro_impact_score") is not None or it.get("asset_impact_score") is not None) else ""
                lines.append(f"  - **{t_prefix}{it.get('thai_headline') or it.get('title', 'Item')}:** {it.get('what_happened') or it.get('summary', '')}{w_why}{w_sig}")
        for wy in (wdg.get("youtube_highlights") or []):
            if isinstance(wy, dict):
                wy_notes = "; ".join(str(k) for k in (wy.get("key_takeaways") or []))
                lines.append(f"  - **Weekly YouTube (`{wy.get('channel', 'YouTube')}`): {wy.get('thai_title') or wy.get('title', 'Video')}** — {wy_notes}")


def _format_roundtable_parity_sections(
    snapshot: EquityCorpusSnapshot,
    *,
    ccy: str,
    analysis_date: Any,
    macro_alignment: str,
    macro_note: str,
) -> List[str]:
    """Render Guru Roundtable parity context (@Portfolio, @Essence, Live @Macro/@Digest, Drift)."""
    lines: List[str] = []
    po = snapshot.portfolio_overview
    _add_portfolio_overview(lines, po)

    es = snapshot.investor_essence_context
    _add_investor_essence(lines, es)

    mc = snapshot.macro_context
    dg = snapshot.daily_digest
    wdg = snapshot.weekly_digest
    if (isinstance(mc, dict) and mc) or (isinstance(dg, dict) and dg) or (isinstance(wdg, dict) and wdg):
        section_hdr = "### Live @Macro, @Digest & Sidecar Macro Drift Check" if lines else "## 8. Live @Macro, @Digest & Sidecar Macro Drift Check"
        if not lines:
            lines.extend(["---", "", section_hdr])
        else:
            lines.append(section_hdr)

        _add_macro_context(analysis_date, macro_alignment, macro_note, lines, mc)
        _add_daily_digest(snapshot, lines, dg)
        _add_weekly_digest(lines, wdg)
        lines.append("")

    if snapshot.roundtable_sessions:
        rt_bits = [
            f"`{s.get('title') or s.get('session_id', 'session')}` (`{s.get('final_rating', 'N/A')}`, turns: `{len(s.get('turns') or [])}`, settlement: `{s.get('settlement_status', 'N/A')}`)"
            for s in snapshot.roundtable_sessions if isinstance(s, dict)
        ]
        if rt_bits:
            lines.append("- **Prior Guru Roundtable Decisions (See Part 08 for full transcripts):** " + " | ".join(rt_bits))
            lines.append("")

    return lines


def _deduplicate_pending_exceptions(raw_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deduplicate sequential watchdog breaches by (claim_id, exception_type, metric_name, expected_value)."""
    grouped: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = {}
    passthrough: List[Dict[str, Any]] = []
    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        claim_id = str(row.get("claim_id") or "").strip()
        exc_type = str(row.get("exception_type") or "").strip().upper()
        metric = str(row.get("metric_name") or "").strip()
        expected = str(row.get("expected_value") or "").strip()
        if not (claim_id or exc_type or expected):
            item_copy = dict(row)
            item_copy.setdefault("repeat_count", 1)
            passthrough.append(item_copy)
            continue
        grouped.setdefault((claim_id, exc_type, metric, expected), []).append(row)

    out: List[Dict[str, Any]] = []
    for items in grouped.values():
        items_sorted = sorted(items, key=lambda x: str(x.get("detected_at_utc") or ""), reverse=True)
        latest = dict(items_sorted[0])
        latest["repeat_count"] = len(items_sorted)
        out.append(latest)
    out.sort(key=lambda x: str(x.get("detected_at_utc") or ""), reverse=True)
    return out + passthrough


def _format_active_thesis_lines(active_thesis: Dict[str, Any]) -> List[str]:
    """Render Active Vault Thesis supporting both canonical ThesisClaimRecord and legacy keys."""
    tid = active_thesis.get("claim_id") or active_thesis.get("thesis_id") or "active"
    ver = f" v{active_thesis['version']}" if active_thesis.get("version") is not None else ""
    lines = [
        "",
        f"### Active Vault Thesis (`{tid}{ver}` | Status: `{active_thesis.get('status', 'ACTIVE')}` | Tier: `{active_thesis.get('evidence_tier', 'N/A')}`)",
        f"- **Claim Statement:** {active_thesis.get('claim_statement', 'N/A')}",
    ]
    for af in (active_thesis.get("falsifiers") or []):
        if not isinstance(af, dict):
            continue
        fid = af.get("falsifier_id")
        fid_tag = f"`{fid}` | " if fid else ""
        metric = af.get("metric_name") or af.get("metric") or "Metric"
        op = af.get("operator") or af.get("condition") or ""
        thresh = af.get("threshold_value") if af.get("threshold_value") is not None else af.get("threshold", "")
        unit = f" {af['unit']}" if af.get("unit") else ""
        period_b = f" | Basis: `{af['period_basis']}`" if af.get("period_basis") else ""
        imp = f" | Impact: `{af['invalidation_impact']}`" if af.get("invalidation_impact") else ""
        status_or_tag = af.get("status") or af.get("invalidation_impact") or "WATCHING"
        expl = af.get("narrative_explanation") or af.get("description") or af.get("condition") or ""
        expl_part = f" — {expl}" if expl and expl != op else ""
        lines.append(
            f"- **Registered Falsifier (`{status_or_tag}`):** {fid_tag}`{metric}` {op} `{thresh}{unit}`{period_b}{imp}{expl_part}"
        )
    for cat in (active_thesis.get("linked_catalysts") or []):
        if not isinstance(cat, dict):
            continue
        cid = cat.get("catalyst_id")
        cid_tag = f"`{cid}` | " if cid else ""
        ev_name = cat.get("event_name") or cat.get("title") or cat.get("event") or str(cat)
        exp_date = cat.get("expected_date_str") or cat.get("expected_date") or "N/A"
        extras: List[str] = []
        if cat.get("observed_date_str"):
            extras.append(f"Observed: `{cat['observed_date_str']}`")
        if cat.get("direction") and cat.get("direction") != "N/A":
            extras.append(f"Direction: `{cat['direction']}`")
        if cat.get("source_locator"):
            extras.append(f"Source: `{cat['source_locator']}`")
        extra_str = f" | {' | '.join(extras)}" if extras else ""
        lines.append(
            f"- **Linked Catalyst (`{cat.get('status', 'PENDING')}`):** {cid_tag}{ev_name} (Expected: `{exp_date}`{extra_str})"
        )
    return lines


def _format_pending_exceptions_lines(raw_exceptions: List[Dict[str, Any]]) -> List[str]:
    """Render deduplicated watchdog thesis breaches supporting canonical ThesisExceptionRow and legacy keys."""
    dedup = _deduplicate_pending_exceptions(raw_exceptions)
    if not dedup:
        return []
    lines = [
        "",
        f"### Pending Watchdog Breaches & Thesis Exceptions ({len(dedup)} unique / {len(raw_exceptions)} raw)",
    ]
    for ex in dedup:
        rep_cnt = int(ex.get("repeat_count") or 1)
        rep_tag = f" x{rep_cnt}" if rep_cnt > 1 else ""
        det_date = str(ex.get("detected_at_utc") or "")[:10]
        det_part = f" | Detected: `{det_date}{rep_tag}`" if det_date else (f" | Repeat: `{rep_tag.strip()}`" if rep_tag else "")
        claim_part = f" | Claim: `{ex['claim_id']}`" if ex.get("claim_id") else ""
        action_part = f" | Action: `{ex['human_action']}`" if ex.get("human_action") else ""
        label_type = ex.get("severity") or ex.get("exception_type") or "HIGH"
        metric = ex.get("metric_name") or ex.get("exception_type") or "Watchdog Alert"
        expected = ex.get("expected_value") if ex.get("expected_value") is not None else ex.get("threshold_value", "N/A")
        observed = ex.get("observed_value", "N/A")
        summary_txt = ex.get("summary") or ex.get("detail") or ex.get("breach_reason") or ex.get("delta_impact") or ""
        desc_part = f" {summary_txt}" if summary_txt else ""
        lines.append(
            f"- ⚠️ **[{label_type}] {metric}:**{desc_part} "
            f"(Observed: `{observed}` vs Expected/Threshold: `{expected}`{claim_part}{det_part} | Status: `{ex.get('status', 'PENDING')}`{action_part})"
        )
    return lines


def _format_position_review_lines(pr: Dict[str, Any], ccy: str) -> List[str]:
    """Render Position Review attribution, Anti-Anchoring Then vs Now, and decision triggers."""
    lines = [
        "---",
        "",
        f"## 8. Position Review & Attribution Decomposition (as of `{pr.get('as_of_date', 'N/A')}`)",
    ]
    for dec in (pr.get("decompositions") or []):
        if not isinstance(dec, dict):
            continue
        mult_exp = dec.get("pe_expansion_pct") if dec.get("pe_expansion_pct") is not None else dec.get("multiple_expansion_pct")
        lines.extend([
            f"### Horizon `{dec.get('horizon_label', 'N/A')}` ({dec.get('start_date', 'N/A')} -> {dec.get('end_date', 'N/A')})",
            f"- **Total Return:** `{dec.get('total_return_pct', 'N/A')}%` | **EPS Growth:** `{dec.get('eps_growth_pct', 'N/A')}%` | **Multiple / P/E Expansion:** `{mult_exp if mult_exp is not None else 'N/A'}%`",
            f"- **Primary Driver:** `{dec.get('primary_driver', 'N/A')}` | **Diagnosis Tier:** `{dec.get('diagnosis_tier', 'N/A')}`",
            f"- **Diagnosis:** {dec.get('diagnosis_summary', 'N/A')}",
        ])
    tvn = pr.get("then_vs_now")
    if isinstance(tvn, dict) and tvn:
        then_px = _clean_num_val(tvn.get("then_price"))
        now_px = _clean_num_val(tvn.get("now_price"))
        then_pe = _clean_num_val(tvn.get("then_pe"))
        now_pe = _clean_num_val(tvn.get("now_pe"))
        then_gr = _clean_num_val(tvn.get("then_growth_pct"))
        now_gr = _clean_num_val(tvn.get("now_growth_pct"))
        regime_shift = tvn.get("regime_shift_summary") or tvn.get("summary")
        if isinstance(regime_shift, str) and re.search(r"(?i)(?:\bnan\b|\$nan|nan%)", regime_shift):
            regime_shift = None
        lines.extend([
            "",
            f"### Anti-Anchoring Comparison: Then vs Now (`{tvn.get('period_label', 'N/A')}`)",
            f"- **What Was True Then ({tvn.get('then_date', 'N/A')} @ `{ccy}{then_px if then_px is not None else 'N/A'}`):** {tvn.get('what_was_true_then', 'N/A')}",
            f"- **What Is True Now ({tvn.get('now_date', 'N/A')} @ `{ccy}{now_px if now_px is not None else 'N/A'}`):** {tvn.get('what_is_true_now', 'N/A')}",
        ])
        if any(x is not None for x in (then_pe, now_pe, then_gr, now_gr)):
            lines.append(
                f"- **Valuation & Growth Regime Shift:** P/E `{then_pe if then_pe is not None else 'N/A'}` -> `{now_pe if now_pe is not None else 'N/A'}` | "
                f"Growth `{then_gr if then_gr is not None else 'N/A'}%` -> `{now_gr if now_gr is not None else 'N/A'}%`"
            )
        if regime_shift:
            lines.append(f"- **Regime Shift Summary:** {regime_shift}")
        lines.append(f"- **Reflection Prompt:** {tvn.get('thesis_reflection_question', 'N/A')}")
    triggers = pr.get("triggers") or []
    if triggers:
        lines.extend(["", "### Portfolio-Aware Decision Triggers"])
        for tr in triggers:
            if not isinstance(tr, dict):
                continue
            if tr.get("action_note") or tr.get("trigger_label"):
                desc = str(tr.get("action_note") or tr.get("trigger_label") or "").strip()
            else:
                title = tr.get("title") or tr.get("trigger_id") or ""
                cond = tr.get("condition_text") or ""
                imp_desc = tr.get("impact_description") or ""
                desc = f"{title} — {cond} ({imp_desc})" if imp_desc else f"{title} — {cond}"
            lines.append(
                f"- **`{tr.get('case_impact', 'TRIGGER')}` ({tr.get('category', 'general')} | Fired=`{tr.get('is_currently_triggered', False)}`):** {desc}"
            )
    gaps = pr.get("honest_gaps") or []
    if gaps:
        lines.extend(["", "### Analytical Blind Spots / Honest Gaps"])
        for g in gaps:
            lines.append(f"- {g}")
    lines.append("")
    return lines


def format_research_guide(snapshot: EquityCorpusSnapshot) -> str:
    """Part 00: Research Guide, Corpus Inventory, and Citation Handbook."""
    counts = snapshot.metadata.get("counts", {})
    warnings = snapshot.metadata.get("warnings", [])

    lines = [
        f"# {snapshot.ticker} Equity Research Companion Guide & Evidence Catalog",
        "",
        f"- **Ticker:** `{snapshot.ticker}`",
        f"- **Market:** `{snapshot.market}`",
        f"- **Snapshot Timestamp (UTC):** `{snapshot.snapshot_at}`",
        f"- **Historical Sidecars Retained:** `{counts.get('historical_analyses', len(snapshot.historical_analyses))}`",
        f"- **Earnings Call Transcripts/Notes:** `{counts.get('earnings_calls', len(snapshot.earnings_calls))}`",
        f"- **News & Curated References:** `{counts.get('news_items', len(snapshot.news))}` (YouTube Mentions: `{len(snapshot.youtube_mentions)}`)",
        f"- **User & Vault Notes (All Retained):** `{counts.get('user_notes', len(snapshot.notes))}`",
        "Large source families are split into numbered `-part-` files; read every part for complete coverage.",
        f"- **Active Vault Thesis / Position Review / Promise Ledger:** `{'Active' if snapshot.active_thesis else 'None'}` / `{'Loaded' if snapshot.position_review else 'None'}` / `{'Loaded' if snapshot.promise_scores else 'None'}`",
        "",
        "---",
        "",
        "## 1. System Role & Scope Invariant",
        f"This Notebook serves exclusively as a **Research Companion** for {snapshot.ticker}.",
        "- **What this Notebook does:** Deep-dives into company fundamentals, audits valuation & reverse DCF growth assumptions, interrogates insider buying/selling, evaluates macro headwinds, and provides grounded citations against SEC filings and earnings notes.",
        "- **What this Notebook NEVER does:** It does not trigger automated buy/sell orders, generate podcast audio, broadcast alerts to Discord, or modify the live conviction score of the Trinity Wealth Engine.",
        "",
        "## 2. Recommended Research Questions",
        f"1. *'What are the core drivers behind the current investment stance for {snapshot.ticker}?'*",
        "2. *'What implied revenue growth and operating margin is the current stock price discounting according to the Reverse DCF?'*",
        "3. *'Are there recent Form 4 insider transactions, and what is the net insider conviction score?'*",
        "4. *'How do the company operating KPIs compare against sector peers and historical medians?'*",
        "5. *'What specific falsifiers or invalidation triggers would break our core thesis?'*",
        "6. *'What did management emphasize in the latest earnings call regarding guidance and capex?'*",
        "",
        "## 3. Data Inventory & Evidence Sources",
        "| Document Part | Description | Status |",
        "| :--- | :--- | :--- |",
        f"| **01-latest-analysis.md** | 4-Pillar Scorecard, Forward & Reverse DCF, Tactical Setup, Active Thesis, Position Review | {'Available' if snapshot.latest_analysis else 'Missing'} |",
        f"| **02-analysis-history.md** | Chronological analysis sidecars and rating evolutions | {len(snapshot.historical_analyses)} records |",
        f"| **03-financials.md** | Financial statements, SEC 10-K/10-Q, Sloan/DuPont Forensics, 3Y Trajectory | {'Available' if snapshot.sec_financials or snapshot.financials or snapshot.latest_analysis else 'Unavailable'} |",
        f"| **04-insider-ownership.md** | Form 4 transactions, SQLite 180D insider intelligence, ownership structure | {'Available' if snapshot.sec_insider_trades or snapshot.insider_db or snapshot.latest_analysis else 'Unavailable'} |",
        f"| **05-earnings-calls.md** | Earnings call notes, guidance takeaways, transcripts, runs & 8Q Promise Credibility | {'Available' if (snapshot.earnings_calls or snapshot.promise_scores or snapshot.raw_transcripts or snapshot.earnings_call_runs) else '0 records'} ({len(snapshot.earnings_calls)} notes) |",
        f"| **06-news.md** | Curated news funnel, why-it-matters impact analysis, and YouTube mentions | {len(snapshot.news)} news / {len(snapshot.youtube_mentions)} video |",
        f"| **07-market-derivatives.md** | Analyst consensus, estimates/catalysts, FINRA shortvol, options & Max Pain | {'Available' if snapshot.options_chain or snapshot.max_pain or snapshot.put_call_ratios or snapshot.consensus or snapshot.analyst_context or snapshot.finra_shortvol or snapshot.estimate_records or snapshot.catalyst_ledger or snapshot.latest_analysis else 'Unavailable'} |",
        f"| **08-price-and-notes.md** | OHLCV technicals, all retained notes, PIT ledger, DCF history, Thesis history & Roundtable | {'Available' if snapshot.ohlcv_summary or snapshot.portfolio_holding or snapshot.watchlist_item or snapshot.notes or snapshot.analysis_note_content or snapshot.latest_analysis or snapshot.pit_ledger or snapshot.dcf_evaluations or snapshot.thesis_history or snapshot.roundtable_sessions else 'Empty'} |",
        "| **09-structured-appendix.md** | Machine-readable JSON data payload | Loaded |",
        f"- **Guru Roundtable Parity Context:** Portfolio Overview `{'Loaded' if snapshot.portfolio_overview else 'None'}` | Investor Essence/Policy `{'Loaded' if snapshot.investor_essence_context else 'None'}` | Live Macro `{'Loaded' if snapshot.macro_context else 'None'}` | Daily Digest `{'Loaded' if snapshot.daily_digest else 'None'}` | Weekly Digest `{'Loaded' if snapshot.weekly_digest else 'None'}` | Roundtable Sessions `{len(snapshot.roundtable_sessions)}`",
        "",
    ]

    if warnings:
        lines.append("## 4. Warnings & Data Gaps")
        for w in warnings:
            lines.append(f"- ⚠️ {w}")
        lines.append("")

    return "\n".join(lines)
