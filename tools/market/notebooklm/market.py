"""News, analysts, options, price and the structured appendix."""
from __future__ import annotations

import json
import re
from decimal import Decimal
from typing import Any, Dict, List, Optional

from application.equity.notebooklm_export_ports import EquityCorpusSnapshot
from core.equity_analytics.earnings_bridge import eps_beats
from schemas.analysis_fields import fields_of_detail
from tools.market.notebooklm.shared import _currency_prefix, _fmt_num, _is_finite_num, _pick, _present


def _compact_options_chain(opt: Any) -> Optional[Dict[str, Any]]:
    """Enrich options chain payload with expiry counts while retaining full contracts."""
    if not isinstance(opt, dict) or not opt:
        return None
    contracts = opt.get("contracts") if isinstance(opt.get("contracts"), list) else []
    expiries = sorted({str(c.get("expiry") or "") for c in contracts if isinstance(c, dict) and c.get("expiry")})
    expiry_counts: Dict[str, int] = {}
    for c in contracts:
        if isinstance(c, dict) and c.get("expiry"):
            ex = str(c["expiry"])
            expiry_counts[ex] = expiry_counts.get(ex, 0) + 1
    out = dict(opt)
    out["contracts"] = contracts
    out["contract_count"] = len(contracts)
    out["expiries"] = expiries
    out["contracts_by_expiry"] = expiry_counts
    return out


def format_news_and_references(snapshot: EquityCorpusSnapshot) -> str:
    """Part 06: Curated News Funnel, Why-It-Matters Analysis, and YouTube Mentions."""
    yt_mentions = snapshot.youtube_mentions or []
    lines = [
        f"# {snapshot.ticker} Curated News, Video Takeaways & Narrative Evidence",
        "",
        f"- **Total News Items:** `{len(snapshot.news)}`",
        f"- **YouTube / Video Mentions:** `{len(yt_mentions)}`",
        "",
    ]

    if not snapshot.news and not yt_mentions:
        lines.append("No news items or video mentions stored in vault or cache.")
        return "\n".join(lines)

    if snapshot.news:
        lines.append("## 1. Curated News & Digest Intelligence")
        for idx, item in enumerate(snapshot.news, start=1):
            headline = item.get("thai_headline") or item.get("headline") or item.get("title", "News Headline")
            published = item.get("published_at") or item.get("date", "N/A")
            source = item.get("publisher") or item.get("source", "N/A")
            url = item.get("article_url") or item.get("link") or item.get("url", "N/A")
            summary = item.get("summary") or item.get("snippet") or item.get("what_happened") or "No summary provided."

            lines.extend([
                f"### {idx}. {headline}",
                f"- **Published:** `{published}`"
                + (f" (Age: `{item.get('age_hours')}h` | Freshness: `{item.get('freshness_reason')}`)" if item.get("age_hours") is not None or item.get("freshness_reason") else "")
                + (" [STALE]" if item.get("is_stale") else ""),
                f"- **Source:** `{source}`",
                f"- **URL:** {url}",
            ])
            if item.get("category") or item.get("thesis_signal") or item.get("impact_type"):
                lines.append(
                    f"- **Signal & Impact:** Category=`{item.get('category', 'N/A')}` | Thesis Signal=`{item.get('thesis_signal', 'N/A')}` | "
                    f"Impact Type=`{item.get('impact_type', 'N/A')}` | Macro=`{item.get('macro_impact_score', 'N/A')}/10` | Asset=`{item.get('asset_impact_score', 'N/A')}/10`"
                )
            lines.append(f"- **Summary:** {summary}")
            if item.get("why_it_matters"):
                lines.append(f"- **Why It Matters:** {item['why_it_matters']}")
            if item.get("portfolio_impact_note"):
                lines.append(f"- **Portfolio Impact Note:** {item['portfolio_impact_note']}")
            if item.get("youtube_corroboration"):
                lines.append(f"- **YouTube Corroboration:** `{item['youtube_corroboration']}`")
            lines.append("")

    if yt_mentions:
        lines.append("## 2. YouTube & Analyst Video Mentions")
        for idx, ym in enumerate(yt_mentions, start=1):
            if not isinstance(ym, dict):
                continue
            ym_title = ym.get("thai_title") or ym.get("title") or "Video Highlight"
            tickers_list = ym.get("mentioned_tickers") or []
            tickers_part = f" | **Tickers:** `{', '.join(str(t) for t in tickers_list)}`" if tickers_list else ""
            lines.extend([
                f"### {idx}. {ym_title} ({ym.get('channel', 'YouTube')})",
                f"- **Published:** `{ym.get('published_at', 'N/A')}` | **Alignment with News:** `{ym.get('alignment_with_news', 'unknown')}`{tickers_part}"
                + (f" — {ym['alignment_note']}" if ym.get("alignment_note") else ""),
            ])
            for kt in (ym.get("key_takeaways") or []):
                lines.append(f"  - {kt}")
            lines.append("")

    return "\n".join(lines)


def _add_consensus(
    snapshot: EquityCorpusSnapshot, lines: List[str], cons: Dict[str, Any], rev_dcf: Dict[str, Any], ccy: str,
) -> None:
    ratings_raw = cons.get("ratings")
    consensus_stance = "N/A"
    analyst_count = "N/A"
    if isinstance(ratings_raw, dict):
        consensus_stance = ratings_raw.get("consensus", "N/A")
        analyst_count = ratings_raw.get("analyst_count", "N/A")
    elif isinstance(ratings_raw, str):
        m_stance = re.search(r"consensus=['\"]?([^,'\"\)]+)", ratings_raw)
        if m_stance:
            consensus_stance = m_stance.group(1)
        m_count = re.search(r"analyst_count=(\d+)", ratings_raw)
        if m_count:
            analyst_count = m_count.group(1)

    mean_target = cons.get("target_mean") or rev_dcf.get("consensus_target_price") or "N/A"
    high_target = cons.get("target_high") or rev_dcf.get("consensus_target_high") or "N/A"
    low_target = cons.get("target_low") or rev_dcf.get("consensus_target_low") or "N/A"
    if analyst_count == "N/A":
        analyst_count = cons.get("num_analysts") or rev_dcf.get("analyst_count") or "N/A"

    raw_up = cons.get("upcoming_earnings")
    up_earnings = (
        raw_up if isinstance(raw_up, list)
        else ([raw_up] if isinstance(raw_up, dict) else [])
    )
    surprise_hist = cons.get("surprise_history") if isinstance(cons.get("surprise_history"), list) else []

    if mean_target != "N/A" or consensus_stance != "N/A" or up_earnings or surprise_hist:
        lines.extend([
            "## 1. Wall Street Consensus",
            f"- **Consensus Stance:** `{consensus_stance}`",
            f"- **Mean Target Price:** `{ccy}{mean_target}`",
            f"- **High Target Price:** `{ccy}{high_target}`",
            f"- **Low Target Price:** `{ccy}{low_target}`",
            f"- **Total Analysts:** `{analyst_count}`",
        ])
        if cons.get("coverage_status"):
            lines.append(f"- **Coverage Status:** `{cons.get('coverage_status')}` (Source: `{cons.get('source', 'N/A')}`)")
        if cons.get("source_as_of") or (snapshot.analyst_context or {}).get("source_as_of"):
            lines.append(
                f"- **Consensus As-Of:** `{cons.get('source_as_of') or (snapshot.analyst_context or {}).get('source_as_of')}`"
            )
        if up_earnings:
            lines.extend([
                "",
                "### Upcoming Earnings Consensus Schedule",
                "| Earnings Date | Date Status | Report Time | Consensus EPS | Estimate Count |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ])
            for ue in up_earnings:
                if isinstance(ue, dict):
                    lines.append(
                        f"| `{ue.get('earnings_date', 'N/A')}` | `{ue.get('date_status', 'N/A')}` | "
                        f"`{ue.get('report_time', 'N/A')}` | `{_fmt_num(ue.get('consensus_eps'), prefix=ccy)}` | "
                        f"`{ue.get('estimate_count', 'N/A')}` |"
                    )
        if surprise_hist:
            lines.extend([
                "",
                "### Historical EPS Surprise Log",
                "| Fiscal Quarter End | Date Reported | Actual EPS | Consensus EPS | Surprise % |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ])
            for sh in surprise_hist:
                if isinstance(sh, dict):
                    lines.append(
                        f"| `{sh.get('fiscal_quarter_end', 'N/A')}` | `{sh.get('date_reported') or 'N/A'}` | "
                        f"`{_fmt_num(sh.get('eps'), prefix=ccy)}` | `{_fmt_num(sh.get('consensus_eps'), prefix=ccy)}` | "
                        f"`{_fmt_num(sh.get('surprise_pct'), suffix='%')}` |"
                    )
        lines.append("")


def _add_max_pain(lines: List[str], mp: Dict[str, Any], pcr: Dict[str, Any], ccy: str) -> None:
    if mp or pcr:
        mp_strike = mp.get("strike") if mp.get("strike") is not None else mp.get("max_pain_strike", "N/A")
        call_oi = pcr.get("call_open_interest") if pcr.get("call_open_interest") is not None else mp.get("total_call_oi")
        put_oi = pcr.get("put_open_interest") if pcr.get("put_open_interest") is not None else mp.get("total_put_oi")
        oi_ratio = pcr.get("oi_ratio") if pcr.get("oi_ratio") is not None else mp.get("pcr", "N/A")
        lines.extend([
            "## 2. Max Pain & Put/Call Ratios",
            f"- **Target Expiry:** `{mp.get('expiry') or pcr.get('expiry', 'N/A')}` | **Max Pain Strike:** `{_fmt_num(mp_strike, prefix=ccy)}`",
            f"- **Spot Price:** `{_fmt_num(mp.get('spot_price'), prefix=ccy)}` | **Distance from Spot:** `{_fmt_num(mp.get('distance_from_spot'), prefix=ccy)}` (`{_fmt_num(mp.get('distance_pct'), suffix='%')}`)",
            f"- **Total Call OI:** `{_fmt_num(call_oi, fmt=',.0f')}` | **Total Put OI:** `{_fmt_num(put_oi, fmt=',.0f')}` | **Put/Call OI Ratio:** `{_fmt_num(oi_ratio)}`",
        ])
        if pcr and (pcr.get("call_volume") is not None or pcr.get("put_volume") is not None):
            lines.append(
                f"- **Options Volume:** Call `{_fmt_num(pcr.get('call_volume'), fmt=',.0f')}` | Put `{_fmt_num(pcr.get('put_volume'), fmt=',.0f')}` | **Put/Call Volume Ratio:** `{_fmt_num(pcr.get('volume_ratio'))}`"
            )
        if mp.get("minimum_theoretical_payout") is not None:
            lines.append(
                f"- **Minimum Theoretical Payout at Max Pain:** `{_fmt_num(mp.get('minimum_theoretical_payout'), fmt=',.0f', prefix=ccy)}` (Candidates: `{mp.get('candidate_count', 'N/A')}`)"
            )
        mp_by_exp = mp.get("by_expiry") if isinstance(mp.get("by_expiry"), list) else []
        pcr_by_exp = pcr.get("by_expiry") if isinstance(pcr.get("by_expiry"), list) else []
        if mp_by_exp or pcr_by_exp:
            lines.extend([
                "",
                "### Multi-Expiry Max Pain & Put/Call Ratios",
                "| Expiry | Max Pain Strike | Distance % | Call OI | Put OI | OI Ratio | Vol Ratio |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            pcr_exp_map = {str(x.get("expiry") or ""): x for x in pcr_by_exp if isinstance(x, dict)}
            mp_exp_map = {str(x.get("expiry") or ""): x for x in mp_by_exp if isinstance(x, dict)}
            all_exps = sorted({*mp_exp_map.keys(), *pcr_exp_map.keys()} - {""})
            for ex in all_exps:
                mpx = mp_exp_map.get(ex, {})
                pcrx = pcr_exp_map.get(ex, {})
                lines.append(
                    f"| `{ex}` | `{_fmt_num(_pick(mpx, 'strike', 'max_pain_strike'), prefix=ccy)}` | "
                    f"`{_fmt_num(mpx.get('distance_pct'), suffix='%')}` | "
                    f"`{_fmt_num(pcrx.get('call_open_interest'), fmt=',.0f')}` | "
                    f"`{_fmt_num(pcrx.get('put_open_interest'), fmt=',.0f')}` | "
                    f"`{_fmt_num(pcrx.get('oi_ratio'))}` | `{_fmt_num(pcrx.get('volume_ratio'))}` |"
                )
        lines.append("")


def _add_options_chain(lines: List[str], opt: Dict[str, Any], ccy: str) -> None:
    if opt:
        contracts = opt.get("contracts") if isinstance(opt.get("contracts"), list) else []
        expiries = sorted(
            {str(c.get("expiry") or "") for c in contracts if isinstance(c, dict) and c.get("expiry")}
            or {str(e) for e in (opt.get("expiries") or []) if e}
        )
        nearest_expiry = opt.get("expiration_date") or (expiries[0] if expiries else "N/A")
        expiry_line = (
            f"`{nearest_expiry}` ({len(expiries)} expiries tracked: {', '.join(expiries)})"
            if expiries
            else f"`{nearest_expiry}`"
        )
        contract_total = len(contracts) if contracts else opt.get("contract_count", 0)
        lines.extend([
            "## 3. Delayed Options Chain Summary",
            f"- **Nearest Expiration Date:** {expiry_line}",
            f"- **Underlying Spot Price:** `{_fmt_num(opt.get('underlying_price'), prefix=ccy)}` | **IV 30-Day Metric:** `{opt.get('iv30_decimal', 'N/A')}`",
            f"- **Total Contracts Listed:** `{contract_total}` | **Source:** `{opt.get('source', 'N/A')}` (Fetched: `{opt.get('fetched_at', 'N/A')}` | Stale: `{opt.get('is_stale', False)}`)",
            "",
        ])
        if contracts:
            by_exp: Dict[str, Dict[str, Any]] = {}
            for c in contracts:
                if not isinstance(c, dict):
                    continue
                ex = str(c.get("expiry") or "Unknown")
                side = str(c.get("side") or "").lower()
                bucket = by_exp.setdefault(
                    ex,
                    {"calls": 0, "puts": 0, "call_oi": 0, "put_oi": 0, "call_vol": 0, "put_vol": 0},
                )
                oi = int(c.get("open_interest") or 0)
                vol = int(c.get("volume") or 0)
                if side.startswith("c"):
                    bucket["calls"] += 1
                    bucket["call_oi"] += oi
                    bucket["call_vol"] += vol
                elif side.startswith("p"):
                    bucket["puts"] += 1
                    bucket["put_oi"] += oi
                    bucket["put_vol"] += vol
            if by_exp:
                lines.extend([
                    "### Options Chain Breakdown by Expiry",
                    "| Expiry | Calls | Puts | Call OI | Put OI | Call Vol | Put Vol |",
                    "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
                ])
                for ex in sorted(by_exp.keys()):
                    b = by_exp[ex]
                    lines.append(
                        f"| `{ex}` | `{b['calls']}` | `{b['puts']}` | "
                        f"`{b['call_oi']:,}` | `{b['put_oi']:,}` | `{b['call_vol']:,}` | `{b['put_vol']:,}` |"
                    )
                lines.append("")

            ranked_contracts = sorted(
                (c for c in contracts if isinstance(c, dict)),
                key=lambda c: (int(c.get("open_interest") or 0), int(c.get("volume") or 0)),
                reverse=True,
            )
            if ranked_contracts:
                lines.extend([
                    "### Key Options Contracts (Strikes, OI, Volume, IV & Greeks)",
                    "| Expiry | Side | Strike | Bid / Ask | Last | OI | Vol | IV | Delta | Gamma | Theta | Vega |",
                    "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
                ])
                for c in ranked_contracts:
                    bid_s = _fmt_num(c.get("bid"), prefix=ccy, default="—")
                    ask_s = _fmt_num(c.get("ask"), prefix=ccy, default="—")
                    lines.append(
                        f"| `{c.get('expiry', 'N/A')}` | `{c.get('side', 'N/A')}` | "
                        f"`{_fmt_num(c.get('strike'), prefix=ccy)}` | `{bid_s}/{ask_s}` | "
                        f"`{_fmt_num(c.get('last_price'), prefix=ccy)}` | `{int(c.get('open_interest') or 0):,}` | "
                        f"`{int(c.get('volume') or 0):,}` | `{_fmt_num(c.get('implied_volatility'), fmt='.3f')}` | "
                        f"`{_fmt_num(c.get('delta'), fmt='.3f')}` | `{_fmt_num(c.get('gamma'), fmt='.4f')}` | "
                        f"`{_fmt_num(c.get('theta'), fmt='.4f')}` | `{_fmt_num(c.get('vega'), fmt='.4f')}` |"
                    )
                lines.append("")


def _add_analyst_history(snapshot: EquityCorpusSnapshot, lines: List[str], ccy: str) -> None:
    ac = snapshot.analyst_context or {}
    e_hist = ac.get("earnings_history") or []
    if ac:
        lines.extend([
            "## 4. Wall Street Earnings Track Record & Revisions Context",
            f"- **Source As-Of:** `{ac.get('source_as_of', 'N/A')}` | **Next Earnings Date:** `{ac.get('next_earnings_date', 'N/A')}`",
            f"- **Consensus Mean / Low / High:** `{ccy}{ac.get('target_mean', 'N/A')}` / `{ccy}{ac.get('target_low', 'N/A')}` / `{ccy}{ac.get('target_high', 'N/A')}` (Analysts: `{ac.get('num_analysts', 'N/A')}`)",
        ])
        if isinstance(e_hist, list) and e_hist:
            upcoming = sum(
                not _is_finite_num(eh.get("eps_actual", eh.get("actual")))
                and _is_finite_num(eh.get("eps_estimate", eh.get("estimate")))
                for eh in e_hist if isinstance(eh, dict)
            )
            beats, compared = eps_beats(e_hist)
            if compared > 0:
                beat_pct = Decimal(100 * beats) / compared
                up_part = f" | Upcoming Estimates: `{upcoming}`" if upcoming else ""
                lines.append(
                    f"- **EPS Beat Track Record:** `{beats}/{compared}` quarters beat (`{beat_pct:.0f}%`){up_part}"
                )
            lines.extend([
                "",
                "| Period / Date | EPS Actual | EPS Estimate | Surprise % |",
                "| :--- | :--- | :--- | :--- |",
            ])
            for eh in e_hist:
                if isinstance(eh, dict):
                    act_v = eh.get("eps_actual", eh.get("actual"))
                    est_v = eh.get("eps_estimate", eh.get("estimate"))
                    surp_v = eh.get("surprise_pct", eh.get("surprisePercent"))
                    if surp_v is None and _is_finite_num(act_v) and _is_finite_num(est_v) and float(est_v) != 0.0:
                        surp_v = round(((float(act_v) - float(est_v)) / abs(float(est_v))) * 100.0, 2)
                    surp_str = f"{float(surp_v):.2f}%" if _is_finite_num(surp_v) else "N/A"
                    period_lbl = eh.get("period") or eh.get("quarter") or eh.get("date_str") or eh.get("date") or "N/A"
                    lines.append(
                        f"| `{period_lbl}` | "
                        f"`{act_v if act_v is not None else 'N/A'}` | "
                        f"`{est_v if est_v is not None else 'N/A'}` | "
                        f"`{surp_str}` |"
                    )
        lines.append("")


def _add_short_volume(snapshot: EquityCorpusSnapshot, lines: List[str]) -> None:
    if snapshot.finra_shortvol and isinstance(snapshot.finra_shortvol, dict):
        sv = snapshot.finra_shortvol
        sv_date = _present(_pick(sv, "report_date", "trade_date"))
        sv_short = sv.get("short_volume")
        sv_total = _pick(sv, "finra_reported_total_volume", "total_volume")
        sv_exempt = _present(sv.get("short_exempt_volume"))
        sv_pct = sv.get("short_pct")
        if sv_pct is not None and _is_finite_num(sv_pct):
            ratio_disp = f"{float(sv_pct):.2f}%"
        elif sv.get("short_volume_ratio") is not None and _is_finite_num(sv.get("short_volume_ratio")):
            raw_r = float(sv["short_volume_ratio"])
            ratio_disp = f"{(raw_r * 100.0 if abs(raw_r) <= 1.0 else raw_r):.2f}%"
        elif _is_finite_num(sv_short) and _is_finite_num(sv_total) and float(sv_total) > 0:
            ratio_disp = f"{(100.0 * float(sv_short) / float(sv_total)):.2f}%"
        else:
            ratio_disp = "N/A"
        lines.extend([
            "## 5. FINRA Daily Short Volume",
            f"- **Report / Trade Date:** `{sv_date}` | **Short Ratio:** `{ratio_disp}`",
            f"- **Short Volume:** `{_present(sv_short)}` | **Total Volume:** `{_present(sv_total)}` | **Short Exempt:** `{sv_exempt}`",
            "",
        ])


def _add_estimate_records(snapshot: EquityCorpusSnapshot, lines: List[str]) -> None:
    if snapshot.estimate_records:
        lines.extend([
            "## 6. Institutional Estimate Revisions Ledger",
            "| Estimate ID | Prior ID | Fiscal Period | Metric | Type | Value | Unit | Available At (UTC) | Source | Source Rev | Approved By | Payload |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for rec in snapshot.estimate_records:
            if isinstance(rec, dict):
                payload_val = rec.get("payload")
                payload_str = json.dumps(payload_val, ensure_ascii=False, default=str) if payload_val is not None else "N/A"
                lines.append(
                    f"| `{_present(rec.get('estimate_id'))}` | `{_present(rec.get('prior_record_id'), '-')}` | "
                    f"`{_present(rec.get('fiscal_period'))}` | `{_present(rec.get('metric_name'))}` | "
                    f"`{_present(rec.get('estimate_type'))}` | `{_present(rec.get('value_decimal_text'))}` | "
                    f"`{rec.get('unit', '')}` | `{_present(rec.get('available_at_utc'))}` | "
                    f"`{_present(rec.get('source_id'))}` | `{_present(rec.get('source_revision'), '-')}` | "
                    f"`{_present(rec.get('approved_by_subject_id'), '-')}` | `{payload_str}` |"
                )
        lines.append("")


def _add_catalysts(snapshot: EquityCorpusSnapshot, lines: List[str]) -> None:
    if snapshot.catalyst_ledger and isinstance(snapshot.catalyst_ledger, dict):
        cats = snapshot.catalyst_ledger.get("catalysts") or []
        asses = snapshot.catalyst_ledger.get("assessments") or []
        if cats or asses:
            lines.append("## 7. Corporate Catalyst & Assessment Ledger")
            if cats:
                lines.extend([
                    "| Catalyst ID | Event | Expected Date | Observed Date | Revision | Prior Rev | Linked Claim | Source ID | Payload |",
                    "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
                ])
                for c in cats:
                    if isinstance(c, dict):
                        c_payload = json.dumps(c["payload"], ensure_ascii=False, default=str) if c.get("payload") is not None else "N/A"
                        lines.append(
                            f"| `{_present(c.get('catalyst_id'))}` | {_present(c.get('event_name'))} | "
                            f"`{_present(c.get('expected_date'))}` | `{_present(c.get('observed_date'), '—')}` | "
                            f"`{_present(c.get('revision', c.get('revision_number')), 1)}` | "
                            f"`{_present(c.get('prior_revision'), '-')}` | `{_present(c.get('linked_claim_id'), '-')}` | "
                            f"`{_present(c.get('source_id'), '-')}` | `{c_payload}` |"
                        )
            for a in asses:
                if isinstance(a, dict):
                    a_payload = f" | Payload: `{json.dumps(a['payload'], ensure_ascii=False, default=str)}`" if a.get("payload") is not None else ""
                    lines.append(
                        f"- **Assessment (`{a.get('catalyst_id', '')}` by `{_present(a.get('reviewer_subject_id'))}` @ `{a.get('recorded_at_utc', '')}`):** {a.get('assessment_text', '')}{a_payload}"
                    )
            lines.append("")


def format_market_derivatives(snapshot: EquityCorpusSnapshot) -> str:
    """Part 07: Market Derivatives, Options & Consensus."""
    lines = [
        f"# {snapshot.ticker} Derivatives & Consensus Telemetry",
        "",
    ]

    cons = snapshot.consensus or {}
    opt = snapshot.options_chain or {}
    mp = snapshot.max_pain or {}
    pcr = snapshot.put_call_ratios or {}
    rev_dcf = fields_of_detail(snapshot.latest_analysis).section("reverse_dcf_result")
    ccy = _currency_prefix(snapshot)

    # 1. Consensus Resolution & Upcoming/Surprise Earnings
    _add_consensus(snapshot, lines, cons, rev_dcf, ccy)
    _add_max_pain(lines, mp, pcr, ccy)
    _add_options_chain(lines, opt, ccy)
    _add_analyst_history(snapshot, lines, ccy)
    _add_short_volume(snapshot, lines)
    _add_estimate_records(snapshot, lines)
    _add_catalysts(snapshot, lines)

    if len(lines) <= 2:
        lines.append("No market derivatives or consensus records available.")

    return "\n".join(lines)


def format_price_and_notes(snapshot: EquityCorpusSnapshot) -> str:
    """Part 08: OHLCV Telemetry & User Notes."""
    lines = [
        f"# {snapshot.ticker} Market Price Telemetry & User Vault Notes",
        "",
    ]

    ohlcv = snapshot.ohlcv_summary
    quant = fields_of_detail(snapshot.latest_analysis)
    tactical = quant.section("tactical_setup")
    ccy = _currency_prefix(snapshot)

    lines.append("## 1. Market Price Telemetry")
    if ohlcv:
        lines.extend([
            f"- **Analysis Close Price:** `{ccy}{_present(ohlcv.get('analysis_price', ohlcv.get('current_price')))}` (as of `{ohlcv.get('analysis_price_as_of', 'N/A')}`)",
            f"- **Price Source:** `{ohlcv.get('price_source', 'N/A')}`",
            f"- **Latest OHLCV Date:** `{ohlcv.get('latest_ohlcv_date', 'N/A')}`",
            f"- **Session Status:** `{ohlcv.get('market_session_status', 'N/A')}`",
            f"- **Sync Status:** `{ohlcv.get('price_sync_status', 'fresh')}`",
            f"- **Freshness / Missing Sessions:** `{ohlcv.get('freshness_status', 'N/A')}` (missing: `{ohlcv.get('missing_trading_sessions', 0)}`)",
        ])
        if ohlcv.get("price_change") is not None or ohlcv.get("price_change_pct") is not None:
            lines.append(
                f"- **Price Change:** `{ohlcv.get('price_change', 'N/A')}` (`{ohlcv.get('price_change_pct', 'N/A')}%`)"
            )
        if ohlcv.get("week52_high") is not None or ohlcv.get("week52_low") is not None:
            lines.append(
                f"- **52-Week Range:** Low `{ccy}{ohlcv.get('week52_low', 'N/A')}` — High `{ccy}{ohlcv.get('week52_high', 'N/A')}` "
                f"(Coverage: `{ohlcv.get('week52_coverage_calendar_days', 0)}` days)"
            )
        if ohlcv.get("bar_count") is not None or ohlcv.get("requested_range") is not None:
            lines.append(
                f"- **Cached OHLCV Series:** `{ohlcv.get('bar_count', 0)}` bars (Range: `{ohlcv.get('requested_range', '-')}`, Interval: `{ohlcv.get('interval', '-')}`)"
            )
        pivots = ohlcv.get("pivot_levels")
        if isinstance(pivots, dict) and pivots:
            piv_bits = ", ".join(f"{pk}=`{ccy}{pv}`" for pk, pv in pivots.items() if pv is not None)
            if piv_bits:
                lines.append(f"- **Pivot Levels ({ohlcv.get('pivot_period', 'monthly')}):** {piv_bits}")
        lc = ohlcv.get("latest_candle")
        if isinstance(lc, dict) and lc:
            lines.append(
                f"- **Latest Candle OHLCV:** O=`{ccy}{lc.get('open', 'N/A')}`, H=`{ccy}{lc.get('high', 'N/A')}`, "
                f"L=`{ccy}{lc.get('low', 'N/A')}`, C=`{ccy}{lc.get('close', 'N/A')}`, Vol=`{lc.get('volume', 'N/A')}`"
            )
        lines.append("")
    if quant:
        price = quant.get("raw_analysis_price", tactical.get("current_price", "N/A"))
        lines.extend([
            f"- **Analysis Price:** `{ccy}{price}`",
            f"- **50-Day Moving Average (SMA 50):** `{ccy}{tactical.get('sma_50', 'N/A')}`",
            f"- **200-Day Moving Average (SMA 200):** `{ccy}{tactical.get('sma_200', 'N/A')}`",
            f"- **14-Day ATR:** `{ccy}{tactical.get('atr_14', 'N/A')}`",
            f"- **Average Daily Trading Volume (ADTV):** `{_fmt_num(quant.get('adtv_local_currency'), prefix=ccy, default='N/A')}`",
            f"- **5-Year Price Percentile:** `{quant.get('price_percentile_5y', 'N/A')}%` (Z-score: `{quant.get('price_zscore_5y', 'N/A')}`)",
            f"- **Maximum Drawdown (MDD):** `{quant.get('mdd_pct', 'N/A')}%`",
            f"- **Beta:** `{quant.get('beta', 'N/A')}` | **Volatility:** `{quant.get('volatility_pct', 'N/A')}%` | **Amihud Illiquidity (20D):** `{quant.get('amihud_illiquidity_20d', 'N/A')}`",
            "",
        ])

    lines.extend([
        "## 2. Vault User Notes & Concept References (All Retained Dates)",
        f"Total user notes: {len(snapshot.notes)}",
        "",
    ])

    if not snapshot.notes:
        lines.append("No user notes linked to this symbol in the Vault.")
    else:
        for n in snapshot.notes:
            note_type = n.get("note_type") or n.get("folder") or "Vault"
            updated = n.get("updated_at") or n.get("as_of_date") or n.get("modified_at", "N/A")
            matched = n.get("matched_by")
            matched_str = f" | Matched by: `{matched}`" if matched else ""
            snippet_txt = n.get("snippet") or n.get("summary", "")
            full_body = str(n.get("full_body") or "").strip()
            lines.extend([
                f"- **{n.get('title', 'Note')}** (`{note_type}` | `{n.get('relative_path', n.get('folder', 'Vault'))}`)",
                f"  - Updated/Modified: `{updated}`{matched_str}",
                f"  - Snippet: {snippet_txt}",
            ])
            if full_body and full_body != str(snippet_txt).strip():
                lines.extend([
                    "",
                    full_body,
                ])
            lines.append("")

    if isinstance(snapshot.analysis_note_content, dict) and snapshot.analysis_note_content.get("content"):
        anc = snapshot.analysis_note_content
        lines.extend([
            "## 3. Latest Dated Analysis Note (Full Vault Document)",
            f"- **Title:** `{anc.get('title', 'Equity Analysis Note')}` (`{anc.get('relative_path', 'N/A')}`)",
            f"- **Updated At:** `{_present(anc.get('updated_at') or anc.get('modified_at') or anc.get('as_of_date'))}`",
            "",
            str(anc["content"]),
            "",
        ])

    if snapshot.pit_ledger and isinstance(snapshot.pit_ledger, (list, dict)):
        lines.extend([
            "## 4. Point-in-Time (PIT) Fundamentals Revision Ledger",
            "```json",
            json.dumps(snapshot.pit_ledger, indent=2, ensure_ascii=False, default=str),
            "```",
            "",
        ])

    if snapshot.dcf_evaluations:
        lines.extend([
            "## 5. Persisted DCF Evaluation History (SQLite Ledger)",
            "| Evaluated At | Verdict | Price | WACC % | Model / Basis |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ])
        for d in snapshot.dcf_evaluations:
            if isinstance(d, dict):
                lines.append(
                    f"| `{_present(d.get('evaluated_at'))}` | `{_present(d.get('valuation_verdict'))}` | "
                    f"`{_present(d.get('current_price_at_eval'))}` | `{_present(d.get('wacc_pct'))}` | "
                    f"`{_present(d.get('model_version'))}` (`{d.get('valuation_price_basis', '')}`) |"
                )
                if d.get("scenarios") is not None:
                    lines.append(f"  - *Scenarios:* `{json.dumps(d['scenarios'], ensure_ascii=False, default=str)}`")
        lines.append("")

    if snapshot.thesis_history:
        lines.append("## 6. Thesis Claim Version History")
        for th in snapshot.thesis_history:
            if isinstance(th, dict):
                lines.append(
                    f"- **`{th.get('claim_id', 'Claim')}` (v{th.get('version', 1)} | `{th.get('status', 'ACTIVE')}` | `{th.get('as_of_utc', '')}`):** "
                    f"{th.get('claim_statement', '')}"
                )
        lines.append("")

    if snapshot.roundtable_sessions:
        lines.append("## 7. Guru Roundtable Debate Sessions & Transcripts")
        for s in snapshot.roundtable_sessions:
            if not isinstance(s, dict):
                continue
            lines.append(
                f"### Session `{s.get('title') or s.get('session_id', 'N/A')}` "
                f"(Rating: `{_present(s.get('final_rating'))}` | Status: `{_present(s.get('status'))}` | Settlement: `{_present(s.get('settlement_status'))}`)"
            )
            if s.get("agenda_prompt"):
                lines.append(f"- **Agenda:** {s['agenda_prompt']}")
            if s.get("reflection_lesson"):
                lines.append(f"- **Reflection Lesson:** {s['reflection_lesson']}")
            if s.get("decision_playbook"):
                lines.extend([
                    "- **Decision Playbook:**",
                    "```json",
                    json.dumps(s["decision_playbook"], ensure_ascii=False, indent=2, default=str),
                    "```",
                ])
            if s.get("frozen_packet"):
                lines.extend([
                    "- **Frozen Context Packet:**",
                    "```json",
                    json.dumps(s["frozen_packet"], ensure_ascii=False, indent=2, default=str),
                    "```",
                ])
            for t in s.get("turns") or []:
                if isinstance(t, dict):
                    lines.append(
                        f"  - **{t.get('speaker_id', 'speaker')}** [`{t.get('round_stage', '')}` | `{t.get('stance_tag', '')}`]: {t.get('spoken_dialogue', '')}"
                    )
                    for b in t.get("evidence_bullets") or []:
                        lines.append(f"    - {b}")
            lines.append("")

    return "\n".join(lines)


def format_structured_appendix(snapshot: EquityCorpusSnapshot) -> str:
    """Part 09: Structured Mathematical Appendix (JSON)."""
    quant = fields_of_detail(snapshot.latest_analysis)
    resolved_insider = snapshot.insider_filings if snapshot.insider_filings is not None else snapshot.insider_db
    payload = {
        "ticker": snapshot.ticker,
        "market": snapshot.market,
        "snapshot_at": snapshot.snapshot_at,
        "metadata": snapshot.metadata,
        "latest_scorecard": quant.get("deterministic_scorecard"),
        "latest_dcf": {
            "reverse_dcf_result": quant.get("reverse_dcf_result"),
            "dcf_result": quant.get("dcf_result"),
        },
        "latest_tactical": quant.get("tactical_setup"),
        "valuation_targets": snapshot.valuation_targets,
        "ohlcv_summary": snapshot.ohlcv_summary,
        "consensus": snapshot.consensus,
        "max_pain": snapshot.max_pain,
        "put_call_ratios": snapshot.put_call_ratios,
        "options_chain_summary": _compact_options_chain(snapshot.options_chain),
        "weekly_digest": snapshot.weekly_digest,
        "thesis_history": snapshot.thesis_history,
        "pit_ledger": snapshot.pit_ledger,
        "dcf_evaluations": snapshot.dcf_evaluations,
        "estimate_records": snapshot.estimate_records,
        "catalyst_ledger": snapshot.catalyst_ledger,
        "roundtable_sessions": snapshot.roundtable_sessions,
        "earnings_call_runs": snapshot.earnings_call_runs,
        "raw_transcripts": snapshot.raw_transcripts,
        "finra_shortvol": snapshot.finra_shortvol,
        "financials": snapshot.financials,
        "historical_analyses": snapshot.historical_analyses,
        "earnings_calls": snapshot.earnings_calls,
        "news": snapshot.news,
        "notes": snapshot.notes,
        "analysis_note_content": snapshot.analysis_note_content,
        "sec_financials": snapshot.sec_financials,
        "sec_insider_trades": snapshot.sec_insider_trades,
        "analyst_context": snapshot.analyst_context,
        "insider_filings": resolved_insider,
        **(
            {"insider_db": snapshot.insider_db}
            if snapshot.insider_db is not None and snapshot.insider_db != resolved_insider
            else {}
        ),
        "portfolio_holding": snapshot.portfolio_holding,
        "holding_advisory": snapshot.holding_advisory,
        "watchlist_item": snapshot.watchlist_item,
        "portfolio_overview": snapshot.portfolio_overview,
        "investor_essence_context": snapshot.investor_essence_context,
        "macro_context": snapshot.macro_context,
        "daily_digest": snapshot.daily_digest,
        "active_thesis": snapshot.active_thesis,
        "thesis_pending_exceptions": snapshot.thesis_pending_exceptions,
        "position_review": snapshot.position_review,
        "promise_scores": snapshot.promise_scores,
        "youtube_mentions": snapshot.youtube_mentions,
        "latest_analysis": snapshot.latest_analysis,
    }
    return (
        f"# {snapshot.ticker} Structured Appendix\n\n"
        "```json\n"
        f"{json.dumps(payload, indent=2, ensure_ascii=False, default=str)}\n"
        "```\n"
    )
