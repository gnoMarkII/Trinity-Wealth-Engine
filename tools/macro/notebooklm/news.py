"""News, the news funnel and the digests."""
from __future__ import annotations

import json
from typing import Any, Dict, List

from application.macro.notebooklm_export_ports import MacroCorpusSnapshot
from tools.macro.notebooklm.shared import _as_dict, _clean_table_cell, _strip_html_for_markdown


def _format_funnel_source(item: Dict[str, Any]) -> str:
    """Resolve publisher/source across legacy and canonical News Funnel payloads."""
    direct = item.get("publisher") or item.get("source")
    if direct:
        return str(direct)
    sources = item.get("sources")
    if isinstance(sources, list) and sources:
        return ", ".join(str(s) for s in sources)
    return "N/A"


def _format_funnel_impact(item: Dict[str, Any]) -> str:
    """Format canonical macro/asset impact scores with fallback to legacy single score."""
    macro_s = item.get("macro_impact_score")
    asset_s = item.get("asset_impact_score")
    if macro_s is not None or asset_s is not None:
        return f"Macro {macro_s if macro_s is not None else 'N/A'}/10, Asset {asset_s if asset_s is not None else 'N/A'}/10"
    legacy = item.get("impact_score") if item.get("impact_score") is not None else item.get("impact")
    return str(legacy) if legacy is not None else "N/A"


def _format_daily_digest_lines(digest: Dict[str, Any]) -> List[str]:
    """Format @Digest payload supporting both canonical digest_service keys and legacy keys."""
    digest_items = digest.get("items") or []
    yt_highlights = digest.get("youtube_highlights") or []
    digest_date = digest.get("date") or digest.get("as_of") or "latest"
    digest_period = digest.get("period") or digest.get("digest_type") or "daily"

    lines = [
        f"## 1. Daily Intelligence Digest ({digest_date} | {digest_period})",
        f"- **Market Mood:** `{digest.get('market_mood', 'neutral')}` — {digest.get('market_mood_summary', 'N/A')}",
    ]
    if digest.get("generated_at"):
        lines.append(f"- **Generated At:** `{str(digest['generated_at'])[:19]}`")
    if digest.get("transmission_chain") or digest.get("macro_transmission"):
        chain = digest.get("transmission_chain") or digest.get("macro_transmission")
        lines.append(f"- **Macro-to-Portfolio Transmission Chain:** {chain}")
    focus_raw = digest.get("top_portfolio_focus")
    if focus_raw:
        if isinstance(focus_raw, list):
            focus_str = ", ".join(str(f) for f in focus_raw)
            lines.append(f"- **Top Portfolio Focus:** `{focus_str}`")
        else:
            lines.append(f"- **Top Portfolio Focus:** {focus_raw}")
    lines.append("")

    if digest_items:
        lines.append(f"### Curated High-Impact News & Transmission ({len(digest_items)})")
        for idx, item in enumerate(digest_items, 1):
            if not isinstance(item, dict):
                continue
            tickers = ", ".join(str(t) for t in (item.get("affected_tickers") or [])) or "Macro"
            sectors = ", ".join(str(s) for s in (item.get("affected_sectors") or []))
            macro_imp = item.get("macro_impact_score", "N/A")
            asset_imp = item.get("asset_impact_score", "N/A")
            headline = _strip_html_for_markdown(item.get("thai_headline") or item.get("headline") or item.get("title") or "Untitled")
            cat_or_impact = item.get("impact_type") or item.get("category") or "N/A"
            fresh_tag = f" [{item['freshness_label']}]" if item.get("freshness_label") else ""
            primary_link = item.get("link") or (
                item["links"][0] if isinstance(item.get("links"), list) and item["links"] else ""
            )
            link_part = f" | [Source Link]({primary_link})" if primary_link else ""
            horizon_part = f" | **Horizon:** `{item['time_horizon']}`" if item.get("time_horizon") else ""
            sector_part = f" | **Sectors:** `{sectors}`" if sectors else ""
            lines.extend([
                f"#### {idx}. {headline}{fresh_tag}",
                f"- **Source / Time:** `{item.get('source', 'N/A')}` | `{item.get('published_at', 'N/A')}` | **Tickers:** `{tickers}`{link_part}",
                f"- **Category / Signal:** `{cat_or_impact}` | **Thesis Signal:** `{item.get('thesis_signal', 'N/A')}` | **Macro Impact:** `{macro_imp}/10` | **Asset Impact:** `{asset_imp}/10`{horizon_part}{sector_part}",
            ])
            what_happened = item.get("what_happened") or item.get("summary")
            if what_happened:
                lines.append(f"- **What Happened:** {_strip_html_for_markdown(what_happened)}")
            if item.get("why_it_matters"):
                lines.append(f"- **Why It Matters:** {_strip_html_for_markdown(item['why_it_matters'])}")
            if item.get("portfolio_impact_note"):
                lines.append(f"- **Portfolio Impact:** {_strip_html_for_markdown(item['portfolio_impact_note'])}")
            if item.get("youtube_corroboration"):
                lines.append(f"- **YouTube Corroboration:** `{item['youtube_corroboration']}`")
            lines.append("")

    if yt_highlights:
        lines.append(f"### YouTube & Macro Channel Highlights ({len(yt_highlights)})")
        for idx, yh in enumerate(yt_highlights, 1):
            if not isinstance(yh, dict):
                continue
            align = yh.get("alignment_with_news", "unknown")
            yt_title = yh.get("thai_title") or yh.get("title") or "Untitled Video"
            yt_tickers = yh.get("mentioned_tickers") or yh.get("affected_tickers") or []
            tickers_str = ", ".join(str(t) for t in yt_tickers) or "Macro"
            lines.extend([
                f"#### {idx}. {yt_title} ({yh.get('channel', 'YouTube')})",
                f"- **Published / Tickers:** `{yh.get('published_at', 'N/A')}` | **Mentioned Tickers:** `{tickers_str}`",
                f"- **Alignment with News:** `{align}`"
                + (f" — {yh['alignment_note']}" if yh.get("alignment_note") else ""),
            ])
            if yh.get("key_takeaways"):
                for kt in yh["key_takeaways"]:
                    lines.append(f"  - {kt}")
            lines.append("")

    return lines


def _format_weekly_digest_lines(weekly: Dict[str, Any], section_num: int) -> List[str]:
    """Render full Weekly Macro & Portfolio Intelligence Digest without truncation."""
    from_d = weekly.get("from_date") or "N/A"
    to_d = weekly.get("to_date") or weekly.get("digest_id") or "N/A"
    lines: List[str] = [
        f"## {section_num}. Weekly Intelligence Digest ({from_d} to {to_d})",
        f"- **Generated At:** `{weekly.get('generated_at', 'N/A')}` | **Digest ID:** `{weekly.get('digest_id', 'N/A')}`",
    ]
    if weekly.get("portfolio_health_summary"):
        lines.append(f"- **Portfolio Health Summary:** {weekly['portfolio_health_summary']}")
    lines.append("")

    for heading, key in [
        ("Executive Themes", "executive_themes"),
        ("Consensus Narratives", "consensus_narratives"),
        ("Contrarian Views & Pitches", "contrarian_and_pitches"),
        ("Week-Ahead Checklist", "week_ahead_checklist"),
    ]:
        val = weekly.get(key)
        if not val:
            continue
        lines.append(f"### {heading}")
        if isinstance(val, list):
            for entry in val:
                lines.append(f"- {entry}")
        elif isinstance(val, dict):
            lines.append(f"```json\n{json.dumps(val, ensure_ascii=False, indent=2, default=str)}\n```")
        else:
            lines.append(str(val))
        lines.append("")

    p_matrix = weekly.get("portfolio_matrix") or []
    if isinstance(p_matrix, list) and p_matrix:
        lines.extend(["### Weekly Portfolio Matrix"])
        for pm in p_matrix:
            pmd = _as_dict(pm)
            if isinstance(pmd, dict):
                lines.append(f"- {json.dumps(pmd, ensure_ascii=False, default=str)}")
            else:
                lines.append(f"- {pm}")
        lines.append("")

    w_items = weekly.get("items") or []
    if w_items:
        lines.append(f"### Weekly News Items ({len(w_items)})")
        for idx, item in enumerate(w_items, 1):
            if not isinstance(item, dict):
                continue
            headline = _strip_html_for_markdown(item.get("thai_headline") or item.get("headline") or item.get("title") or "Untitled")
            tickers = ", ".join(str(t) for t in (item.get("affected_tickers") or [])) or "Macro"
            sig_bits = []
            if item.get("thesis_signal"):
                sig_bits.append(f"Signal={item['thesis_signal']}")
            if item.get("impact_type"):
                sig_bits.append(f"Impact={item['impact_type']}")
            if item.get("macro_impact_score") is not None or item.get("asset_impact_score") is not None:
                sig_bits.append(f"Macro={item.get('macro_impact_score', 'N/A')}/Asset={item.get('asset_impact_score', 'N/A')}")
            sig_str = f" | {' | '.join(sig_bits)}" if sig_bits else ""
            lines.append(
                f"#### {idx}. {headline} (`{item.get('source', 'N/A')}` | `{item.get('published_at', 'N/A')}` | Tickers: `{tickers}`{sig_str})"
            )
            what = item.get("what_happened") or item.get("summary")
            if what:
                lines.append(f"- **Summary:** {_strip_html_for_markdown(what)}")
            if item.get("why_it_matters"):
                lines.append(f"- **Why It Matters:** {_strip_html_for_markdown(item['why_it_matters'])}")
            if item.get("portfolio_impact_note"):
                lines.append(f"- **Portfolio Impact:** {_strip_html_for_markdown(item['portfolio_impact_note'])}")
            item_links = item.get("links") or ([item["link"]] if item.get("link") else [])
            if item_links:
                lines.append(f"- **Links:** {', '.join(str(u) for u in item_links)}")
        lines.append("")

    w_yt = weekly.get("youtube_highlights") or []
    if w_yt:
        lines.append(f"### Weekly YouTube Highlights ({len(w_yt)})")
        for idx, yh in enumerate(w_yt, 1):
            yhd = _as_dict(yh)
            if not isinstance(yhd, dict):
                continue
            yt_tks = ", ".join(str(t) for t in (yhd.get("mentioned_tickers") or yhd.get("tickers") or []))
            yt_tks_part = f" | Tickers: `{yt_tks}`" if yt_tks else ""
            yt_align = f" | Alignment: `{yhd['alignment_with_news']}`" if yhd.get("alignment_with_news") else ""
            lines.append(
                f"- **{idx}. {yhd.get('thai_title') or yhd.get('title') or 'Video'}** (`{yhd.get('channel', 'YouTube')}` | `{yhd.get('published_at', 'N/A')}`{yt_tks_part}{yt_align}): "
                + "; ".join(str(k) for k in (yhd.get("key_takeaways") or []))
            )
        lines.append("")

    return lines


def _add_pending_news(pending: Any, lines: List[str]) -> None:
    if pending:
        lines.extend([
            "| ID | Title | Source | Impact | Date | Evidence Summary |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for p in pending:
            ev_id = p.get("event_id") or p.get("id") or "N/A"
            title = _clean_table_cell(p.get("canonical_title") or p.get("original_title") or p.get("title") or "N/A")
            source = _clean_table_cell(_format_funnel_source(p))
            impact = _clean_table_cell(_format_funnel_impact(p))
            pub_date = p.get("published_at") or p.get("ingested_at") or p.get("date") or "N/A"
            ev_summary = _clean_table_cell(
                p.get("comprehensive_summary") or p.get("summary") or p.get("snippet") or "-",
                max_len=None,
            )
            lines.append(
                f"| `{ev_id}` | {title} | {source} | {impact} | {pub_date} | {ev_summary} |"
            )
        lines.append("")
    else:
        lines.append("*No pending news events in the funnel.*")
        lines.append("")


def _add_synthesized_news(synthesized: Any, lines: List[str]) -> None:
    if synthesized:
        for idx, s in enumerate(synthesized, 1):
            ev_id = s.get("event_id") or s.get("id") or f"syn_{idx}"
            title = _strip_html_for_markdown(s.get("canonical_title") or s.get("original_title") or s.get("title") or "Untitled Event")
            source = _format_funnel_source(s)
            impact = _format_funnel_impact(s)
            pub_date = s.get("synthesized_at") or s.get("published_at") or s.get("ingested_at") or "N/A"
            lines.extend([
                f"### {idx}. {title} (`{ev_id}`)",
                f"- **Source:** {source} | **Impact:** {impact} | **Timestamp:** `{pub_date}`",
            ])
            if s.get("affected_tickers"):
                lines.append(f"- **Affected Tickers:** {', '.join(str(t) for t in s['affected_tickers'])}")
            summary_body = (
                s.get("comprehensive_summary")
                or s.get("synthesis_report")
                or s.get("narrative")
                or s.get("summary")
                or s.get("snippet")
            )
            if summary_body:
                lines.append(f"- **Synthesis / Evidence:** {_strip_html_for_markdown(summary_body)}")
            if s.get("transmission_chain"):
                lines.append(f"- **Transmission Chain:** {s['transmission_chain']}")
            if s.get("links"):
                lines.append(f"- **Links:** {', '.join(str(u) for u in s['links'])}")
            lines.append("")
    else:
        lines.append("*No synthesized events currently stored in the funnel.*")
        lines.append("")


def _add_filtered_news(filtered: Any, lines: List[str]) -> None:
    if filtered:
        lines.extend([
            "| ID | Title | Filter Reason | Date |",
            "| :--- | :--- | :--- | :--- |",
        ])
        # C06 fix: Formats all filtered events without arbitrary truncation
        for f in filtered:
            ev_id = f.get("event_id") or f.get("id") or "N/A"
            title = _clean_table_cell(f.get("canonical_title") or f.get("original_title") or f.get("title") or "N/A")
            reason = (
                f.get("filter_reason")
                or f.get("rejection_reason")
                or f.get("triage_reasoning")
                or f.get("error_msg")
                or f.get("status")
                or "N/A"
            )
            if f.get("macro_impact_score") is not None or f.get("asset_impact_score") is not None:
                reason = f"{reason} ({_format_funnel_impact(f)})"
            pub_date = f.get("published_at") or f.get("ingested_at") or f.get("date") or "N/A"
            lines.append(
                f"| `{ev_id}` | {title} | {_clean_table_cell(reason)} | {pub_date} |"
            )
        lines.append("")
    else:
        lines.append("*No filtered events logged.*")
        lines.append("")


def _add_raw_candidates(lines: List[str], sec_no: int, raw_candidates: Any) -> None:
    if raw_candidates:
        lines.extend([
            f"## {sec_no + 1}. Pre-Gate Raw News Candidates ({len(raw_candidates)})",
            "| Title | Source | Category | Age / Freshness | Published At | Summary | URL |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for rc in raw_candidates:
            if not isinstance(rc, dict):
                continue
            rc_title = _clean_table_cell(rc.get("canonical_title") or rc.get("original_title") or rc.get("title") or "N/A")
            rc_src = _clean_table_cell(_format_funnel_source(rc))
            rc_cat = _clean_table_cell(rc.get("category") or rc.get("topic") or "-")
            rc_fresh = _clean_table_cell(
                rc.get("freshness_reason") or rc.get("freshness_label") or (f"{rc['age_hours']}h" if rc.get("age_hours") is not None else "-")
            )
            rc_dt = rc.get("published_at") or rc.get("fetched_at") or "N/A"
            rc_sum = _clean_table_cell(rc.get("summary") or rc.get("snippet") or "-", max_len=None)
            rc_url = _clean_table_cell(rc.get("url") or rc.get("link") or "-")
            lines.append(f"| {rc_title} | {rc_src} | {rc_cat} | {rc_fresh} | `{rc_dt}` | {rc_sum} | {rc_url} |")
        lines.append("")


def _add_digest_history(snapshot: MacroCorpusSnapshot, lines: List[str], sec_no: int, raw_candidates: Any) -> None:
    if snapshot.digest_history:
        dh = snapshot.digest_history
        daily_hist_map = dh.get("daily_history") or {}
        weekly_hist_map = dh.get("weekly_history") or {}
        daily_dates = dh.get("daily_history_dates") or sorted(daily_hist_map.keys(), reverse=True)
        weekly_keys = dh.get("weekly_history_keys") or sorted(weekly_hist_map.keys(), reverse=True)
        cached_news_cands = dh.get("cached_news_candidates") or []
        cached_yt_cands = dh.get("cached_youtube_candidates") or []
        lines.extend([
            f"## {sec_no + (2 if raw_candidates else 1)}. Retained @Digest History & Cached Candidates",
            f"- **Retained Daily Digest Dates ({len(daily_dates)}):** {', '.join(f'`{d}`' for d in daily_dates) or 'None'}",
            f"- **Retained Weekly Digest Keys ({len(weekly_keys)}):** {', '.join(f'`{w}`' for w in weekly_keys) or 'None'}",
            f"- **Cached Pre-LLM Candidates:** News `{len(cached_news_cands)}` | YouTube `{len(cached_yt_cands)}` | Stale Dropped `{dh.get('stale_dropped_count', 0)}`",
            "",
        ])
        for d_key in daily_dates:
            d_obj = daily_hist_map.get(d_key)
            if isinstance(d_obj, dict):
                lines.append(
                    f"### Historical Daily Digest `{d_key}`: {d_obj.get('market_mood_summary') or d_obj.get('market_mood') or 'N/A'}"
                )
                if d_obj.get("transmission_chain"):
                    lines.append(f"- **Transmission Chain:** {d_obj['transmission_chain']}")
                for dit in (d_obj.get("items") or []):
                    if isinstance(dit, dict):
                        lines.append(
                            f"  - **{_strip_html_for_markdown(dit.get('thai_headline') or dit.get('title') or 'Item')}:** {_strip_html_for_markdown(dit.get('what_happened') or dit.get('summary') or '')}"
                        )
                lines.append("")
        for w_key in weekly_keys:
            w_obj = weekly_hist_map.get(w_key)
            if isinstance(w_obj, dict):
                lines.append(
                    f"### Historical Weekly Digest `{w_key}`: {w_obj.get('portfolio_health_summary') or w_obj.get('market_mood_summary') or 'N/A'}"
                )
                for wit in (w_obj.get("items") or []):
                    if isinstance(wit, dict):
                        lines.append(
                            f"  - **{_strip_html_for_markdown(wit.get('thai_headline') or wit.get('title') or 'Item')}:** {_strip_html_for_markdown(wit.get('what_happened') or wit.get('summary') or '')}"
                        )
                lines.append("")
        if cached_news_cands:
            lines.append(f"### Cached News Candidates in Digest Store ({len(cached_news_cands)})")
            for cn in cached_news_cands:
                if isinstance(cn, dict):
                    cn_title = _strip_html_for_markdown(cn.get("title") or cn.get("headline") or "Untitled")
                    cn_body = _strip_html_for_markdown(cn.get("summary") or "") or str(cn.get("link") or "")
                    lines.append(
                        f"- **{cn_title}** (`{cn.get('source', 'N/A')}` | `{cn.get('published_at', 'N/A')}`): {cn_body}"
                    )
            lines.append("")
        if cached_yt_cands:
            lines.append(f"### Cached YouTube Candidates in Digest Store ({len(cached_yt_cands)})")
            for cy in cached_yt_cands:
                if isinstance(cy, dict):
                    lines.append(
                        f"- **{cy.get('title') or cy.get('thai_title', 'Video')}** (`{cy.get('channel', 'YouTube')}` | `{cy.get('published_at', 'N/A')}`)"
                    )
            lines.append("")


def format_news_and_references(snapshot: MacroCorpusSnapshot) -> str:
    """Part 07: High-Impact Macro News Events, Daily/Weekly Digests (@Digest), Synthesized & Filtered Items."""
    news = snapshot.news_funnel or {}
    pending = news.get("pending", [])
    synthesized = news.get("synthesized", [])
    filtered = news.get("filtered", [])
    digest = snapshot.daily_digest if isinstance(snapshot.daily_digest, dict) else None
    weekly = snapshot.weekly_digest if isinstance(snapshot.weekly_digest, dict) else None

    lines = [
        "# Macro News Funnel & Content References",
        "",
        f"- **Pending High-Impact Events:** `{len(pending)}`",
        f"- **Synthesized High-Impact Events:** `{len(synthesized)}`",
        f"- **Filtered / Rejected Events:** `{len(filtered)}`",
        f"- **Daily Digest Available:** `{'Yes' if digest else 'No'}`",
        f"- **Weekly Digest Available:** `{'Yes' if weekly else 'No'}`",
        "",
    ]

    sec_no = 1
    if digest:
        lines.extend(_format_daily_digest_lines(digest))
        sec_no += 1

    if weekly:
        lines.extend(_format_weekly_digest_lines(weekly, sec_no))
        sec_no += 1

    lines.append(f"## {sec_no}. Pending High-Impact Macro Events")
    sec_no += 1

    _add_pending_news(pending, lines)

    lines.append(f"## {sec_no}. Synthesized High-Impact Macro Events (Completed Intelligence)")
    sec_no += 1
    _add_synthesized_news(synthesized, lines)

    lines.extend([
        f"## {sec_no}. Filtered or Rejected Macro Events (Auditing Context)",
    ])
    _add_filtered_news(filtered, lines)

    raw_candidates = news.get("raw_candidates") or []
    _add_raw_candidates(lines, sec_no, raw_candidates)
    _add_digest_history(snapshot, lines, sec_no, raw_candidates)

    return "\n".join(lines)
