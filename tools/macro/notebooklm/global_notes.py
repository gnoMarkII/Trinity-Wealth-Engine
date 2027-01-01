"""Policy rates, crypto, prediction markets and the notes of the catalog."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from application.macro.notebooklm_export_ports import MacroCorpusSnapshot
from core.macro.sanitizers import (
    is_false_credit_spread_warning,
    sanitize_macro_markdown_note,
    sanitize_macro_report_copy,
)
from tools.macro.notebooklm.shared import (
    _as_dict,
    _clean_table_cell,
    _compact_json,
    _extract_obs_payload,
    _fmt_num_val,
    _fmt_usd_val,
    _resolve_observable_region_and_scope,
)


_POLYMARKET_NOISE_RE = re.compile(
    r"(?:counter-strike|dota\s*2|valorant|league of legends|esports|pgl major|map\s+\d|map handicap|"
    r"game\s+\d+\s+winner|\(bo\d\)|both teams to score|o/u\s+\d|1st half|fc\b|\bvs\.?\b|"
    r"lowest temperature|highest temperature|°c\b|°f\b|grammy|oscars|taylor swift|box office|"
    r"nba\b|nfl\b|nhl\b|mlb\b|premier league|champions league|fifa\b|ufc\b|tennis|golf)",
    re.IGNORECASE,
)
_POLYMARKET_MACRO_RE = re.compile(
    r"(?:\bfed\b|\bfomc\b|federal reserve|interest rate|\bbps\b|\bcpi\b|\bpce\b|inflation|recession|"
    r"\bgdp\b|tariff|trade war|treasury|yield|\becb\b|\bboj\b|\bpboc\b|\brba\b|\bbot\b|central bank|"
    r"unemployment|payroll|oil\b|crude|opec|gold\b|silver\b|copper\b|bitcoin|\bbtc\b|ethereum|\beth\b|"
    r"stablecoin|s&p\s*500|nasdaq|dow jones|dollar|usd/|china|taiwan|iran|israel|russia|ukraine|"
    r"ceasefire|sanctions|prime minister|president|election|senate|congress|debt ceiling|shutdown|regime)",
    re.IGNORECASE,
)


def _is_macro_relevant_prediction_market(question: str) -> bool:
    """Keep macro, central bank, geopolitical, and major asset-class markets; drop sports/weather/entertainment."""
    q = str(question or "").strip()
    if not q or _POLYMARKET_NOISE_RE.search(q):
        return False
    return bool(_POLYMARKET_MACRO_RE.search(q))


def _wrap_dense_json_lines(text: str) -> str:
    """Re-format multi-kilobyte single-line JSON blobs inside vault notes without dropping data."""
    if len(text) <= 1000:
        return text
    out_lines: List[str] = []
    changed = False
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if len(stripped) > 1000:
            if stripped[:1] in {"{", "["}:
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, (dict, list)):
                        out_lines.append(_compact_json(parsed))
                        changed = True
                        continue
                except Exception:
                    pass
            elif stripped.startswith('"') and (": {" in stripped or ": [" in stripped or ":{" in stripped or ":[" in stripped):
                trailing_comma = stripped.endswith(",")
                candidate = "{" + (stripped[:-1] if trailing_comma else stripped) + "}"
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict) and len(parsed) == 1:
                        key, val = next(iter(parsed.items()))
                        formatted_val = _compact_json(val)
                        indent = raw_line[: len(raw_line) - len(raw_line.lstrip())]
                        rebuilt = f"{indent}{json.dumps(key, ensure_ascii=False)}:{formatted_val}" + ("," if trailing_comma else "")
                        out_lines.append(rebuilt)
                        changed = True
                        continue
                except Exception:
                    pass
        out_lines.append(raw_line)
    return "\n".join(out_lines) if changed else text


def _summarize_sector_evidence_note_if_raw(body_text: str) -> Optional[str]:
    """Replace multi-megabyte raw sector-rotation-evidence-v* price dumps with a compact provenance summary."""
    raw = str(body_text or "")
    if "sector-rotation-evidence-" not in raw:
        return None
    stripped = re.sub(r"\A\ufeff?---\r?\n[\s\S]*?\r?\n---(?:\r?\n|\Z)", "", raw).strip()
    if not stripped.startswith("{"):
        return None
    try:
        parsed = json.loads(stripped)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None
    schema_name = str(parsed.get("archive_schema") or "").strip()
    if not schema_name.startswith("sector-rotation-evidence-"):
        return None

    tickers: List[str] = []
    all_dates: List[str] = []
    counts: List[int] = []
    norm_prices = parsed.get("normalized_prices")
    if isinstance(norm_prices, dict) and norm_prices:
        tickers = sorted(str(t) for t in norm_prices.keys())
        for series in norm_prices.values():
            if isinstance(series, dict) and series:
                ks = sorted(str(d) for d in series.keys())
                all_dates.append(ks[0])
                all_dates.append(ks[-1])
                counts.append(len(ks))
            elif isinstance(series, list) and series:
                counts.append(len(series))
    elif isinstance(parsed.get("series"), dict):
        tickers = sorted(str(t) for t in parsed["series"].keys())
        for series in parsed["series"].values():
            if isinstance(series, list) and series:
                counts.append(len(series))
    elif isinstance(parsed.get("prices"), dict):
        tickers = sorted(str(t) for t in parsed["prices"].keys())
        for series in parsed["prices"].values():
            if isinstance(series, (list, dict)) and series:
                counts.append(len(series))

    exp_sessions = parsed.get("expected_sessions")
    if not all_dates and isinstance(exp_sessions, list) and exp_sessions:
        all_dates = [str(exp_sessions[0]), str(exp_sessions[-1])]
        if not counts:
            counts = [len(exp_sessions)]

    date_range = f"`{min(all_dates)}` to `{max(all_dates)}`" if all_dates else "N/A"
    pts_desc = f"`{min(counts)}-{max(counts)}`" if counts and min(counts) != max(counts) else (f"`{counts[0]}`" if counts else "`0`")
    ticker_line = f"- **Tickers Covered ({len(tickers)}):** `{', '.join(tickers)}`" if tickers else f"- **Payload Keys:** `{', '.join(sorted(parsed.keys()))}`"
    return "\n".join([
        f"- **Archive Schema:** `{schema_name}` (Raw 5Y daily OHLCV price archive summarized to prevent NotebookLM index bloat)",
        ticker_line,
        f"- **Price History Range:** {date_range} ({pts_desc} trading sessions)",
        "- **Analytical Metrics:** Full 11-sector RRG scores, returns, and quadrant transitions are rendered in `sector-rotation-001.md`.",
    ])


def _render_spot_etf_flows(lines: List[str], label: str, flow_obj: Dict[str, Any]) -> None:
    if (
        isinstance(flow_obj, dict)
        and "daily_total_usd" not in flow_obj
        and "report_date" not in flow_obj
        and "cumulative_total_usd" not in flow_obj
    ):
        rendered_any = False
        seen_sigs: set[Tuple[Any, ...]] = set()
        for sub_k, sub_v in flow_obj.items():
            sv = _as_dict(sub_v)
            if isinstance(sv, dict) and (
                "daily_total_usd" in sv or "report_date" in sv or "cumulative_total_usd" in sv or "issuers" in sv
            ):
                sig = (
                    sv.get("report_date"),
                    sv.get("source"),
                    sv.get("daily_total_usd"),
                    sv.get("cumulative_total_usd"),
                )
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                _render_spot_etf_flows(lines, f"{label} ({sub_k})", sv)
                rendered_any = True
        if rendered_any:
            return
    issuers = flow_obj.get("issuers") or []
    all_issuers_pending = (
        isinstance(issuers, list)
        and len(issuers) > 0
        and all(isinstance(i, dict) and i.get("daily_net_inflow_usd") is None for i in issuers)
    )
    missing_issuers = [
        str(i.get("ticker") or "?")
        for i in issuers
        if isinstance(i, dict) and i.get("daily_net_inflow_usd") is None
    ] if isinstance(issuers, list) else []
    is_partial_session = bool(flow_obj.get("is_partial")) or (bool(missing_issuers) and not all_issuers_pending)
    daily_val = flow_obj.get("daily_total_usd")
    if all_issuers_pending and daily_val in (None, 0, 0.0):
        pending_note = " *(Pending US market close — issuer flows not yet published)*"
    elif is_partial_session:
        if missing_issuers:
            pending_note = (
                f" *(Partial session — pending issuers not yet reported: {', '.join(missing_issuers)}; "
                f"do NOT treat as final daily total)*"
            )
        else:
            pending_note = " *(Partial session — final daily total not yet complete)*"
    else:
        pending_note = ""
    lines.append(
        f"- **{label} (`{flow_obj.get('report_date', 'N/A')}`, Source: {flow_obj.get('source', 'ETF Feed')}):** "
        f"Daily Net `{_fmt_num_val(daily_val, 0, ' USD', signed=True)}` | "
        f"Cumulative `{_fmt_num_val(flow_obj.get('cumulative_total_usd'), 0, ' USD', signed=True)}`{pending_note}"
    )
    if isinstance(issuers, list) and issuers and not all_issuers_pending:
        top_issuers = [
            f"{i.get('ticker', '?')}: {_fmt_num_val(i.get('daily_net_inflow_usd'), 0, '', signed=True)}"
            for i in issuers
            if isinstance(i, dict)
        ]
        if top_issuers:
            lines.append(f"  - *Issuer Breakdown (USD):* `{' | '.join(top_issuers)}`")


def _add_policy_rates(bis_st: str, bis_data: Any, lines: List[str]) -> None:
    if bis_st.startswith("cached") and bis_data:
        lines.append("### BIS Central Bank Policy Rates")
        if isinstance(bis_data, dict) and isinstance(bis_data.get("rates"), list):
            lines.extend([
                f"- **As of Date:** `{bis_data.get('as_of_date', 'N/A')}`",
                "",
                "| Country | Central Bank | Currency | Current Rate | Previous Rate | Type | Effective Date |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            for pr in bis_data["rates"]:
                if isinstance(pr, dict):
                    lines.append(
                        f"| **{pr.get('country', 'N/A')}** | {pr.get('central_bank', '')} | `{pr.get('currency', '')}` | "
                        f"`{_fmt_num_val(pr.get('rate_value'), 2, '%')}` | `{_fmt_num_val(pr.get('previous_rate'), 2, '%')}` | "
                        f"{pr.get('rate_type', '')} | `{pr.get('effective_date', 'N/A')}` |"
                    )
            spreads = bis_data.get("spreads_vs_bot_repo") or {}
            if isinstance(spreads, dict) and spreads:
                sp_str = ", ".join(
                    f"{k}: `{v:+.1f} bps`" if isinstance(v, (int, float)) else f"{k}: `{v}`"
                    for k, v in spreads.items()
                )
                lines.append(f"- **Spreads vs BOT Repo (Country Rate - BOT Rate):** {sp_str}")
        else:
            lines.append(f"```json\n{json.dumps(bis_data, ensure_ascii=False, indent=2, default=str)}\n```")
        lines.append("")


def _add_crypto_liquidity(
    cr_data: Any, cr_st: str, btc_etf_st: str, btc_etf_data: Any, eth_etf_st: str, eth_etf_data: Any,
    lines: List[str],
) -> None:
    if cr_st.startswith("cached") and isinstance(cr_data, dict):
        lines.append("### Crypto Macro Liquidity & Risk Appetite Breakdown")
        has_dedicated_etf_section = (
            (btc_etf_st.startswith("cached") and isinstance(btc_etf_data, dict))
            or (eth_etf_st.startswith("cached") and isinstance(eth_etf_data, dict))
        )

        def _render_crypto_liquidity_summary(obj: Dict[str, Any]) -> None:
            etf_meta_parts: List[str] = []
            if obj.get("etf_report_date"):
                etf_meta_parts.append(f"Report Date: `{obj['etf_report_date']}`")
            if obj.get("etf_source"):
                etf_meta_parts.append(f"Source: {obj['etf_source']}")
            etf_meta_str = f" ({', '.join(etf_meta_parts)})" if etf_meta_parts else ""
            etf_partial_str = " *(Partial — major issuers may still be pending)*" if obj.get("etf_is_partial") else ""
            lines.extend([
                f"- **Liquidity Regime:** `{obj.get('liquidity_regime', 'Unknown')}` (As of: `{obj.get('as_of_date', 'N/A')}`)",
                f"- **BTC Price:** `{_fmt_usd_val(obj.get('btc_price_usd'), 2)}` "
                f"(24h: `{_fmt_num_val(obj.get('btc_change_24h_pct'), 2, '%', signed=True)}`, "
                f"7d: `{_fmt_num_val(obj.get('btc_change_7d_pct'), 2, '%', signed=True)}`) | "
                f"**BTC/Gold Ratio:** `{_fmt_num_val(obj.get('btc_gold_ratio'), 2)}`",
                f"- **Stablecoin Supply:** `{_fmt_usd_val(obj.get('stablecoin_total_usd'), 0)}` "
                f"(7d: `{_fmt_num_val(obj.get('stablecoin_change_7d_pct'), 2, '%', signed=True)}`, "
                f"30d: `{_fmt_num_val(obj.get('stablecoin_change_30d_pct'), 2, '%', signed=True)}`)",
                f"- **Spot ETF Flows{etf_meta_str}:** Daily `{_fmt_num_val(obj.get('etf_daily_net_inflow_usd'), 0, ' USD', signed=True)}` | "
                f"Cumulative `{_fmt_num_val(obj.get('etf_cumulative_total_usd'), 0, ' USD', signed=True)}`{etf_partial_str}",
            ])

        if "btc_price_usd" in cr_data or "liquidity_regime" in cr_data:
            _render_crypto_liquidity_summary(cr_data)
        else:
            # Handle composite key dict returned when multiple sub-keys matched
            seen_etf_sigs: set[Tuple[Any, ...]] = set()
            for sub_key, sub_val in cr_data.items():
                sv = _as_dict(sub_val)
                if isinstance(sv, dict) and ("btc_price_usd" in sv or "liquidity_regime" in sv):
                    _render_crypto_liquidity_summary(sv)
                elif isinstance(sv, dict) and ("daily_total_usd" in sv or "issuers" in sv):
                    if has_dedicated_etf_section:
                        continue
                    sig = (sv.get("report_date"), sv.get("source"), sv.get("daily_total_usd"), sv.get("cumulative_total_usd"))
                    if sig in seen_etf_sigs:
                        continue
                    seen_etf_sigs.add(sig)
                    _render_spot_etf_flows(lines, f"Spot ETF ({sub_key})", sv)
                elif isinstance(sv, dict) and "total_circulating_usd" in sv:
                    top_st = sv.get("top_stablecoins") or []
                    st_str = (
                        ", ".join(
                            f"{x.get('symbol') or x.get('name') or '?'}: {_fmt_usd_val(x.get('circulating_usd') or x.get('market_cap_usd') or x.get('supply_usd'), 0)}"
                            for x in top_st if isinstance(x, dict)
                        )
                        if isinstance(top_st, list)
                        else str(top_st)
                    )
                    lines.append(
                        f"- **Stablecoin Supply (`{sub_key}` | As of `{sv.get('as_of_date', 'N/A')}`):** `{_fmt_usd_val(sv.get('total_circulating_usd'), 0)}` "
                        f"(7d: `{_fmt_num_val(sv.get('change_7d_pct'), 2, '%', signed=True)}`, 30d: `{_fmt_num_val(sv.get('change_30d_pct'), 2, '%', signed=True)}`)"
                    )
                    if st_str:
                        lines.append(f"  - *Top Stablecoins:* `{st_str}`")
                elif isinstance(sv, dict) and "price_usd" in sv:
                    lines.append(
                        f"- **Crypto Benchmark (`{sub_key}` | As of `{sv.get('as_of_date', 'N/A')}`):** `{_fmt_usd_val(sv.get('price_usd'), 2)}` "
                        f"(24h: `{_fmt_num_val(sv.get('change_24h_pct'), 2, '%', signed=True)}`, 7d: `{_fmt_num_val(sv.get('change_7d_pct'), 2, '%', signed=True)}`) | "
                        f"**Gold:** `{_fmt_usd_val(sv.get('gold_price_usd'), 2)}` | **BTC/Gold:** `{_fmt_num_val(sv.get('btc_gold_ratio'), 2)}`"
                    )
                else:
                    lines.append(f"- **{sub_key}:** `{json.dumps(sv, ensure_ascii=False, default=str)}`")
        lines.append("")


def _add_prediction_markets(obs: Dict[str, Any], lines: List[str]) -> None:
    pm_st, _, pm_data = _extract_obs_payload(obs, "polymarket_markets")
    if pm_st.startswith("cached") and pm_data:
        pm_items: List[Dict[str, Any]] = []
        raw_pm_vals = pm_data.values() if isinstance(pm_data, dict) else [pm_data]
        for bucket in raw_pm_vals:
            if isinstance(bucket, list):
                pm_items.extend(_as_dict(x) for x in bucket if isinstance(_as_dict(x), dict))
            elif isinstance(bucket, dict):
                bd = _as_dict(bucket)
                if "question" in bd:
                    pm_items.append(bd)
        macro_pm_items = [
            pm for pm in pm_items
            if _is_macro_relevant_prediction_market(str(pm.get("question") or pm.get("market_id") or ""))
        ]
        if macro_pm_items:
            lines.extend([
                "### Polymarket Prediction Market Implied Probabilities (Macro & Geopolitics Only)",
                "| Question | Implied Outcomes | 24h Volume (USD) | End Date |",
                "| :--- | :--- | :--- | :--- |",
            ])
            seen_q: set[str] = set()
            for pm in macro_pm_items:
                q = str(pm.get("question") or pm.get("market_id") or "N/A")
                if q in seen_q:
                    continue
                seen_q.add(q)
                outcomes = pm.get("outcomes") or []
                out_parts = []
                for o in outcomes:
                    od = _as_dict(o)
                    if isinstance(od, dict) and od.get("price") is not None:
                        out_parts.append(f"{od.get('label', '?')}: {float(od.get('price', 0)):.1%}")
                    else:
                        out_parts.append(str(o))
                out_str = ", ".join(out_parts) or "-"
                lines.append(
                    f"| {_clean_table_cell(q)} | {_clean_table_cell(out_str)} | `{_fmt_usd_val(pm.get('volume_24h_usd'), 0)}` | `{pm.get('end_date', 'N/A')}` |"
                )
            lines.append("")


def _add_perpetuals(obs: Dict[str, Any], lines: List[str]) -> None:
    hl_st, hl_key, hl_data = _extract_obs_payload(obs, "hyperliquid_perps")
    if hl_st.startswith("cached") and hl_data:
        hl_quotes: List[Dict[str, Any]] = []
        hl_mids: Dict[str, Any] = {}
        if isinstance(hl_data, list):
            hl_quotes.extend(_as_dict(x) for x in hl_data if isinstance(_as_dict(x), dict))
        elif isinstance(hl_data, dict):
            if "symbol" in hl_data:
                hl_quotes.append(hl_data)
            elif hl_key == "hyperliquid:all_mids" and not any(str(k).startswith("hyperliquid:") for k in hl_data):
                hl_mids.update(hl_data)
            else:
                for hk, hv in hl_data.items():
                    hd = _as_dict(hv)
                    if hk == "hyperliquid:all_mids" and isinstance(hd, dict):
                        hl_mids.update(hd)
                    elif isinstance(hd, dict) and "symbol" in hd:
                        hl_quotes.append(hd)
                    elif isinstance(hd, list):
                        hl_quotes.extend(_as_dict(x) for x in hd if isinstance(_as_dict(x), dict))
        if hl_quotes:
            lines.extend([
                "### Hyperliquid Perpetual Futures Telemetry",
                "| Symbol | DEX | Mark Price | Funding Rate | Open Interest | 24h Notional Vol |",
                "| :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            for hq in hl_quotes:
                lines.append(
                    f"| **{hq.get('symbol', 'N/A')}** | `{hq.get('dex_namespace', '-')}` | `{_fmt_num_val(hq.get('mark_price'), 4)}` | "
                    f"`{hq.get('funding_rate', '-')}` | `{_fmt_num_val(hq.get('open_interest'), 2)}` | `{_fmt_num_val(hq.get('day_ntl_vlm'), 0)}` |"
                )
            lines.append("")
        if hl_mids:
            lines.append(f"### Hyperliquid Mid Prices (`{len(hl_mids)}` Contracts)")
            mid_pairs = [f"`{k}`={v}" for k, v in sorted(hl_mids.items())]
            lines.append(", ".join(mid_pairs))
            lines.append("")


def _add_catalog_snapshots(snapshot: MacroCorpusSnapshot, lines: List[str]) -> None:
    if snapshot.vault_observables_snapshots:
        for v_idx, v_snap in enumerate(snapshot.vault_observables_snapshots):
            raw_v_obs = v_snap.get("observables") or []
            gl_v_obs = [
                (_resolve_observable_region_and_scope(vo)[0], vo)
                for vo in raw_v_obs
                if isinstance(vo, dict) and _resolve_observable_region_and_scope(vo)[1] == "global"
            ]
            if gl_v_obs:
                gl_v_obs.sort(key=lambda pair: (pair[0], str(pair[1].get("observable_id") or "")))
                heading_prefix = (
                    "### Vault Archived Global & Non-US Regional Observables (EU / JP / CN / IN / BR / Cross-Border)"
                    if v_idx == 0
                    else "#### Archived Global & Non-US Regional Observables Snapshot"
                )
                lines.extend([
                    f"{heading_prefix} (`{v_snap.get('file_name', 'Snapshot')}` | `{len(gl_v_obs)}` Observables)",
                    "| Country / Region | Observable ID | Provider | Indicator | Value | Unit | Observed Date |",
                    "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
                ])
                for reg_lbl, vo in gl_v_obs:
                    lines.append(
                        f"| **{reg_lbl}** | `{vo.get('observable_id', 'N/A')}` | {vo.get('provider', 'N/A')} | {vo.get('indicator', 'N/A')} | "
                        f"`{vo.get('value', 'N/A')}` | {vo.get('unit', '')} | `{vo.get('observed_at', 'N/A')}` |"
                    )
                lines.append("")


def _add_catalog_notes(catalog_notes: Any, lines: List[str], latest_hy_safe: bool) -> None:
    lines.extend([
        "## 2. Knowledge Catalog Regional Notes",
        f"Total indexed notes in vault: `{len(catalog_notes)}`",
        "",
    ])

    for note in catalog_notes:
        # C04 fix: full_body evaluated before body_snippet; summarize multi-MB raw OHLCV evidence archives
        body_content = note.get("full_body") or note.get("body_snippet") or "*Empty note body*"
        summarized_ev = _summarize_sector_evidence_note_if_raw(str(body_content))
        if summarized_ev is not None:
            rendered_body = summarized_ev
        else:
            cleaned_note = sanitize_macro_markdown_note(
                str(body_content),
                suppress_credit_spread_warning=latest_hy_safe,
                strip_legacy_missing_spread_disclaimer=True,
            )
            rendered_body = _wrap_dense_json_lines(cleaned_note)
        lines.extend([
            f"### {note.get('title', 'Regional Note')}",
            f"- **Note ID:** `{note.get('note_id', 'N/A')}` | **Entity Type:** `{note.get('entity_type', 'N/A')}`",
            f"- **Relative Path:** `{note.get('relative_path', 'N/A')}`",
            f"- **Date:** `{note.get('date', 'N/A')}` | **Content SHA-256:** `{note.get('content_sha256', 'N/A')}`",
            "",
            "#### Note Content:",
            rendered_body,
            "",
            "---",
            "",
        ])


def _add_strategy_reports(snapshot: MacroCorpusSnapshot, lines: List[str], latest_hy_safe: bool) -> None:
    if snapshot.strategy_markdown_reports:
        lines.extend([
            "## 4. Strategy Markdown Reports Archive",
            f"Total strategy markdown reports: `{len(snapshot.strategy_markdown_reports)}`",
            "",
        ])
        for sm in snapshot.strategy_markdown_reports:
            raw_sm = str(sm.get("content") or "")
            stripped_sm = raw_sm.strip()
            if stripped_sm[:1] in {"{", "["}:
                try:
                    parsed_sm = json.loads(stripped_sm)
                    if isinstance(parsed_sm, dict):
                        parsed_sm = sanitize_macro_report_copy(
                            parsed_sm,
                            suppress_unsubstantiated_legacy_credit_warning=latest_hy_safe,
                            strip_legacy_missing_spread_disclaimer=True,
                        )
                        rendered_sm = f"```json\n{_compact_json(parsed_sm)}\n```"
                    elif isinstance(parsed_sm, list):
                        rendered_sm = f"```json\n{_compact_json(parsed_sm)}\n```"
                    else:
                        rendered_sm = _wrap_dense_json_lines(
                            sanitize_macro_markdown_note(
                                raw_sm,
                                suppress_credit_spread_warning=latest_hy_safe,
                                strip_legacy_missing_spread_disclaimer=True,
                            )
                        )
                except Exception:
                    rendered_sm = _wrap_dense_json_lines(
                        sanitize_macro_markdown_note(
                            raw_sm,
                            suppress_credit_spread_warning=latest_hy_safe,
                            strip_legacy_missing_spread_disclaimer=True,
                        )
                    )
            else:
                rendered_sm = _wrap_dense_json_lines(
                    sanitize_macro_markdown_note(
                        raw_sm,
                        suppress_credit_spread_warning=latest_hy_safe,
                        strip_legacy_missing_spread_disclaimer=True,
                    )
                )
            lines.extend([
                f"### {sm.get('file_name', 'Strategy Report')} (`{sm.get('relative_path', 'N/A')}`)",
                rendered_sm,
                "",
                "---",
                "",
            ])


def format_global_and_catalog_notes(snapshot: MacroCorpusSnapshot) -> str:
    """Part 05: Global Policy Rates, Cross-Border Liquidity & Catalog Regional Notes.

    Fixes C04: Evaluates full_body before body_snippet so long notes are never truncated.
    """
    obs = snapshot.market_observables
    catalog_notes = snapshot.catalog_notes

    bis_st, _, bis_data = _extract_obs_payload(obs, "global_policy_rates")
    cr_st, _, cr_data = _extract_obs_payload(obs, "crypto_macro_liquidity")
    btc_etf_st, _, btc_etf_data = _extract_obs_payload(obs, "btc_spot_etf_flows")
    eth_etf_st, _, eth_etf_data = _extract_obs_payload(obs, "eth_spot_etf_flows")

    lines = [
        "# Global & Regional Macro Telemetry",
        "",
        "## 1. Cross-Border Policy Rates & Liquidity",
        f"- **BIS Global Policy Rates Status:** `{bis_st}`",
        f"- **Crypto Macro Liquidity Proxy Status:** `{cr_st}`",
        f"- **Spot ETF Flows (BTC / ETH) Status:** `BTC={btc_etf_st} | ETH={eth_etf_st}`",
        "",
    ]

    _add_policy_rates(bis_st, bis_data, lines)
    _add_crypto_liquidity(cr_data, cr_st, btc_etf_st, btc_etf_data, eth_etf_st, eth_etf_data, lines)

    if (btc_etf_st.startswith("cached") and isinstance(btc_etf_data, dict)) or (eth_etf_st.startswith("cached") and isinstance(eth_etf_data, dict)):
        lines.append("### US Spot Crypto ETF Institutional Flows")
        if btc_etf_st.startswith("cached") and isinstance(btc_etf_data, dict):
            _render_spot_etf_flows(lines, "BTC Spot ETFs", btc_etf_data)
        if eth_etf_st.startswith("cached") and isinstance(eth_etf_data, dict):
            _render_spot_etf_flows(lines, "ETH Spot ETFs", eth_etf_data)
        lines.append("")

    _add_prediction_markets(obs, lines)
    _add_perpetuals(obs, lines)
    _add_catalog_snapshots(snapshot, lines)

    latest_hy_safe = is_false_credit_spread_warning(
        (snapshot.latest_report or {}).get("observable_registry") if isinstance(snapshot.latest_report, dict) else None
    )

    _add_catalog_notes(catalog_notes, lines, latest_hy_safe)

    if snapshot.narrative_contexts:
        lines.extend([
            "## 3. Persisted Narrative Context Baselines",
            f"Total narrative context files: `{len(snapshot.narrative_contexts)}`",
            "",
        ])
        for nc in snapshot.narrative_contexts:
            lines.extend([
                f"### {nc.get('file_name', 'NarrativeContext')} (`{nc.get('relative_path', 'N/A')}`)",
                f"```json\n{json.dumps(nc.get('data', {}), ensure_ascii=False, indent=2, default=str)}\n```",
                "",
            ])

    _add_strategy_reports(snapshot, lines, latest_hy_safe)

    return "\n".join(lines)
