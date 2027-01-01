"""Thai flows, debt and official figures."""
from __future__ import annotations

import json
from typing import Any, List

from application.macro.notebooklm_export_ports import MacroCorpusSnapshot
from tools.macro.notebooklm.shared import (
    _as_dict,
    _extract_obs_payload,
    _fmt_num_val,
    _resolve_observable_region_and_scope,
)


def _add_thai_flows(flow_data: Any, flow_st: str, lines: List[str]) -> None:
    if flow_st.startswith("cached") and isinstance(flow_data, dict):
        investors = flow_data.get("investors")
        lines.append(f"### SET Investor Flow Breakdown (As of `{flow_data.get('as_of', flow_data.get('as_of_date', 'N/A'))}`)")
        if isinstance(investors, list) and investors:
            lines.extend([
                "| Investor Group | Buy (THB) | Sell (THB) | Net Value (THB) |",
                "| :--- | :--- | :--- | :--- |",
            ])
            for inv in investors:
                if not isinstance(inv, dict):
                    continue
                grp = inv.get("name_en") or inv.get("investor_type") or "N/A"
                lines.append(
                    f"| **{grp}** | {_fmt_num_val(inv.get('buy_value'), 0)} | "
                    f"{_fmt_num_val(inv.get('sell_value'), 0)} | {_fmt_num_val(inv.get('net_value'), 0, signed=True)} |"
                )
        else:
            lines.append(f"```json\n{json.dumps(flow_data, ensure_ascii=False, indent=2, default=str)}\n```")
        lines.append("")


def _add_thai_government_debt(tbma_st: str, tbma_data: Any, mof_data: Any, mof_st: str, lines: List[str]) -> None:
    if tbma_st.startswith("cached") and isinstance(tbma_data, dict):
        lines.extend([
            f"### ThaiBMA Government Yield Curve (Observation Date: `{tbma_data.get('observation_date', 'N/A')}`)",
            f"- **10Y - 2Y Spread:** `{_fmt_num_val(tbma_data.get('spread_10y_2y_bps'), 1, ' bps', signed=True)}` | "
            f"**10Y - 1Y Spread:** `{_fmt_num_val(tbma_data.get('spread_10y_1y_bps'), 1, ' bps', signed=True)}`",
        ])
        y_pts = tbma_data.get("yields") or []
        if isinstance(y_pts, list) and y_pts:
            lines.extend(["", "| Tenor | TTM (Years) | Yield (%) |", "| :--- | :--- | :--- |"])
            for yp in y_pts:
                if isinstance(yp, dict):
                    lines.append(
                        f"| **{yp.get('tenor', 'N/A')}** | {_fmt_num_val(yp.get('ttm_years'), 2)} | `{_fmt_num_val(yp.get('yield_percent'), 3, '%')}` |"
                    )
        lines.append("")

    if mof_st.startswith("cached") and isinstance(mof_data, dict):
        mof_stale_flag = bool(mof_data.get("is_stale"))
        mof_stale_reason = str(mof_data.get("stale_reason") or "").strip()
        mof_hdr_tag = " [STALE / OFFLINE VAULT FALLBACK]" if mof_stale_flag else ""
        lines.extend([
            f"### MOF Thailand Public Debt (Month: `{mof_data.get('reporting_month', 'N/A')}`){mof_hdr_tag}",
            f"- **Total Public Debt:** `{_fmt_num_val(mof_data.get('total_debt_thb'), 0, ' THB')}` | "
            f"**Debt / GDP:** `{_fmt_num_val(mof_data.get('debt_to_gdp_pct'), 2, '%')}` | "
            f"**USD/THB:** `{_fmt_num_val(mof_data.get('fx_rate_usd_thb'), 2)}`",
        ])
        if mof_stale_flag:
            lines.append(
                f"- ⚠️ **Freshness Warning:** Serving offline/vault fallback (`is_stale=True`{f' — {mof_stale_reason}' if mof_stale_reason else ''})."
            )
        comps = mof_data.get("components") or []
        if isinstance(comps, list) and comps:
            lines.extend(["", "| Component | Label | Amount (THB) |", "| :--- | :--- | :--- |"])
            for comp in comps:
                if isinstance(comp, dict):
                    lines.append(
                        f"| #{comp.get('component_number', '-')} | {comp.get('label_en') or comp.get('label_th', '')} | "
                        f"{_fmt_num_val(comp.get('amount_thb'), 0)} |"
                    )
        lines.append("")


def _add_thai_extra_sources(
    mf_data: Any, mf_st: str, bstat_st: str, bstat_data: Any, biss_data: Any, biss_st: str, icap_st: str,
    icap_data: Any, lines: List[str],
) -> None:
    if any(st.startswith("cached") for st in (mf_st, bstat_st, biss_st, icap_st)):
        lines.append("### SEC Thailand Market Structure & Bond Registry")
        if mf_st.startswith("cached") and isinstance(mf_data, dict):
            allocs = mf_data.get("allocations") or []
            lines.append(
                f"- **Mutual Fund Industry NAV (`{mf_data.get('reporting_period', 'N/A')}`):** "
                f"`{_fmt_num_val(mf_data.get('total_nav_thb'), 0, ' THB')}` across `{len(allocs)}` asset rows"
            )
            if isinstance(allocs, list) and allocs:
                lines.extend([
                    "",
                    "| Asset Class | Scope | Value (THB) | Share of NAV (%) |",
                    "| :--- | :--- | :--- | :--- |",
                ])
                for al in allocs:
                    ald = _as_dict(al)
                    if isinstance(ald, dict):
                        lines.append(
                            f"| {ald.get('asset_class', 'N/A')} | {ald.get('domestic_or_foreign', '-')} | "
                            f"{_fmt_num_val(ald.get('value_thb'), 0)} | `{_fmt_num_val(ald.get('share_of_nav_pct'), 2, '%')}` |"
                        )
        if bstat_st.startswith("cached") and isinstance(bstat_data, dict):
            lines.append(
                f"- **Thai Bond Market (`{bstat_data.get('reporting_period', 'N/A')}`):** "
                f"Outstanding `{_fmt_num_val(bstat_data.get('outstanding_thb'), 0, ' THB')}`, "
                f"Trading Value `{_fmt_num_val(bstat_data.get('trading_value_thb'), 0, ' THB')}`, "
                f"Foreign Holding `{_fmt_num_val(bstat_data.get('foreign_holding_thb'), 0, ' THB')}` "
                f"(`{_fmt_num_val(bstat_data.get('foreign_holding_pct'), 2, '%')}`)"
            )
        if biss_st.startswith("cached") and isinstance(biss_data, dict):
            lines.append(
                f"- **Corporate Bond Issuance (`{biss_data.get('reporting_period', 'N/A')}`):** "
                f"Total `{_fmt_num_val(biss_data.get('total_offering_thb'), 0, ' THB')}` "
                f"(LT `{_fmt_num_val(biss_data.get('long_term_thb'), 0)}` / ST `{_fmt_num_val(biss_data.get('short_term_thb'), 0)}`)"
            )
            top_sec = biss_data.get("top_sectors") or []
            if isinstance(top_sec, list) and top_sec:
                lines.extend(["", "| Corporate Issuance Sector | Amount (THB) |", "| :--- | :--- |"])
                for item in top_sec:
                    if isinstance(item, (list, tuple)) and len(item) >= 2:
                        lines.append(f"| {item[0]} | {_fmt_num_val(item[1], 0)} |")
                    elif isinstance(item, dict):
                        lines.append(f"| {item.get('sector', item.get('name', 'N/A'))} | {_fmt_num_val(item.get('amount_thb', item.get('value')), 0)} |")
        if icap_st.startswith("cached") and isinstance(icap_data, dict):
            groups = icap_data.get("groups") or []
            sectors = icap_data.get("sectors") or []
            lines.append(
                f"- **SET Industry & Sector Market Cap (`{icap_data.get('reporting_period', icap_data.get('as_of', 'N/A'))}` | Market `{icap_data.get('market', 'SET')}`):** "
                f"Total Market Cap `{_fmt_num_val(icap_data.get('total_market_cap_thb'), 0, ' THB')}` across `{len(groups)}` groups & `{len(sectors)}` sectors"
            )
            if isinstance(groups, list) and groups:
                lines.extend([
                    "",
                    "| Industry Group | Code | Market Cap (THB) | Market Share (%) |",
                    "| :--- | :--- | :--- | :--- |",
                ])
                for g in groups:
                    gd = _as_dict(g)
                    if isinstance(gd, dict):
                        lines.append(
                            f"| {gd.get('group_name_en') or gd.get('group_name_th', 'N/A')} | `{gd.get('group_code', '-')}` | "
                            f"{_fmt_num_val(gd.get('market_cap_thb'), 0)} | `{_fmt_num_val(gd.get('share_of_market_pct'), 2, '%')}` |"
                        )
            if isinstance(sectors, list) and sectors:
                lines.extend([
                    "",
                    "| Sector | Code | Group | Market Cap (THB) | Market Share (%) |",
                    "| :--- | :--- | :--- | :--- | :--- |",
                ])
                for s in sectors:
                    sd = _as_dict(s)
                    if isinstance(sd, dict):
                        lines.append(
                            f"| {sd.get('sector_name_en') or sd.get('sector_name_th', 'N/A')} | `{sd.get('sector_code', '-')}` | "
                            f"`{sd.get('group_code', '-')}` | {_fmt_num_val(sd.get('market_cap_thb'), 0)} | `{_fmt_num_val(sd.get('share_of_market_pct'), 2, '%')}` |"
                        )
        lines.append("")


def _add_thai_official_figures(hard_data: Any, lines: List[str]) -> None:
    if hard_data:
        records = hard_data.get("records") or hard_data.get("indicators") or hard_data
        last_upd = (
            hard_data.get("last_refreshed_at")
            or hard_data.get("updated_at")
            or hard_data.get("as_of")
            or hard_data.get("as_of_period")
            or "N/A"
        )
        lines.extend([
            f"- **Last Updated:** `{last_upd}`",
            "",
            "| Indicator | Authority | Period | Value | Prev / MA | Unit | Status | Notes |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        if isinstance(records, list):
            for rec in records:
                if isinstance(rec, dict):
                    prev_ma = f"{rec.get('prev', '-')} / {rec.get('ma', '-')}" if (rec.get("prev") is not None or rec.get("ma") is not None) else "-"
                    note_txt = str(rec.get("notes") or rec.get("gap_reason") or "-")
                    lines.append(
                        f"| {rec.get('indicator_name', rec.get('series_id', 'N/A'))} | "
                        f"{rec.get('source_authority', rec.get('source', 'N/A'))} | {rec.get('period', 'N/A')} | "
                        f"{rec.get('value', 'N/A')} | {prev_ma} | {rec.get('unit', '')} | {rec.get('status', 'ok')} | "
                        f"{note_txt} |"
                    )
        elif isinstance(records, dict):
            for k, v in records.items():
                if isinstance(v, dict):
                    ind_label = v.get("indicator_name") or v.get("series_id") or k
                    auth = v.get("source_authority") or v.get("source") or "N/A"
                    prev_ma = f"{v.get('prev', '-')} / {v.get('ma', '-')}" if (v.get("prev") is not None or v.get("ma") is not None) else "-"
                    obs_note = v.get("gap_reason") or v.get("notes") or (f"Obs: {v.get('observed_at')}" if v.get("observed_at") else "-")
                    lines.append(
                        f"| {ind_label} | {auth} | {v.get('period', 'N/A')} | "
                        f"{v.get('value', 'N/A')} | {prev_ma} | {v.get('unit', '')} | {v.get('status', 'ok')} | {str(obs_note)} |"
                    )
                else:
                    lines.append(f"| {k} | Official Authority | N/A | {v} | - | N/A | ok | - |")
        lines.append("")
    else:
        lines.append("*No official Thai hard data file found at configured path.*")
        lines.append("")


def _add_thai_snapshots(snapshot: MacroCorpusSnapshot, lines: List[str]) -> None:
    if snapshot.vault_observables_snapshots:
        for v_idx, v_snap in enumerate(snapshot.vault_observables_snapshots):
            raw_v_obs = v_snap.get("observables") or []
            th_v_obs = [
                vo for vo in raw_v_obs
                if isinstance(vo, dict) and _resolve_observable_region_and_scope(vo)[1] == "th"
            ]
            if th_v_obs:
                heading_prefix = (
                    "## 3. Vault Archived Thailand Macro Observables"
                    if v_idx == 0
                    else "### Archived Thailand Macro Observables Snapshot"
                )
                lines.extend([
                    f"{heading_prefix} (`{v_snap.get('file_name', 'Snapshot')}` | `{len(th_v_obs)}` Thailand Observables)",
                    "| Observable ID | Provider | Indicator | Value | Unit | Observed Date |",
                    "| :--- | :--- | :--- | :--- | :--- | :--- |",
                ])
                for vo in th_v_obs:
                    lines.append(
                        f"| `{vo.get('observable_id', 'N/A')}` | {vo.get('provider', 'N/A')} | {vo.get('indicator', 'N/A')} | "
                        f"`{vo.get('value', 'N/A')}` | {vo.get('unit', '')} | `{vo.get('observed_at', 'N/A')}` |"
                    )
                lines.append("")


def format_thailand_market_observables(snapshot: MacroCorpusSnapshot) -> str:
    """Part 04: Thailand Market, Sovereign Debt/Curve, SEC TH & Official Hard Data."""
    obs = snapshot.market_observables
    hard_data = snapshot.thailand_hard_data

    flow_st, _, flow_data = _extract_obs_payload(obs, "thai_investor_flow", "flow_set")
    gold_st, _, gold_data = _extract_obs_payload(obs, "thai_retail_gold")
    val_st, _, val_data = _extract_obs_payload(obs, "thai_market_valuation")
    brd_st, _, brd_data = _extract_obs_payload(obs, "thai_market_breadth")
    tbma_st, _, tbma_data = _extract_obs_payload(obs, "thaibma_gov_curve")
    mof_st, _, mof_data = _extract_obs_payload(obs, "mof_th_public_debt")
    mf_st, _, mf_data = _extract_obs_payload(obs, "sec_th_mf_port")
    bstat_st, _, bstat_data = _extract_obs_payload(obs, "sec_th_bond_stats")
    biss_st, _, biss_data = _extract_obs_payload(obs, "sec_th_bond_issuance")
    icap_st, _, icap_data = _extract_obs_payload(obs, "sec_th_industry_cap_set")
    mai_flow_st, _, mai_flow_data = _extract_obs_payload(obs, "thai_investor_flow_mai")
    mai_val_st, _, mai_val_data = _extract_obs_payload(obs, "thai_market_valuation_mai")
    mai_brd_st, _, mai_brd_data = _extract_obs_payload(obs, "thai_market_breadth_mai")
    mai_cap_st, _, mai_cap_data = _extract_obs_payload(obs, "sec_th_industry_cap_mai")

    lines = [
        "# Thailand Macro & Market Telemetry",
        "",
        "## 1. SET Market & Institutional Observables",
        f"- **Foreign & Retail Fund Flow Status:** `{flow_st}`",
        f"- **Retail Gold (Gold Traders Association) Status:** `{gold_st}`",
        f"- **SET Market Valuation Status:** `{val_st}`",
        f"- **SET Market Breadth Status:** `{brd_st}`",
        f"- **ThaiBMA Government Yield Curve Status:** `{tbma_st}`",
        f"- **MOF Thailand Public Debt Status:** `{mof_st}`",
        f"- **SEC Thailand (Funds / Bonds / Cap) Status:** `MF={mf_st} | BondStats={bstat_st} | Issuance={biss_st} | IndustryCap={icap_st}`",
        "",
    ]
    if flow_st == "missing" and val_st == "missing" and brd_st == "missing":
        lines.append(
            "- ⚠️ **Settrade Live API Notice:** Live SET investor flow, valuation, and breadth feeds are currently unavailable; refer to the latest archived SET snapshot in `01-current-macro-report.md` Section 8 and the Vault Archived Thailand Observables below."
        )
        lines.append("")
    if any(st.startswith("cached") for st in (mai_flow_st, mai_val_st, mai_brd_st, mai_cap_st)):
        lines.extend([
            "### MAI Venue Observables (Market for Alternative Investment)",
            f"```json\n{json.dumps({'flow': mai_flow_data, 'valuation': mai_val_data, 'breadth': mai_brd_data, 'industry_cap': mai_cap_data}, ensure_ascii=False, indent=2, default=str)}\n```",
            "",
        ])

    _add_thai_flows(flow_data, flow_st, lines)

    if gold_st.startswith("cached") and gold_data:
        lines.extend([
            "### Thai Retail Gold Quotes",
            f"```json\n{json.dumps(gold_data, ensure_ascii=False, indent=2, default=str)}\n```",
            "",
        ])

    if (val_st.startswith("cached") and val_data) or (brd_st.startswith("cached") and brd_data):
        lines.extend([
            "### SET Valuation & Breadth Metrics",
            f"```json\n{json.dumps({'valuation': val_data, 'breadth': brd_data}, ensure_ascii=False, indent=2, default=str)}\n```",
            "",
        ])

    _add_thai_government_debt(tbma_st, tbma_data, mof_data, mof_st, lines)
    _add_thai_extra_sources(mf_data, mf_st, bstat_st, bstat_data, biss_data, biss_st, icap_st, icap_data, lines)

    # 2. Official Macro Hard Data (NESDC, BOT, TPSO, MOF)
    lines.append("## 2. Thailand Official Macroeconomic Hard Data")
    _add_thai_official_figures(hard_data, lines)
    _add_thai_snapshots(snapshot, lines)

    return "\n".join(lines)
