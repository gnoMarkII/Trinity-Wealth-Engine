"""US rates, stress, positions, debt and funding figures."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

from application.macro.notebooklm_export_ports import MacroCorpusSnapshot
from tools.macro.notebooklm.shared import (
    _as_dict,
    _extract_obs_payload,
    _fmt_num_val,
    _fmt_usd_val,
    _resolve_observable_region_and_scope,
)


def _add_yield_curve(obs: Dict[str, Any], lines: List[str]) -> None:
    yc_status, yc_key, yc_raw = _extract_obs_payload(obs, "us_yield_curve", "yield_curve")
    lines.extend([
        "## 1. US Treasury Yield Curve",
        f"- **Status:** `{yc_status}`",
        f"- **Cache Key:** `{yc_key if yc_status != 'missing' else 'treasury:yield_curve:latest'}`",
    ])
    if yc_status.startswith("cached") and yc_raw:
        data = yc_raw
        obs_dt = data.get("observation_date") or data.get("as_of_date") or data.get("date") or "N/A"
        lines.append(f"- **Observation Date:** `{obs_dt}`")
        if data.get("spread_10y_2y_bps") is not None:
            lines.append(f"- **10Y - 2Y Spread:** `{_fmt_num_val(data.get('spread_10y_2y_bps'), 1, ' bps', signed=True)}`")
        if data.get("spread_10y_3m_bps") is not None:
            lines.append(f"- **10Y - 3M Spread:** `{_fmt_num_val(data.get('spread_10y_3m_bps'), 1, ' bps', signed=True)}`")

        rates_raw = data.get("yields") if data.get("yields") is not None else data.get("rates")
        tenor_pairs: List[Tuple[str, Any]] = []
        if isinstance(rates_raw, list):
            for pt in rates_raw:
                if isinstance(pt, dict):
                    mat = str(pt.get("maturity") or pt.get("tenor") or "N/A")
                    tenor_pairs.append((mat, pt.get("yield_percent", pt.get("value"))))
        elif isinstance(rates_raw, dict):
            tenor_pairs = [(str(k), v) for k, v in rates_raw.items()]

        if tenor_pairs:
            rate_lookup = {str(k).upper().replace(" ", "").replace("-", ""): v for k, v in tenor_pairs}
            r_3m = rate_lookup.get("3M") or rate_lookup.get("3MO") or rate_lookup.get("3MONTH")
            r_2y = rate_lookup.get("2Y") or rate_lookup.get("2YR") or rate_lookup.get("2YEAR")
            lines.extend([
                "",
                "| Tenor | Yield (%) | Spread vs 3M (bps) | Spread vs 2Y (bps) |",
                "| :--- | :--- | :--- | :--- |",
            ])
            for tenor, y_val in tenor_pairs:
                y_str = f"{float(y_val):.3f}%" if isinstance(y_val, (int, float)) else "N/A"
                sp_3m = (
                    f"{(float(y_val) - float(r_3m)) * 100:+.1f}"
                    if isinstance(r_3m, (int, float)) and isinstance(y_val, (int, float))
                    else "-"
                )
                sp_2y = (
                    f"{(float(y_val) - float(r_2y)) * 100:+.1f}"
                    if isinstance(r_2y, (int, float)) and isinstance(y_val, (int, float))
                    else "-"
                )
                lines.append(f"| **{tenor}** | {y_str} | {sp_3m} | {sp_2y} |")
        elif isinstance(data, dict):
            lines.append(f"```json\n{json.dumps(data, ensure_ascii=False, indent=2, default=str)}\n```")
        lines.append("")
    else:
        lines.append("*US Treasury Yield Curve data is not cached.*")
        lines.append("")


def _add_financial_stress(obs: Dict[str, Any], lines: List[str]) -> None:
    fsi_status, fsi_key, f_data = _extract_obs_payload(obs, "ofr_financial_stress", "financial_stress")
    lines.extend([
        "## 2. OFR Financial Stress Index (FSI)",
        f"- **Status:** `{fsi_status}`",
        f"- **Cache Key:** `{fsi_key if fsi_status != 'missing' else 'ofr:fsi:latest'}`",
    ])
    if fsi_status.startswith("cached") and isinstance(f_data, dict) and f_data:
        fsi_val = f_data.get("fsi_value", f_data.get("latest_value", f_data.get("value", "N/A")))
        fsi_dt = f_data.get("as_of_date", f_data.get("latest_date", f_data.get("date", "N/A")))
        lines.append(f"- **Index Value:** `{fsi_val}`")
        lines.append(f"- **As of Date:** `{fsi_dt}`")
        if f_data.get("regime_label"):
            lines.append(f"- **Regime Label:** `{f_data.get('regime_label')}`")
        if f_data.get("published_at"):
            lines.append(f"- **Published At:** `{f_data.get('published_at')}`")
        cats = f_data.get("categories") or f_data.get("components") or []
        cat_rows: List[Tuple[str, Any]] = []
        if isinstance(cats, list):
            for c in cats:
                if isinstance(c, dict):
                    cat_rows.append((str(c.get("label") or c.get("name") or "Component"), c.get("value")))
        elif isinstance(cats, dict):
            cat_rows = [(str(k), v) for k, v in cats.items()]
        if cat_rows:
            lines.extend([
                "",
                "| Category Component | Contribution Value |",
                "| :--- | :--- |",
            ])
            for c_name, c_val in cat_rows:
                lines.append(f"| **{c_name}** | `{_fmt_num_val(c_val, 3, signed=True) if isinstance(c_val, (int, float)) else c_val}` |")
        trend = f_data.get("trend_90d") or []
        if isinstance(trend, list) and trend:
            vals = [float(p["value"]) for p in trend if isinstance(p, dict) and isinstance(p.get("value"), (int, float))]
            dates = [str(p.get("date", "")) for p in trend if isinstance(p, dict) and p.get("date")]
            if vals:
                lines.append(
                    f"- **90D Trend ({dates[0] if dates else 'N/A'} -> {dates[-1] if dates else 'N/A'}, {len(trend)} obs):** "
                    f"Min `{min(vals):+.3f}`, Max `{max(vals):+.3f}`, Start `{vals[0]:+.3f}`, End `{vals[-1]:+.3f}`"
                )
            lines.extend(["", "| Trend Date | FSI Value |", "| :--- | :--- |"])
            for p in trend:
                if isinstance(p, dict):
                    pv = p.get("value")
                    pv_str = _fmt_num_val(pv, 3, signed=True) if isinstance(pv, (int, float)) else str(pv or "N/A")
                    lines.append(f"| `{p.get('date', 'N/A')}` | `{pv_str}` |")
        lines.append("")
    else:
        lines.append("*OFR Financial Stress Index data is not cached.*")
        lines.append("")


def _add_futures_positions(obs: Dict[str, Any], lines: List[str]) -> None:
    lines.append("## 3. CFTC Commitments of Traders (COT) — Metals Positioning")
    for cot_obs_key, metal_label, default_ck, optional_if_missing in [
        ("gold_cot", "Gold (COMEX #088691)", "cftc:cot:disagg:088691", False),
        ("silver_cot", "Silver (COMEX #084691)", "cftc:cot:disagg:084691", True),
        ("copper_cot", "Copper (COMEX #085692)", "cftc:cot:disagg:085692", True),
        ("platinum_cot", "Platinum (COMEX #076651)", "cftc:cot:disagg:076651", True),
    ]:
        cot_status, cot_ck, cot_data = _extract_obs_payload(obs, cot_obs_key)
        if optional_if_missing and cot_status == "missing":
            continue
        lines.extend([
            f"### {metal_label}",
            f"- **Status:** `{cot_status}`",
            f"- **Cache Key:** `{cot_ck if cot_status != 'missing' else default_ck}`",
        ])
        if cot_status.startswith("cached") and isinstance(cot_data, dict) and cot_data:
            rpt_dt = cot_data.get("as_of_date") or cot_data.get("report_date") or "N/A"
            oi_val = cot_data.get("open_interest")
            lines.append(f"- **Report Date:** `{rpt_dt}` (Published: `{cot_data.get('published_at', 'N/A')}`, Type: `{cot_data.get('report_type', 'Disaggregated')}`)")
            lines.append(f"- **Open Interest:** `{_fmt_num_val(oi_val, 0)}`")
            if cot_data.get("net_managed_money") is not None:
                lines.append(f"- **Managed Money Net:** `{_fmt_num_val(cot_data.get('net_managed_money'), 0, signed=True)}` contracts")
            if cot_data.get("percentile_52w") is not None or cot_data.get("non_commercial_percentile") is not None:
                pct_val = cot_data.get("percentile_52w", cot_data.get("non_commercial_percentile"))
                pct_lbl = "52W" if cot_data.get("percentile_52w") is not None else "3Y"
                lines.append(f"- **Net Positioning Percentile ({pct_lbl}):** `{_fmt_num_val(pct_val, 1, '%')}`")
            # Legacy fields fallback if present
            if cot_data.get("commercial_net") is not None or cot_data.get("non_commercial_net") is not None:
                lines.append(f"- **Commercial Net:** `{cot_data.get('commercial_net', 'N/A')}` | **Non-Commercial Net:** `{cot_data.get('non_commercial_net', 'N/A')}`")

            trader_classes = [
                ("Managed Money", cot_data.get("managed_money")),
                ("Swap Dealers", cot_data.get("swap_dealers")),
                ("Producer/Merchant", cot_data.get("producer_merchant")),
                ("Other Reportables", cot_data.get("other_reportables")),
                ("Non-Reportables", cot_data.get("non_reportables")),
            ]
            has_classes = any(isinstance(_as_dict(tc_val), dict) for _, tc_val in trader_classes)
            if has_classes:
                lines.extend([
                    "",
                    "| Trader Category | Long Contracts | Short Contracts | Spread Contracts | Net Contracts | % OI Long | % OI Short | 1W Long Chg | 1W Short Chg | 1W Net Change |",
                    "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
                ])
                try:
                    oi_num = float(oi_val) if oi_val is not None else 0.0
                except (TypeError, ValueError):
                    oi_num = 0.0
                for tc_name, raw_tc_val in trader_classes:
                    tc_val = _as_dict(raw_tc_val)
                    if not isinstance(tc_val, dict):
                        continue
                    long_c = tc_val.get("long_contracts")
                    short_c = tc_val.get("short_contracts")
                    spread_c = tc_val.get("spread_contracts")
                    net_c = tc_val.get("net_contracts")
                    if net_c is None and isinstance(long_c, (int, float)) and isinstance(short_c, (int, float)):
                        net_c = long_c - short_c
                    pct_l = tc_val.get("pct_of_oi_long")
                    if pct_l is None and oi_num > 0 and isinstance(long_c, (int, float)):
                        pct_l = (float(long_c) / oi_num) * 100.0
                    pct_s = tc_val.get("pct_of_oi_short")
                    if pct_s is None and oi_num > 0 and isinstance(short_c, (int, float)):
                        pct_s = (float(short_c) / oi_num) * 100.0
                    chg_l = tc_val.get("change_long")
                    chg_s = tc_val.get("change_short")
                    chg_net = tc_val.get("change_1w_net")
                    if chg_net is None and isinstance(chg_l, (int, float)) and isinstance(chg_s, (int, float)):
                        chg_net = chg_l - chg_s
                    lines.append(
                        f"| **{tc_name}** | {_fmt_num_val(long_c, 0)} | "
                        f"{_fmt_num_val(short_c, 0)} | "
                        f"{_fmt_num_val(spread_c, 0)} | "
                        f"{_fmt_num_val(net_c, 0, signed=True)} | "
                        f"{_fmt_num_val(pct_l, 1, '%')} | "
                        f"{_fmt_num_val(pct_s, 1, '%')} | "
                        f"{_fmt_num_val(chg_l, 0, signed=True)} | "
                        f"{_fmt_num_val(chg_s, 0, signed=True)} | "
                        f"{_fmt_num_val(chg_net, 0, signed=True)} |"
                    )
            lines.append("")
        else:
            lines.append(f"*CFTC {metal_label} COT data is not cached.*")
            lines.append("")


def _add_volatility(lines: List[str], vol_data: Any, vol_status: str) -> None:
    if vol_status.startswith("cached") and vol_data:
        vol_items: List[Dict[str, Any]] = []
        if isinstance(vol_data, dict) and ("index_symbol" in vol_data or "implied_volatility" in vol_data or "value" in vol_data):
            vol_items.append(vol_data)
        elif isinstance(vol_data, dict):
            for ck_k, ck_v in vol_data.items():
                cv = _as_dict(ck_v)
                if isinstance(cv, dict):
                    vol_items.append({"_key": ck_k, **cv})
        if vol_items:
            lines.extend([
                "### Commodity Volatility Breakdown (OVX / GVZ / VXSLV)",
                "| Index | Underlying | Close Date | Implied Vol | 1D Change | 52W Percentile | Regime |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            for vi in vol_items:
                idx = vi.get("index_symbol") or vi.get("symbol") or vi.get("_key", "N/A")
                iv_val = vi.get("implied_volatility", vi.get("value"))
                lines.append(
                    f"| **{idx}** | {vi.get('underlying_instrument', '-')} | `{vi.get('close_date', vi.get('as_of_date', 'N/A'))}` | "
                    f"`{_fmt_num_val(iv_val, 2)}` | `{_fmt_num_val(vi.get('change_1d_points'), 2, signed=True)}` | "
                    f"`{_fmt_num_val(vi.get('percentile_52w'), 1, '%')}` | {vi.get('regime_label', '-')} |"
                )
            lines.append("")


def _add_treasury_auctions(
    lines: List[str], a10_status: str, a10_data: Any, a13_data: Any, a13_status: str, recent_auc_data: Any,
    recent_auc_status: str,
) -> None:
    demand_rows: List[Tuple[str, Dict[str, Any]]] = []
    auction_history_rows: List[Tuple[str, Dict[str, Any]]] = []

    def _collect_auction_payload(label: str, payload: Any) -> None:
        if isinstance(payload, dict):
            if "latest_auction_date" in payload:
                demand_rows.append((label, payload))
            elif "auction_date" in payload:
                auction_history_rows.append((label, payload))
            else:
                for sub_k, sub_v in payload.items():
                    _collect_auction_payload(f"{label} ({sub_k})", sub_v)
        elif isinstance(payload, list):
            for row in payload:
                rd = _as_dict(row)
                if isinstance(rd, dict):
                    if "latest_auction_date" in rd:
                        demand_rows.append((label, rd))
                    else:
                        row_term = f"{rd.get('security_term', '')} {rd.get('security_type', '')}".strip() or label
                        auction_history_rows.append((row_term, rd))

    for a_st, ad, term_label in [
        (a10_status, a10_data, "10-Year Note"),
        (a13_status, a13_data, "13-Week Bill"),
        (recent_auc_status, recent_auc_data, "Recent Auctions"),
    ]:
        if a_st.startswith("cached") and ad:
            _collect_auction_payload(term_label, ad)

    if demand_rows:
        lines.extend([
            "### US Treasury Auction Demand Metrics",
            "| Security Term | Latest Auction Date | High Yield/Rate | Bid-to-Cover | Prior Mean BTC | Demand Delta |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for term_label, ad in demand_rows:
            rate_val = ad.get("latest_high_yield")
            if rate_val is None:
                rate_val = ad.get("latest_high_investment_rate")
            if rate_val is None:
                rate_val = ad.get("latest_high_discount_rate")
            lines.append(
                f"| **{term_label}** | {ad.get('latest_auction_date', 'N/A')} | "
                f"{rate_val if rate_val is not None else 'N/A'} | "
                f"{ad.get('latest_bid_to_cover_ratio', 'N/A')} | "
                f"{ad.get('prior_mean_bid_to_cover', 'N/A')} | "
                f"{ad.get('demand_delta', 'N/A')} |"
            )
        lines.append("")

    if auction_history_rows:
        lines.extend([
            "### US Treasury Completed Auction History",
            "| Security | Auction Date | Issue Date | High Yield/Rate | Bid-to-Cover | Offering (USD) | Accepted (USD) |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for term_label, row in auction_history_rows:
            rate_val = row.get("high_yield")
            if rate_val is None:
                rate_val = row.get("high_investment_rate")
            if rate_val is None:
                rate_val = row.get("high_discount_rate")
            sec_desc = f"{row.get('security_term', '')} {row.get('security_type', '')}".strip() or term_label
            lines.append(
                f"| **{sec_desc}** | `{row.get('auction_date', 'N/A')}` | `{row.get('issue_date', 'N/A')}` | "
                f"`{_fmt_num_val(rate_val, 3, '%')}` | `{_fmt_num_val(row.get('bid_to_cover_ratio'), 2)}` | "
                f"`{_fmt_num_val(row.get('offering_amount_usd'), 0)}` | `{_fmt_num_val(row.get('total_accepted_usd'), 0)}` |"
            )
        lines.append("")


def _add_national_debt(lines: List[str], debt_status: str, debt_data: Any) -> None:
    if debt_status.startswith("cached") and debt_data:
        lines.append("### US National Debt Public Accounting")
        debt_rows: List[Dict[str, Any]] = []
        if isinstance(debt_data, list):
            debt_rows = [_as_dict(r) for r in debt_data if isinstance(_as_dict(r), dict)]
        elif isinstance(debt_data, dict):
            if any(k in debt_data for k in ("record_date", "total_public_debt_usd", "total_public_debt_mil")):
                debt_rows = [debt_data]
            else:
                seen_dates: set[str] = set()
                for sub_val in debt_data.values():
                    sub_items = sub_val if isinstance(sub_val, list) else [sub_val]
                    for item in sub_items:
                        d_item = _as_dict(item)
                        if isinstance(d_item, dict) and any(
                            k in d_item for k in ("record_date", "total_public_debt_usd", "total_public_debt_mil")
                        ):
                            rdate = str(d_item.get("record_date") or "")
                            if rdate and rdate in seen_dates:
                                continue
                            if rdate:
                                seen_dates.add(rdate)
                            debt_rows.append(d_item)
                debt_rows.sort(key=lambda r: str(r.get("record_date") or ""), reverse=True)

        if len(debt_rows) == 1:
            dr0 = debt_rows[0]
            lines.extend([
                f"- **Record Date:** `{dr0.get('record_date', 'N/A')}`",
                f"- **Total Public Debt:** `{_fmt_usd_val(dr0.get('total_public_debt_usd', dr0.get('total_public_debt_mil')), 2)}`",
                f"- **Debt Held by Public:** `{_fmt_usd_val(dr0.get('debt_held_by_public_usd'), 2)}`",
                f"- **Intragovernmental Holdings:** `{_fmt_usd_val(dr0.get('intragovernmental_holdings_usd'), 2)}`",
                "",
            ])
        elif len(debt_rows) > 1:
            latest_d = debt_rows[0]
            lines.extend([
                f"- **Latest Record Date:** `{latest_d.get('record_date', 'N/A')}` | **Total Public Debt:** `{_fmt_usd_val(latest_d.get('total_public_debt_usd', latest_d.get('total_public_debt_mil')), 2)}` | **Observations:** `{len(debt_rows)}`",
                "",
                "| Record Date | Total Public Debt (USD) | Debt Held by Public (USD) | Intragovernmental Holdings (USD) |",
                "| :--- | :--- | :--- | :--- |",
            ])
            for dr in debt_rows:
                lines.append(
                    f"| `{dr.get('record_date', 'N/A')}` | "
                    f"`{_fmt_usd_val(dr.get('total_public_debt_usd', dr.get('total_public_debt_mil')), 2)}` | "
                    f"`{_fmt_usd_val(dr.get('debt_held_by_public_usd'), 2)}` | "
                    f"`{_fmt_usd_val(dr.get('intragovernmental_holdings_usd'), 2)}` |"
                )
            lines.append("")
        else:
            lines.append(f"```json\n{json.dumps(debt_data, ensure_ascii=False, indent=2, default=str)}\n```")
            lines.append("")


def _add_funding_and_margin(
    lines: List[str], nyfed_status: str, nyfed_data: Any, finra_data: Any, finra_status: str,
) -> None:
    if nyfed_status.startswith("cached") and isinstance(nyfed_data, dict):
        lines.append(f"### NY Fed Reference Rates (As of `{nyfed_data.get('as_of', 'N/A')}`)")
        ny_rates = nyfed_data.get("rates") or []
        if isinstance(ny_rates, list) and ny_rates:
            lines.extend([
                "| Rate | Label | Effective Date | Rate (%) | Volume ($B) | Target Range |",
                "| :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            for rr in ny_rates:
                if not isinstance(rr, dict):
                    continue
                t_from, t_to = rr.get("target_rate_from"), rr.get("target_rate_to")
                tgt = f"{t_from:.2f}%-{t_to:.2f}%" if t_from is not None and t_to is not None else "-"
                lines.append(
                    f"| **{rr.get('code', 'N/A')}** | {rr.get('label', '')} | `{rr.get('effective_date', 'N/A')}` | "
                    f"`{_fmt_num_val(rr.get('rate_percent'), 2, '%')}` | `{_fmt_num_val(rr.get('volume_in_billions'), 1)}` | {tgt} |"
                )
        spreads = nyfed_data.get("spreads_bps") or {}
        if isinstance(spreads, dict) and spreads:
            sp_txt = ", ".join(f"{k}: `{v:+.1f} bps`" if isinstance(v, (int, float)) else f"{k}: `{v}`" for k, v in spreads.items())
            lines.append(f"- **Money Market Spreads:** {sp_txt}")
        lines.append("")

    if finra_status.startswith("cached") and isinstance(finra_data, dict):
        if "short_pct" in finra_data or "short_volume" in finra_data:
            lines.extend([
                f"### FINRA Consolidated Short Volume (`{finra_data.get('symbol', 'Market')}` | Report Date: `{finra_data.get('report_date', 'N/A')}`)",
                f"- **Short Ratio:** `{_fmt_num_val(finra_data.get('short_pct'), 2, '%')}` "
                f"(Short Vol: `{_fmt_num_val(finra_data.get('short_volume'), 0)}` / Total FINRA Vol: `{_fmt_num_val(finra_data.get('finra_reported_total_volume'), 0)}`)",
                "",
            ])
        else:
            finra_rows = [
                (sym, _as_dict(entry))
                for sym, entry in sorted(finra_data.items())
                if isinstance(_as_dict(entry), dict)
            ]
            if finra_rows:
                lines.extend([
                    f"### FINRA Consolidated Short Volume Multi-Symbol Snapshot (`{len(finra_rows)}` Symbols)",
                    "| Symbol | Report Date | Short Vol | Exempt Vol | FINRA Total Vol | Short % |",
                    "| :--- | :--- | :--- | :--- | :--- | :--- |",
                ])
                for sym, fd in finra_rows:
                    lines.append(
                        f"| `{fd.get('symbol', sym)}` | `{fd.get('report_date', 'N/A')}` | "
                        f"{_fmt_num_val(fd.get('short_volume'), 0)} | {_fmt_num_val(fd.get('short_exempt_volume'), 0)} | "
                        f"{_fmt_num_val(fd.get('finra_reported_total_volume'), 0)} | `{_fmt_num_val(fd.get('short_pct'), 2, '%')}` |"
                    )
                lines.append("")


def _add_fred_series(lines: List[str], fred_data: Any, fred_status: str) -> None:
    if fred_status.startswith("cached") and fred_data:
        fred_items: List[Dict[str, Any]] = []
        if isinstance(fred_data, dict) and "series_id" in fred_data:
            fred_items.append(fred_data)
        elif isinstance(fred_data, dict):
            for fk, fv in fred_data.items():
                fd = _as_dict(fv)
                if isinstance(fd, dict):
                    fred_items.append(fd)
        if fred_items:
            lines.append("### FRED Official Macroeconomic Time Series")
            for fs in fred_items:
                pts = fs.get("points") or fs.get("observations") or []
                latest_pt = pts[-1] if isinstance(pts, list) and pts else None
                latest_str = (
                    f"`{latest_pt.get('value')}` on `{latest_pt.get('date')}`"
                    if isinstance(latest_pt, dict)
                    else "N/A"
                )
                lines.append(
                    f"#### `{fs.get('series_id', 'FRED')}` — {fs.get('label', 'Series')} "
                    f"(Source: `{fs.get('source', 'FRED')}` | Freq: `{fs.get('frequency', '-')}` | Unit: `{fs.get('unit', '-')}` | Latest: {latest_str})"
                )
                if isinstance(pts, list) and pts:
                    lines.extend(["| Date | Value |", "| :--- | :--- |"])
                    for pt in pts:
                        if isinstance(pt, dict):
                            lines.append(f"| `{pt.get('date', 'N/A')}` | `{pt.get('value', 'N/A')}` |")
                lines.append("")


def _add_us_snapshots(snapshot: MacroCorpusSnapshot, lines: List[str]) -> None:
    if snapshot.vault_observables_snapshots:
        for v_idx, v_snap in enumerate(snapshot.vault_observables_snapshots):
            raw_v_obs = v_snap.get("observables") or []
            us_v_obs = [
                vo for vo in raw_v_obs
                if isinstance(vo, dict) and _resolve_observable_region_and_scope(vo)[1] == "us"
            ]
            if us_v_obs:
                heading_prefix = (
                    "### Vault Archived Macro Observables (United States Only)"
                    if v_idx == 0
                    else "#### Archived Macro Observables Snapshot (United States Only)"
                )
                lines.extend([
                    f"{heading_prefix} (`{v_snap.get('file_name', 'Snapshot')}` | `{len(us_v_obs)}` US Observables — Thailand & Global/Non-US routed to `observables-th` / `observables-global`)",
                    "| Region | Observable ID | Provider | Indicator | Value | Unit | Observed Date |",
                    "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
                ])
                for vo in us_v_obs:
                    reg_lbl, _ = _resolve_observable_region_and_scope(vo)
                    lines.append(
                        f"| **{reg_lbl}** | `{vo.get('observable_id', 'N/A')}` | {vo.get('provider', 'N/A')} | {vo.get('indicator', 'N/A')} | "
                        f"`{vo.get('value', 'N/A')}` | {vo.get('unit', '')} | `{vo.get('observed_at', 'N/A')}` |"
                    )
                lines.append("")


def format_us_market_observables(snapshot: MacroCorpusSnapshot) -> str:
    """Part 03: US Market Telemetry (Yield Curve, Stress, COT, Commodity, Auctions, Debt).

    Fixes C01 & C06: Renders complete field payloads for all cached items.
    """
    obs = snapshot.market_observables
    lines = [
        "# US Macro Market Observables",
        "",
        "Real-time institutional telemetry captured from Federal Reserve, Treasury, OFR, and CFTC.",
        "",
    ]

    # 1. US Treasury Yield Curve
    _add_yield_curve(obs, lines)

    # 2. OFR Financial Stress Index
    _add_financial_stress(obs, lines)

    # 3. CFTC Commitments of Traders (COT) — Metals Positioning
    _add_futures_positions(obs, lines)

    # 4. Commodity Volatility, Auctions, Debt, NYFed Rates & FINRA Short Volume
    vol_status, _, vol_data = _extract_obs_payload(obs, "commodity_volatility")
    a10_status, _, a10_data = _extract_obs_payload(obs, "treasury_auction_10y")
    a13_status, _, a13_data = _extract_obs_payload(obs, "treasury_auction_13w")
    recent_auc_status, _, recent_auc_data = _extract_obs_payload(obs, "treasury_recent_auctions")
    debt_status, _, debt_data = _extract_obs_payload(obs, "us_national_debt")
    nyfed_status, _, nyfed_data = _extract_obs_payload(obs, "nyfed_rates")
    finra_status, _, finra_data = _extract_obs_payload(obs, "finra_shortvol")
    fred_status, _, fred_data = _extract_obs_payload(obs, "fred_macro_series")

    lines.extend([
        "## 4. Commodity Volatility, US Fiscal & Money Market Telemetry",
        f"- **Commodity Volatility Status:** `{vol_status}`",
        f"- **Treasury 10Y Auction Demand Status:** `{a10_status}`",
        f"- **Treasury 13W Auction Demand Status:** `{a13_status}`",
        f"- **Recent Completed Treasury Auctions Status:** `{recent_auc_status}`",
        f"- **US National Debt Status:** `{debt_status}`",
        f"- **NY Fed Reference Rates (SOFR/EFFR) Status:** `{nyfed_status}`",
        f"- **FINRA Short Volume Status:** `{finra_status}`",
        f"- **FRED Macro CSV Series Status:** `{fred_status}`",
        "",
    ])

    _add_volatility(lines, vol_data, vol_status)

    # Support AuctionDemandSnapshot dict, list of TreasuryAuctionResult dicts, and composite dicts
    _add_treasury_auctions(lines, a10_status, a10_data, a13_data, a13_status, recent_auc_data, recent_auc_status)
    _add_national_debt(lines, debt_status, debt_data)
    _add_funding_and_margin(lines, nyfed_status, nyfed_data, finra_data, finra_status)
    _add_fred_series(lines, fred_data, fred_status)
    _add_us_snapshots(snapshot, lines)

    return "\n".join(lines)
