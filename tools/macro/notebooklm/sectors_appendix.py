"""Sector rotation and the structured appendix."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from application.macro.notebooklm_export_ports import MacroCorpusSnapshot
from core.macro.sanitizers import is_false_credit_spread_warning, sanitize_macro_report_copy
from tools.macro.notebooklm.shared import _as_dict, _compact_json, _fmt_num_val


def _point_dedupe_key(pt: Any) -> str:
    if isinstance(pt, dict):
        date_val = pt.get("as_of") or pt.get("date")
        if date_val is not None:
            return f"d:{date_val}"
        return json.dumps(pt, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    if isinstance(pt, list):
        return json.dumps(pt, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return repr(pt)


def _transition_dedupe_key(ev: Any) -> str:
    if isinstance(ev, dict):
        eid = ev.get("event_id")
        if eid:
            return f"id:{eid}"
        return (
            f"t:{ev.get('timeframe')}|{ev.get('changed_at')}|{ev.get('confirmed_at')}|"
            f"{ev.get('from_quadrant')}>{ev.get('to_quadrant')}|{ev.get('event_type')}"
        )
    return json.dumps(ev, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _compact_sector_rotation(sec: Any, max_points: Optional[int] = None) -> Any:
    """Serialize Sector Rotation payload cleanly without duplicating identical curves 32x.

    Preserves full untruncated `latest_snapshot` curves (unless `max_points` is set)
    and deduplicates redundant `history` / `relative_price_history` points across
    `historical_snapshots` against `latest_snapshot`, retaining every unique point,
    quadrant transition, return metric, and `evidence_ref`.
    """
    sec_dict = _as_dict(sec)
    if not isinstance(sec_dict, dict):
        return sec_dict

    def _serialize_snap(snap_obj: Any) -> Any:
        snap_d = _as_dict(snap_obj)
        if not isinstance(snap_d, dict) or not isinstance(snap_d.get("rows"), list):
            return snap_d
        out_snap = dict(snap_d)
        if max_points is None:
            out_snap["rows"] = [
                _as_dict(row) if not isinstance(row, dict) else dict(row)
                for row in snap_d["rows"]
            ]
            return out_snap
        trimmed_rows = []
        for row in snap_d["rows"]:
            row_d = _as_dict(row) if not isinstance(row, dict) else row
            if not isinstance(row_d, dict):
                trimmed_rows.append(row_d)
                continue
            r_copy = dict(row_d)
            for hist_key in ("history", "relative_price_history"):
                hist = r_copy.get(hist_key)
                if isinstance(hist, dict):
                    new_hist = {}
                    for tf, pts in hist.items():
                        if isinstance(pts, list) and len(pts) > max_points:
                            new_hist[tf] = pts[-max_points:]
                        else:
                            new_hist[tf] = pts
                    r_copy[hist_key] = new_hist
                elif isinstance(hist, list) and len(hist) > max_points:
                    r_copy[hist_key] = hist[-max_points:]
            trimmed_rows.append(r_copy)
        out_snap["rows"] = trimmed_rows
        return out_snap

    out = dict(sec_dict)
    if isinstance(out.get("rows"), list):
        out = _serialize_snap(out)
    for k in ("latest_snapshot", "snapshot"):
        if k in out and out[k] is not None:
            out[k] = _serialize_snap(out[k])
    # Avoid repeating the identical latest snapshot twice under both keys.
    if (
        out.get("latest_snapshot") is not None
        and out.get("snapshot") is not None
        and out["snapshot"] == out["latest_snapshot"]
    ):
        out.pop("snapshot", None)

    latest_snap = out.get("latest_snapshot") or out.get("snapshot")
    latest_id = str(latest_snap.get("snapshot_id") or "") if isinstance(latest_snap, dict) else ""
    latest_curves: Dict[tuple[str, str], Any] = {}
    latest_transitions: Dict[str, set[str]] = {}

    def _row_curve_key(row_obj: Dict[str, Any]) -> str:
        return str(row_obj.get("ticker") or row_obj.get("sector_key") or row_obj.get("name") or "").strip().upper()

    if max_points is None and isinstance(latest_snap, dict) and isinstance(latest_snap.get("rows"), list):
        for row in latest_snap["rows"]:
            if not isinstance(row, dict):
                continue
            ticker_key = _row_curve_key(row)
            if not ticker_key:
                continue
            for hist_key in ("history", "relative_price_history"):
                hist = row.get(hist_key)
                if isinstance(hist, dict):
                    tf_map: Dict[str, Any] = {}
                    for tf, pts in hist.items():
                        if isinstance(pts, list):
                            tf_map[tf] = {_point_dedupe_key(p) for p in pts}
                        else:
                            tf_map[tf] = pts
                    latest_curves[(ticker_key, hist_key)] = tf_map
                elif isinstance(hist, list):
                    latest_curves[(ticker_key, hist_key)] = {_point_dedupe_key(p) for p in hist}
            q_trans = row.get("quadrant_transitions")
            if isinstance(q_trans, list) and q_trans:
                latest_transitions[ticker_key] = {_transition_dedupe_key(ev) for ev in q_trans}

    def _dedupe_hist_row(row_d: Dict[str, Any]) -> Dict[str, Any]:
        ticker_key = _row_curve_key(row_d)
        r_copy = dict(row_d)
        deduped_any = False
        for hist_key in ("history", "relative_price_history"):
            hist = r_copy.get(hist_key)
            ref = latest_curves.get((ticker_key, hist_key))
            if hist is None or ref is None:
                continue
            if isinstance(hist, dict) and isinstance(ref, dict):
                delta_dict: Dict[str, Any] = {}
                for tf, pts in hist.items():
                    ref_pts = ref.get(tf)
                    if isinstance(pts, list) and isinstance(ref_pts, set):
                        extra = [p for p in pts if _point_dedupe_key(p) not in ref_pts]
                        if extra:
                            delta_dict[tf] = extra
                    elif pts != ref_pts:
                        delta_dict[tf] = pts
                r_copy.pop(hist_key, None)
                if delta_dict:
                    r_copy[f"{hist_key}_delta"] = delta_dict
                deduped_any = True
            elif isinstance(hist, list) and isinstance(ref, set):
                extra = [p for p in hist if _point_dedupe_key(p) not in ref]
                r_copy.pop(hist_key, None)
                if extra:
                    r_copy[f"{hist_key}_delta"] = extra
                deduped_any = True
        q_trans = r_copy.get("quadrant_transitions")
        ref_trans = latest_transitions.get(ticker_key)
        if isinstance(q_trans, list) and ref_trans is not None:
            extra_trans = [ev for ev in q_trans if _transition_dedupe_key(ev) not in ref_trans]
            r_copy.pop("quadrant_transitions", None)
            if extra_trans:
                r_copy["quadrant_transitions_delta"] = extra_trans
            r_copy["quadrant_transitions_deduped_against_latest"] = True
        if deduped_any:
            r_copy["history_deduped_against_latest"] = True
        return r_copy

    if isinstance(out.get("historical_snapshots"), list):
        serialized_hist = []
        has_latest_refs = bool(latest_curves or latest_transitions)
        for h in out["historical_snapshots"]:
            if isinstance(h, dict) and h.get("snapshot") is not None:
                hc = dict(h)
                snap_val = _serialize_snap(hc["snapshot"])
                hist_sid = str(hc.get("snapshot_id") or (snap_val.get("snapshot_id") if isinstance(snap_val, dict) else "") or "")
                if max_points is None and has_latest_refs and isinstance(snap_val, dict):
                    if latest_id and hist_sid == latest_id:
                        snap_copy = {sk: sv for sk, sv in snap_val.items() if sk != "rows"}
                        snap_copy["rows_rendered_in_latest_snapshot"] = True
                        hc["snapshot"] = snap_copy
                    elif isinstance(snap_val.get("rows"), list):
                        snap_copy = dict(snap_val)
                        snap_copy["rows"] = [
                            _dedupe_hist_row(r) if isinstance(r, dict) else r
                            for r in snap_val["rows"]
                        ]
                        hc["snapshot"] = snap_copy
                    else:
                        hc["snapshot"] = snap_val
                else:
                    hc["snapshot"] = snap_val
                serialized_hist.append(hc)
            elif isinstance(h, dict) and isinstance(h.get("rows"), list):
                flat_snap = _serialize_snap(h)
                if max_points is None and has_latest_refs and isinstance(flat_snap, dict) and isinstance(flat_snap.get("rows"), list):
                    flat_snap["rows"] = [
                        _dedupe_hist_row(r) if isinstance(r, dict) else r
                        for r in flat_snap["rows"]
                    ]
                serialized_hist.append(flat_snap)
            else:
                serialized_hist.append(h)
        out["historical_snapshots"] = serialized_hist
    return out


def format_sector_rotation(snapshot: MacroCorpusSnapshot) -> str:
    """Part 06: Sector Rotation Dashboard Snapshot & Historical Metrics."""
    sec = snapshot.sector_rotation
    lines = [
        "# Sector Rotation & Industry Relative Strength",
        "",
    ]
    if not sec:
        lines.append("*No Sector Rotation snapshot is available in runtime store.*")
        return "\n".join(lines)

    state = sec.get("state") or {}
    latest_snap = sec.get("latest_snapshot") or sec.get("snapshot") or (
        sec if isinstance(sec.get("rows"), list) and sec.get("rows") else {}
    )
    hist_snaps = sec.get("historical_snapshots") or []
    rows = latest_snap.get("rows") if isinstance(latest_snap, dict) else None

    leading_list: List[str] = []
    weakening_list: List[str] = []
    lagging_list: List[str] = []
    improving_list: List[str] = []
    if isinstance(rows, list) and rows:
        for r in rows:
            if not isinstance(r, dict):
                continue
            q = r.get("quadrant")
            label = f"{r.get('ticker', '?')} ({r.get('name', '').split('(')[0].strip()})"
            if q == "Leading":
                leading_list.append(label)
            elif q == "Weakening":
                weakening_list.append(label)
            elif q == "Lagging":
                lagging_list.append(label)
            elif q == "Improving":
                improving_list.append(label)

    top_leaders = (
        state.get("leading_sectors")
        or sec.get("leaders")
        or leading_list
    )
    bottom_laggards = (
        state.get("lagging_sectors")
        or sec.get("laggards")
        or lagging_list
    )
    as_of_dt = state.get("latest_as_of") or state.get("updated_at") or (latest_snap.get("as_of_date") if isinstance(latest_snap, dict) else None) or "N/A"
    snap_id = state.get("latest_snapshot_id") or (latest_snap.get("snapshot_id") if isinstance(latest_snap, dict) else None) or "N/A"
    derived_regime = state.get("current_regime")
    if not derived_regime and isinstance(rows, list) and rows:
        derived_regime = (
            f"{len(leading_list)} Leading / {len(improving_list)} Improving / "
            f"{len(weakening_list)} Weakening / {len(lagging_list)} Lagging vs "
            f"{latest_snap.get('benchmark', 'SPY')}"
        )

    lines.extend([
        f"- **State Timestamp / As-Of Date:** `{as_of_dt}`",
        f"- **Latest Snapshot ID:** `{snap_id}`",
        f"- **Current RRG Regime Breakdown:** `{derived_regime or 'N/A'}`",
        f"- **Leading Sectors:** `{', '.join(top_leaders) if isinstance(top_leaders, list) and top_leaders else 'None'}`",
        f"- **Improving Sectors:** `{', '.join(improving_list) if improving_list else 'None'}`",
        f"- **Weakening Sectors:** `{', '.join(weakening_list) if weakening_list else 'None'}`",
        f"- **Lagging Sectors:** `{', '.join(bottom_laggards) if isinstance(bottom_laggards, list) and bottom_laggards else 'None'}`",
        "",
    ])
    if sec.get("summary"):
        lines.extend([f"- **Summary:** {sec.get('summary')}", ""])

    if isinstance(latest_snap, dict) and isinstance(rows, list) and rows:
        bm_ret = latest_snap.get("benchmark_returns_pct") or {}
        if isinstance(bm_ret, dict) and bm_ret:
            bm_str = ", ".join(f"{k}: `{_fmt_num_val(v, 2, '%', signed=True)}`" for k, v in bm_ret.items())
            lines.append(f"- **Benchmark ({latest_snap.get('benchmark', 'SPY')}) Returns:** {bm_str}")
            lines.append("")

        lines.extend([
            "## Current 11-Sector RRG & Relative Performance Table",
            "| Ticker | Sector | Quadrant | RS | Rel Trend | Rel Mom | Mom Dir | Changed At | 1W / 1M / 3M / 6M / 1Y / YTD Abs (%) | 1W / 1M / 3M / 6M / 1Y / YTD Excess (pp) | 1W / 1M / 3M / 6M / 1Y / YTD Rel (%) |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        confirmed_transitions: List[Tuple[str, str, Dict[str, Any]]] = []
        provisional_transitions: List[Tuple[str, str, Dict[str, Any]]] = []
        horizons = (
            ("1w", "1W"),
            ("1m", "1M"),
            ("3m", "3M"),
            ("6m", "6M"),
            ("1y", "1Y"),
            ("ytd", "YTD"),
        )
        for r in rows:
            if not isinstance(r, dict):
                continue
            rets = r.get("returns_pct") or {}
            rmets = r.get("return_metrics") or {}
            abs_vals = []
            exc_vals = []
            rel_vals = []
            for lower_k, upper_k in horizons:
                rm_entry = rmets.get(upper_k) or rmets.get(lower_k) or {}
                v_abs = rets.get(f"{upper_k}_absolute_pct")
                if v_abs is None:
                    v_abs = rets.get(lower_k)
                if v_abs is None and isinstance(rm_entry, dict):
                    v_abs = rm_entry.get("absolute_return_pct")
                abs_vals.append(_fmt_num_val(v_abs, 1, signed=True))

                v_exc = rets.get(f"{upper_k}_excess_pp")
                if v_exc is None:
                    v_exc = rets.get(f"{upper_k}_excess_pct")
                if v_exc is None and isinstance(rm_entry, dict):
                    v_exc = rm_entry.get("excess_return_pp")
                exc_vals.append(_fmt_num_val(v_exc, 1, signed=True))

                v_rel = rets.get(f"{upper_k}_relative_pct")
                if v_rel is None and isinstance(rm_entry, dict):
                    v_rel = rm_entry.get("relative_return_pct")
                rel_vals.append(_fmt_num_val(v_rel, 1, signed=True))

            lines.append(
                f"| `{r.get('ticker', '?')}` | {r.get('name', 'N/A')} | **{r.get('quadrant', 'N/A')}** | "
                f"`{_fmt_num_val(r.get('relative_strength'), 2)}` | `{_fmt_num_val(r.get('relative_trend'), 2)}` | "
                f"`{_fmt_num_val(r.get('relative_momentum'), 2)}` | {r.get('momentum_direction', 'N/A')} | "
                f"`{r.get('quadrant_changed_at', 'N/A')}` | `{' / '.join(abs_vals)}` | "
                f"`{' / '.join(exc_vals)}` | `{' / '.join(rel_vals)}` |"
            )
            for ev in r.get("quadrant_transitions") or []:
                if isinstance(ev, dict):
                    dt_ev = str(ev.get("confirmed_at") or ev.get("changed_at") or "")
                    ev_type = str(ev.get("event_type") or "").strip().lower()
                    if ev_type == "transition":
                        provisional_transitions.append((dt_ev, str(r.get("ticker", "?")), ev))
                    else:
                        confirmed_transitions.append((dt_ev, str(r.get("ticker", "?")), ev))
        lines.append("")

        if confirmed_transitions:
            confirmed_transitions.sort(key=lambda x: x[0], reverse=True)
            lines.extend([
                "## Confirmed Sector Quadrant Transitions",
                "| Date | Ticker | Timeframe | From | To | Event Type |",
                "| :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            for dt_ev, tk, ev in confirmed_transitions:
                lines.append(
                    f"| `{dt_ev}` | `{tk}` | `{ev.get('timeframe', 'daily')}` | "
                    f"{ev.get('from_quadrant', 'N/A')} | **{ev.get('to_quadrant', 'N/A')}** | `{ev.get('event_type', 'confirmed_transition')}` |"
                )
            lines.append("")

        if provisional_transitions:
            provisional_transitions.sort(key=lambda x: x[0], reverse=True)
            lines.extend([
                "## Provisional / Single-Day Sector Quadrant Transitions",
                "| Date | Ticker | Timeframe | From | To | Event Type |",
                "| :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            for dt_ev, tk, ev in provisional_transitions:
                lines.append(
                    f"| `{dt_ev}` | `{tk}` | `{ev.get('timeframe', 'daily')}` | "
                    f"{ev.get('from_quadrant', 'N/A')} | **{ev.get('to_quadrant', 'N/A')}** | `{ev.get('event_type', 'transition')}` |"
                )
            lines.append("")
    elif latest_snap:
        lines.extend([
            "## Current Snapshot Payload",
            f"```json\n{json.dumps(latest_snap, ensure_ascii=False, indent=2, default=str)}\n```",
            "",
        ])

    if hist_snaps:
        lines.extend([
            f"## Retained Historical Sector Snapshots ({len(hist_snaps)})",
            "| Snapshot ID | As Of Date | Available Sectors | Leaders |",
            "| :--- | :--- | :--- | :--- |",
        ])
        for hs in hist_snaps:
            if not isinstance(hs, dict):
                continue
            s_id = hs.get("snapshot_id", "N/A")
            h_snap = hs.get("snapshot") or {}
            h_as_of = h_snap.get("as_of_date", "N/A") if isinstance(h_snap, dict) else "N/A"
            h_avail = h_snap.get("available_sectors", "N/A") if isinstance(h_snap, dict) else "N/A"
            h_leaders = [
                str(hr.get("ticker"))
                for hr in (h_snap.get("rows") or [])
                if isinstance(hr, dict) and hr.get("quadrant") == "Leading"
            ] if isinstance(h_snap, dict) else []
            lines.append(f"| `{s_id}` | `{h_as_of}` | `{h_avail}` | `{', '.join(h_leaders) if h_leaders else 'Available in store'}` |")
        lines.append("")

    return "\n".join(lines)


def format_structured_appendix(snapshot: MacroCorpusSnapshot) -> str:
    """Part 08: Structured Appendix preserving all raw schema fields and formulas.

    Fixes C07: In addition to indicator points, appends full raw JSON blocks for strategy report,
    market observables, Thailand hard data, sector rotation, and news funnel.
    """
    lines = [
        "# Structured Appendix & Lineage Mappings",
        "",
        "Preserves complete raw payloads, mathematical inputs, formulas, and unrendered fields.",
        "",
        "## 1. Indicator Series Data Points",
    ]

    for s in snapshot.indicator_series:
        series_lines = [
            f"### Series: {s.get('label')} (`{s.get('series_key')}`)",
            f"- **Indicator ID:** `{s.get('indicator_id')}`",
            f"- **Unit:** `{s.get('unit')}`",
            f"- **Points count:** `{len(s.get('points', []))}`",
        ]
        if s.get("error"):
            series_lines.append(f"- **Load Error:** `{s.get('error')}`")
        series_lines.extend([
            "```json",
            json.dumps(s, ensure_ascii=False, indent=2, default=str),
            "```",
            "",
        ])
        lines.extend(series_lines)

    latest_hy_safe = is_false_credit_spread_warning(
        (snapshot.latest_report or {}).get("observable_registry") if isinstance(snapshot.latest_report, dict) else None
    )

    # C07 addition: Full raw Strategy Report JSON (sanitized against legacy false warnings/disclaimers)
    if snapshot.latest_report:
        lines.extend([
            "## 2. Complete Strategy Report Canonical Payload",
            "```json:latest_report",
            json.dumps(
                sanitize_macro_report_copy(
                    snapshot.latest_report,
                    suppress_unsubstantiated_legacy_credit_warning=latest_hy_safe,
                    strip_legacy_missing_spread_disclaimer=True,
                ),
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            "```",
            "",
        ])

    # C07 addition: Full raw Market Observables JSON
    if snapshot.market_observables:
        lines.extend([
            "## 3. Complete Market Observables Telemetry Snapshot",
            "```json:market_observables",
            json.dumps(snapshot.market_observables, ensure_ascii=False, indent=2, default=str),
            "```",
            "",
        ])

    # C07 addition: Full raw Thailand Hard Data JSON
    if snapshot.thailand_hard_data:
        lines.extend([
            "## 4. Complete Thailand Official Hard Data Payload",
            "```json:thailand_hard_data",
            json.dumps(snapshot.thailand_hard_data, ensure_ascii=False, indent=2, default=str),
            "```",
            "",
        ])

    # C07 addition: Complete untruncated Sector Rotation Payload (compact & history-deduplicated)
    if snapshot.sector_rotation:
        lines.extend([
            "## 5. Complete Sector Rotation Telemetry Payload",
            "```json:sector_rotation",
            _compact_json(_compact_sector_rotation(snapshot.sector_rotation)),
            "```",
            "",
        ])

    if snapshot.daily_digest:
        lines.extend([
            "## 6. Complete Daily Intelligence Digest Payload",
            "```json:daily_digest",
            json.dumps(snapshot.daily_digest, ensure_ascii=False, indent=2, default=str),
            "```",
            "",
        ])

    if snapshot.weekly_digest:
        lines.extend([
            "## 7. Complete Weekly Intelligence Digest Payload",
            "```json:weekly_digest",
            json.dumps(snapshot.weekly_digest, ensure_ascii=False, indent=2, default=str),
            "```",
            "",
        ])

    if snapshot.historical_reports:
        sanitized_hist = [
            sanitize_macro_report_copy(
                h,
                suppress_unsubstantiated_legacy_credit_warning=latest_hy_safe,
                strip_legacy_missing_spread_disclaimer=True,
            )
            if isinstance(h, dict)
            else h
            for h in snapshot.historical_reports
        ]
        lines.extend([
            "## 8. Complete Historical Macro Reports Payload",
            "```json:historical_reports",
            _compact_json(sanitized_hist),
            "```",
            "",
        ])

    if snapshot.news_funnel:
        lines.extend([
            "## 9. Complete Macro News Funnel Payload",
            "```json:news_funnel",
            _compact_json(snapshot.news_funnel),
            "```",
            "",
        ])

    if snapshot.catalog_notes:
        catalog_index = [
            {
                **{k: v for k, v in note.items() if k not in ("full_body", "body_snippet")},
                "full_body_rendered_in": "observables-global",
            }
            if isinstance(note, dict)
            else note
            for note in snapshot.catalog_notes
        ]
        lines.extend([
            "## 10. Complete Knowledge Catalog Notes Index & Provenance",
            "```json:catalog_notes",
            _compact_json(catalog_index),
            "```",
            "",
        ])

    if snapshot.narrative_contexts or snapshot.strategy_markdown_reports or snapshot.vault_observables_snapshots or snapshot.digest_history:
        strategy_md_index = [
            {
                **{k: v for k, v in sm.items() if k != "content"},
                "content_rendered_in": "observables-global",
            }
            if isinstance(sm, dict)
            else sm
            for sm in (snapshot.strategy_markdown_reports or [])
        ]
        lines.extend([
            "## 11. Extended Vault Baselines, Strategy Reports, Archived Observables & Digest History",
            "```json:extended_macro_archive",
            _compact_json(
                {
                    "narrative_contexts": snapshot.narrative_contexts,
                    "strategy_markdown_reports": strategy_md_index,
                    "vault_observables_snapshots": snapshot.vault_observables_snapshots,
                    "digest_history": snapshot.digest_history,
                }
            ),
            "```",
            "",
        ])

    if snapshot.metadata:
        lines.extend([
            "## 12. Snapshot Metadata & Warnings",
            "```json:metadata",
            json.dumps(snapshot.metadata, ensure_ascii=False, indent=2, default=str),
            "```",
            "",
        ])

    return "\n".join(lines)
