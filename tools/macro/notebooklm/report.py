"""The research guide, the current macro report and the past reports."""
from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Dict, List, Tuple

from application.macro.notebooklm_export_ports import MacroCorpusSnapshot
from core.macro.sanitizers import is_false_credit_spread_warning, sanitize_macro_report_copy
from tools.macro.notebooklm.shared import (
    _extract_obs_payload,
    _fmt_num_val,
    _resolve_observable_region_and_scope,
)


def _resolve_thailand_fiscal_health(
    fh: Dict[str, Any],
    snapshot: MacroCorpusSnapshot,
) -> Tuple[Dict[str, Any], str]:
    """Backfill Thailand Fiscal Health from live/fallback MOF Debt or Thai Hard Data using Decimal math.

    Prevents `01-current-macro-report.md` from displaying `Debt/GDP N/A` when verified or
    offline-fallback MOF Thailand Public Debt telemetry is present in the same export bundle.
    Returns `(enriched_fh_dict, freshness_suffix)`.
    """
    enriched = dict(fh)
    freshness_suffix = ""
    has_ratio = enriched.get("debt_to_gdp_pct") is not None
    has_total = enriched.get("public_debt_million_thb") is not None

    if not has_ratio or not has_total:
        mof_st, _, mof_data = _extract_obs_payload(snapshot.market_observables or {}, "mof_th_public_debt")
        if mof_st.startswith("cached") and isinstance(mof_data, dict):
            if not has_ratio and mof_data.get("debt_to_gdp_pct") is not None:
                enriched["debt_to_gdp_pct"] = mof_data.get("debt_to_gdp_pct")
                has_ratio = True
            if not has_total and mof_data.get("total_debt_thb") is not None:
                try:
                    total_d = Decimal(str(mof_data["total_debt_thb"]))
                    enriched["public_debt_million_thb"] = float(
                        (total_d / Decimal("1000000")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                    )
                    has_total = True
                except (InvalidOperation, ValueError, TypeError):
                    pass
            rep_month = str(mof_data.get("reporting_month") or "").strip()
            if mof_data.get("is_stale"):
                freshness_suffix = (
                    f" [STALE / OFFLINE VAULT FALLBACK, Month `{rep_month}`]"
                    if rep_month
                    else " [STALE / OFFLINE VAULT FALLBACK]"
                )
            elif rep_month:
                freshness_suffix = f" (MOF Month `{rep_month}`)"

    if not has_ratio and isinstance(snapshot.thailand_hard_data, dict):
        records = snapshot.thailand_hard_data.get("records") or snapshot.thailand_hard_data.get("indicators") or []
        rec_iter = records.values() if isinstance(records, dict) else (records if isinstance(records, list) else [])
        for rec in rec_iter:
            if not isinstance(rec, dict):
                continue
            label_l = str(rec.get("indicator") or rec.get("label") or rec.get("indicator_id") or "").lower()
            if "debt to gdp" in label_l or "debt_to_gdp" in label_l:
                if rec.get("value") is not None:
                    enriched["debt_to_gdp_pct"] = rec.get("value")
                    has_ratio = True
                    rec_per = str(rec.get("period") or rec.get("as_of") or "").strip()
                    rec_st = str(rec.get("status") or "").lower()
                    if not freshness_suffix and rec_per:
                        if rec_st == "stale":
                            freshness_suffix = f" [STALE / OFFLINE VAULT FALLBACK, Period `{rec_per}`]"
                        else:
                            freshness_suffix = f" (Period `{rec_per}`)"
                    break

    if has_ratio and str(enriched.get("status") or "").strip().lower() in ("", "unknown", "n/a"):
        try:
            ratio_d = Decimal(str(enriched["debt_to_gdp_pct"]))
            limit_d = Decimal(str(enriched.get("statutory_limit_pct") or "70.0"))
            enriched["status"] = "within_ceiling" if ratio_d <= limit_d else "exceeds_ceiling"
        except (InvalidOperation, ValueError, TypeError):
            pass

    return enriched, freshness_suffix


def format_research_guide(snapshot: MacroCorpusSnapshot) -> str:
    """Part 00: Research Guide, Corpus Inventory, and Citation Handbook."""
    counts = snapshot.metadata.get("counts", {})
    warnings = snapshot.metadata.get("warnings", [])
    obs_total = len(snapshot.market_observables) or int(counts.get("market_observables_total") or 0)
    obs_cached = sum(
        1
        for v in snapshot.market_observables.values()
        if (isinstance(v, dict) and (str(v.get("status") or "").startswith("cached") or ("status" not in v and bool(v))))
        or (not isinstance(v, dict) and v is not None)
    ) or int(counts.get("market_observables_cached") or 0)
    obs_status = f"{obs_cached}/{obs_total} Cached" if obs_total else "Empty"

    lines = [
        "# Macro Research Companion Guide & Evidence Catalog",
        "",
        f"- **Snapshot Timestamp (UTC):** `{snapshot.snapshot_at}`",
        f"- **Active Strategy Report ID:** `{snapshot.strategy_report_id or 'None'}`",
        f"- **Historical Reports Retained:** `{counts.get('historical_reports', len(snapshot.historical_reports))}`",
        f"- **Regional / Global Notes:** `{counts.get('catalog_notes', len(snapshot.catalog_notes))}`",
        f"- **Market Observables Cached:** `{obs_cached} / {obs_total}`",
        "",
        "---",
        "",
        "Large source families are split into numbered `-part-` files; read all parts in order for the complete text.",
        "",
        "## 1. System Role & Scope Invariant",
        "This Notebook serves exclusively as a **Research Companion** for the user.",
        "- **What this Notebook does:** Answers questions, explains macro indicators, tracks conflicting data points, audits assumptions, and provides grounded citations against official sources.",
        "- **What this Notebook NEVER does:** It does not trigger portfolio rebalancing, generate automated podcasts/audio, execute trades, or modify the live conviction scoring of the Trinity Wealth Engine.",
        "- **Strict Country Isolation & Freshness Rule:** NEVER mix macroeconomic metrics across countries (e.g., never cite Euro Area CPI as US CPI, never mix US Treasury yields/debt with ThaiBMA/MOF Thailand data). Live market telemetry in `observables-us-001.md`, `observables-th-001.md`, and `observables-global-001.md` supersedes older strategy report snapshot prose when observation dates are newer. Always disclose `stale` / offline vault fallback / unavailable upstream feed status when citing affected metrics.",
        "",
        "## 2. Recommended Research Questions",
        "1. *'What are the core contradictions between the current US Treasury yield curve and the OFR Financial Stress Index?'*",
        "2. *'How has foreign investor flow in Thailand (SET) shifted over the last 30 days relative to the US-TH policy rate spread?'*",
        "3. *'Are the macroeconomic assumptions in the latest strategy report fully substantiated by the official hard data?'*",
        "4. *'What tail risk scenarios are highlighted in the report, and what is our hedging stance?'*",
        "5. *'What are the primary divergence points between quantitative signals and narrative themes?'*",
        "",
        "## 3. Data Integrity & Provenance Index",
        "| Source Family | Description | Record Count | Status |",
        "| :--- | :--- | :--- | :--- |",
        f"| **Strategy Report** | Latest committed macro stance & allocation | {1 if snapshot.latest_report else 0} | {'Active' if snapshot.latest_report else 'Missing'} |",
        f"| **Historical Reports** | Retained broker-committed strategy directions | {len(snapshot.historical_reports)} | Available |",
        f"| **Knowledge Catalog** | Regional snapshots (US, TH, Euro, Asia, Global) | {len(snapshot.catalog_notes)} | Available |",
        f"| **Indicator Series** | Historical series points for dashboard indicators | {len(snapshot.indicator_series)} | Loaded |",
        f"| **Market Observables** | {obs_total} Institutional market telemetry feeds | {len(snapshot.market_observables)} | {obs_status} |",
        f"| **Thailand Hard Data** | NESDC, BOT, TPSO, and MOF official data | {1 if snapshot.thailand_hard_data else 0} | {'Loaded' if snapshot.thailand_hard_data else 'Missing'} |",
        f"| **Sector Rotation** | Sector momentum & relative strength metrics | {1 if snapshot.sector_rotation else 0} | {'Loaded' if snapshot.sector_rotation else 'Missing'} |",
        f"| **News & References** | High-impact events (pending + synthesized), filtered & raw candidates | {len(snapshot.news_funnel.get('pending', [])) + len(snapshot.news_funnel.get('synthesized', [])) + len(snapshot.news_funnel.get('filtered', [])) + len(snapshot.news_funnel.get('raw_candidates', []))} | Available |",
        f"| **Daily Digest (@Digest)** | Market mood, transmission chain, daily news & YouTube synthesis | {len((snapshot.daily_digest or {}).get('items') or [])} | {'Loaded' if snapshot.daily_digest else 'Not Cached'} |",
        f"| **Weekly Digest (@Digest)** | 7-day macro evolution, portfolio matrix & contrarian pitches | {len((snapshot.weekly_digest or {}).get('items') or [])} | {'Loaded' if snapshot.weekly_digest else 'Not Cached'} |",
        f"| **Narrative & Strategy Archive** | NarrativeContext JSONs ({len(snapshot.narrative_contexts)}), Strategy MDs ({len(snapshot.strategy_markdown_reports)}), Vault Obs ({len(snapshot.vault_observables_snapshots)}) | {len(snapshot.narrative_contexts) + len(snapshot.strategy_markdown_reports) + len(snapshot.vault_observables_snapshots)} | {'Loaded' if (snapshot.narrative_contexts or snapshot.strategy_markdown_reports or snapshot.vault_observables_snapshots) else 'Empty'} |",
        "",
    ]

    if warnings:
        lines.append("## 4. Warnings & Data Gaps")
        for w in warnings:
            lines.append(f"- ⚠️ {w}")
        lines.append("")

    return "\n".join(lines)


def _format_sector_analysis_lines(sector_analysis: Any) -> List[str]:
    """Render Sector Strategy Breakdown for both canonical dict and legacy list schemas."""
    if not sector_analysis:
        return []
    lines = ["## 11. Sector Strategy Breakdown"]
    if isinstance(sector_analysis, dict):
        status = sector_analysis.get("analysis_status") or "unavailable"
        snap_id = sector_analysis.get("snapshot_id") or "unavailable"
        as_of = sector_analysis.get("as_of_date") or "unavailable"
        lines.append(
            f"- **Analysis Status:** `{status}` | **Snapshot:** `{snap_id}` (as of `{as_of}`)"
        )
        if sector_analysis.get("unavailable_reason"):
            lines.append(f"- **Unavailable Reason:** `{sector_analysis['unavailable_reason']}`")
        summary = sector_analysis.get("summary_th") or sector_analysis.get("summary")
        if summary:
            lines.append(f"- **Summary:** {summary}")
        resolved_metrics = sector_analysis.get("resolved_metrics")
        if isinstance(resolved_metrics, list) and resolved_metrics:
            lines.append("### Sector Resolved Metrics")
            for rm in resolved_metrics:
                if isinstance(rm, dict):
                    tkr = rm.get("ticker", "")
                    mref = rm.get("metric_ref") or rm.get("metric_name") or rm.get("key") or "metric"
                    if rm.get("numeric_value") is not None:
                        val_str = f"{rm['numeric_value']} {rm.get('unit', '')}".strip()
                    elif rm.get("categorical_value") is not None:
                        val_str = str(rm["categorical_value"])
                    else:
                        val_str = f"{rm.get('value', 'N/A')} {rm.get('unit', '')}".strip()
                    hz = f" | Horizon: `{rm['horizon']}`" if rm.get("horizon") else ""
                    as_of_m = f" | As of `{rm['metric_as_of']}`" if rm.get("metric_as_of") else ""
                    prefix = f"**{tkr}** " if tkr else ""
                    lines.append(f"- {prefix}`{mref}` = `{val_str}`{hz}{as_of_m}")
                else:
                    lines.append(f"- {rm}")
        elif isinstance(resolved_metrics, dict) and resolved_metrics:
            lines.append("### Sector Resolved Metrics")
            for k, v in resolved_metrics.items():
                lines.append(f"- `{k}` = `{v}`")
        fact_claims = sector_analysis.get("fact_claims") or []
        if fact_claims:
            lines.append("### Sector Fact Claims")
            for fc in fact_claims:
                if isinstance(fc, dict):
                    tkr = fc.get("ticker", "")
                    ckind = fc.get("claim_kind", "")
                    mref = fc.get("metric_ref", "")
                    interp = fc.get("interpretation_th") or json.dumps(fc, default=str)
                    tag = " ".join(x for x in (tkr, ckind, mref) if x).strip()
                    lines.append(f"- **{tag or 'Claim'}:** {interp}")
                else:
                    lines.append(f"- {fc}")
        watch_conditions = sector_analysis.get("watch_conditions") or []
        if watch_conditions:
            lines.append("### Sector Watch Conditions")
            for wc in watch_conditions:
                if isinstance(wc, dict):
                    mref = str(wc.get("metric_ref") or wc.get("metric") or "").strip()
                    op = str(wc.get("operator") or "").strip()
                    thresh = wc.get("future_threshold")
                    unit = f" {wc.get('unit')}" if wc.get("unit") else ""
                    tkr = f"{wc['ticker']} " if wc.get("ticker") else ""
                    reason = f" — {wc['reason']}" if wc.get("reason") else ""
                    head = f"{tkr}{mref} {op} {thresh}{unit}".strip()
                    lines.append(f"- `{head}`{reason}" if head else f"- {json.dumps(wc, default=str)}")
                else:
                    lines.append(f"- {wc}")
        val_warns = sector_analysis.get("validation_warnings") or []
        if val_warns:
            lines.append("### Sector Validation Warnings")
            for sw in val_warns:
                lines.append(f"- ⚠️ {sw}")
    elif isinstance(sector_analysis, list):
        for sec in sector_analysis:
            if isinstance(sec, dict):
                sec_name = sec.get("sector_name") or sec.get("sector") or "Unknown Sector"
                sec_stance = sec.get("stance", "N/A")
                if hasattr(sec_stance, "value"):
                    sec_stance = sec_stance.value
                lines.append(f"### {sec_name} ({sec_stance})")
                if sec.get("summary_th") or sec.get("rationale"):
                    lines.append(f"- **Thesis:** {sec.get('summary_th') or sec.get('rationale')}")
                if sec.get("watch_conditions"):
                    wc = sec.get("watch_conditions")
                    wc_str = ", ".join(str(x) for x in wc) if isinstance(wc, list) else str(wc)
                    lines.append(f"- **Watch Conditions:** {wc_str}")
                if sec.get("supporting_data"):
                    lines.append(f"- **Supporting Data:** {', '.join(str(sd) for sd in sec['supporting_data'])}")
    lines.append("")
    return lines


def _format_strategy_evidence_lines(strategy_evidence: Any) -> List[str]:
    """Render Strategy Report Evidence supporting both Vault provenance dict and list[dict] entries."""
    if not strategy_evidence:
        return []
    lines = ["### Strategy Report Evidence"]
    if isinstance(strategy_evidence, dict):
        if any(k in strategy_evidence for k in ("note_id", "revision_id", "relative_path", "content_hash", "idempotency_key")):
            parts = []
            for label, key in (
                ("Note ID", "note_id"),
                ("Revision ID", "revision_id"),
                ("Path", "relative_path"),
                ("Content Hash", "content_hash"),
                ("Idempotency Key", "idempotency_key"),
            ):
                if strategy_evidence.get(key):
                    parts.append(f"**{label}:** `{strategy_evidence[key]}`")
            lines.append("- " + " | ".join(parts))
        elif "claim" in strategy_evidence or "evidence" in strategy_evidence:
            lines.append(
                f"- **{strategy_evidence.get('claim', strategy_evidence.get('dimension', 'Evidence'))}:** "
                f"{strategy_evidence.get('evidence', strategy_evidence.get('detail', json.dumps(strategy_evidence, default=str)))}"
            )
        else:
            for k, v in strategy_evidence.items():
                lines.append(f"- **{k}:** `{v}`")
    elif isinstance(strategy_evidence, list):
        for ev in strategy_evidence:
            if isinstance(ev, dict):
                lines.append(
                    f"- **{ev.get('claim', ev.get('dimension', 'Evidence'))}:** "
                    f"{ev.get('evidence', ev.get('detail', json.dumps(ev, default=str)))}"
                )
            else:
                lines.append(f"- {ev}")
    return lines


def _regime_and_confidence(rep: Dict[str, Any], conviction: str) -> Tuple[str, str]:
    regime = rep.get("regime", {})
    regime_probs_raw = rep.get("regime_probabilities") or {}
    if isinstance(regime, str):
        regime_label = regime
        conf = rep.get("confidence")
    elif isinstance(regime, dict):
        regime_label = regime.get("current_regime") or rep.get("overall_regime") or "Unknown"
        conf = regime.get("confidence") if regime.get("confidence") is not None else rep.get("confidence")
    else:
        regime_label = str(rep.get("overall_regime") or "Unknown")
        conf = rep.get("confidence")

    if conf is None and isinstance(regime_probs_raw, dict) and regime_label in regime_probs_raw:
        prob_val = regime_probs_raw.get(regime_label)
        if isinstance(prob_val, (int, float)):
            conf = float(prob_val) / 100.0 if float(prob_val) > 1.0 else float(prob_val)

    if isinstance(conf, (int, float)):
        confidence_str = f"{float(conf):.0%}" if abs(float(conf)) <= 1.0 else f"{float(conf):.0f}%"
    elif conviction:
        confidence_str = f"Conviction: {conviction}"
    else:
        confidence_str = "N/A"
    return regime_label, confidence_str


def _report_sources(rep: Dict[str, Any]) -> List[Any]:
    """Every report and file once."""
    raw_refs = rep.get("report_references") or []
    raw_srcs = rep.get("source_files") or []
    report_references: List[Any] = []
    seen_ref_keys: set[str] = set()
    for item in [*(raw_refs if isinstance(raw_refs, list) else [raw_refs]), *(raw_srcs if isinstance(raw_srcs, list) else [raw_srcs])]:
        if item is None:
            continue
        k = json.dumps(item, sort_keys=True, default=str) if isinstance(item, (dict, list)) else str(item)
        if k not in seen_ref_keys:
            seen_ref_keys.add(k)
            report_references.append(item)
    return report_references


def _add_summary(rep: Dict[str, Any], lines: List[str]) -> None:
    summary_text = (
        rep.get("summary")
        or rep.get("executive_summary")
        or rep.get("conviction_rationale")
        or "No summary provided."
    )
    lines.extend([
        "## 1. Executive Summary & Regime Stance",
        str(summary_text),
        "",
    ])
    conv_rationale = rep.get("conviction_rationale")
    if conv_rationale and str(conv_rationale) != str(summary_text):
        lines.extend([
            "### Conviction Rationale",
            str(conv_rationale),
            "",
        ])


def _add_regime_evidence(regime_probs: Any, regime_evidences: Any, lines: List[str]) -> None:
    if regime_probs or regime_evidences:
        lines.append("## 3. Regime Probabilities & 5-Dimensional Evidence")
        if regime_probs and isinstance(regime_probs, dict):
            lines.extend([
                "### Regime Probabilities",
                "| Regime | Probability |",
                "| :--- | :--- |",
            ])
            for r_name, r_prob in regime_probs.items():
                lines.append(f"| **{r_name}** | {r_prob} |")
            lines.append("")

        if regime_evidences and isinstance(regime_evidences, list):
            lines.extend([
                "### Multi-Dimensional Evidence",
                "| Dimension | Signal | Hard Data Evidence | Conflict | Confidence |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ])
            for ev in regime_evidences:
                if isinstance(ev, dict):
                    dim = ev.get("dimension", "N/A")
                    sig = ev.get("signal", "N/A")
                    ev_txt = ev.get("evidence", "N/A")
                    conf = ev.get("conflict", "-") or "-"
                    c_level = str(ev.get("confidence", "N/A")).upper()
                    lines.append(f"| **{dim}** | {sig} | {ev_txt} | {conf} | {c_level} |")
            lines.append("")


def _add_allocations(time_horizon: str, allocations: Any, lines: List[str]) -> None:
    lines.extend([
        "## 4. Cross-Asset Allocation Stance",
        "| Asset Class | Stance | Delta vs Benchmark | Region / Bucket | Time Horizon | Confidence | Key Rationale |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for alloc in allocations:
        if isinstance(alloc, dict):
            a_class = alloc.get("asset_class", "N/A")
            a_stance = alloc.get("stance", "N/A")
            if hasattr(a_stance, "value"):
                a_stance = a_stance.value
            a_delta = (
                alloc.get("allocation_delta")
                or alloc.get("delta")
                or alloc.get("weight_pct")
                or alloc.get("target_pct")
                or "-"
            )
            a_region = alloc.get("region", "-")
            a_bucket = alloc.get("asset_bucket") or "-"
            a_horiz = alloc.get("time_horizon", time_horizon)
            a_conf = str(alloc.get("confidence", "medium")).upper()
            a_rat = str(alloc.get("rationale", "-")).replace("\n", " ")
            lines.append(
                f"| **{a_class}** | {a_stance} | {a_delta} | {a_region} / {a_bucket} | {a_horiz} | {a_conf} | {a_rat} |"
            )
    lines.append("")

    # Detailed allocation breakdowns
    lines.append("### Detailed Allocation Rationale & Observables")
    for alloc in allocations:
        if isinstance(alloc, dict):
            a_class = alloc.get("asset_class", "N/A")
            a_stance = alloc.get("stance", "N/A")
            if hasattr(a_stance, "value"):
                a_stance = a_stance.value
            a_delta = (
                alloc.get("allocation_delta")
                or alloc.get("delta")
                or alloc.get("weight_pct")
                or alloc.get("target_pct")
                or "-"
            )
            obs_refs = ", ".join(str(r) for r in (alloc.get("observable_refs") or [])) or "None"
            lines.extend([
                f"#### {a_class} — {a_stance}",
                f"- **Region / Bucket:** `{alloc.get('region', '-')}` / `{alloc.get('asset_bucket') or '-'}`",
                f"- **Allocation Delta:** `{a_delta}` (Horizon: `{alloc.get('time_horizon', time_horizon)}`)",
                f"- **Confidence:** `{str(alloc.get('confidence', 'medium')).upper()}`"
                + (f" — **Why Not High:** {alloc.get('why_not_high')}" if alloc.get("why_not_high") else ""),
                f"- **Rationale:** {alloc.get('rationale', 'N/A')}",
                f"- **Supporting Data:** {', '.join(str(sd) for sd in alloc.get('supporting_data', [])) or 'None'}",
                f"- **Observable Refs:** {obs_refs}",
                f"- **Benchmark Ref:** {alloc.get('benchmark_ref', 'N/A')}",
                f"- **Source Refs:** {', '.join(str(sr) for sr in alloc.get('source_refs', [])) or 'N/A'}",
            ])
            invals = alloc.get("invalidation_conditions", [])
            if invals:
                lines.append(f"- **Invalidation Conditions:** {', '.join(str(iv) for iv in invals)}")
            warns = alloc.get("validation_warnings", [])
            if warns:
                lines.append(f"- ⚠️ **Warnings:** {', '.join(str(w) for w in warns)}")
            lines.append("")


def _add_themes_and_pairs(themes: Any, pair_trades: Any, lines: List[str]) -> None:
    if themes:
        lines.append("## 5. Key Investment Themes")
        for th in themes:
            if isinstance(th, dict):
                lines.append(f"### {th.get('title', 'Theme')}")
                lines.append(f"- **Horizon:** {th.get('horizon', 'N/A')}")
                lines.append(f"- **Thesis:** {th.get('thesis', 'N/A')}")
            elif isinstance(th, str):
                lines.append(f"- **{th}**")
        lines.append("")

    # 6. Pair Trades (Canonical PairTradeStrategy + legacy field fallbacks)
    if pair_trades:
        lines.extend([
            "## 6. Recommended Tactical Pair Trades",
            "| Long Leg | Short Leg | Sizing / Confidence | Thesis | Risk / Stop-Loss |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ])
        for pt in pair_trades:
            if isinstance(pt, dict):
                l_asset = pt.get("long_leg") or pt.get("long_asset") or pt.get("long", "N/A")
                s_asset = pt.get("short_leg") or pt.get("short_asset") or pt.get("short", "N/A")
                pt_size = pt.get("sizing_guidance") or "-"
                pt_conf = str(pt.get("confidence", "-")).upper()
                pt_thesis = str(pt.get("thesis", "N/A")).replace("\n", " ")
                pt_rm = (
                    pt.get("stop_loss_trigger")
                    or pt.get("max_drawdown_limit")
                    or pt.get("risk_management")
                    or pt.get("risk_budget")
                    or "-"
                )
                lines.append(f"| **{l_asset}** | **{s_asset}** | {pt_size} ({pt_conf}) | {pt_thesis} | {pt_rm} |")
        lines.append("")
        lines.append("### Detailed Pair Trade Execution Playbooks")
        for idx, pt in enumerate(pair_trades, 1):
            if isinstance(pt, dict):
                l_asset = pt.get("long_leg") or pt.get("long_asset") or pt.get("long", "N/A")
                s_asset = pt.get("short_leg") or pt.get("short_asset") or pt.get("short", "N/A")
                lines.extend([
                    f"#### Pair {idx}: Long `{l_asset}` / Short `{s_asset}`",
                    f"- **Thesis:** {pt.get('thesis', 'N/A')}",
                    f"- **Catalyst:** {pt.get('catalyst', 'N/A')}",
                    f"- **Key Risk:** {pt.get('risk', 'N/A')}",
                    f"- **Instrument Proxy:** {pt.get('instrument_proxy', 'N/A')} | **Hedge Ratio:** `{pt.get('hedge_ratio', 'N/A')}` | **FX Handling:** `{pt.get('fx_handling', 'N/A')}`",
                    f"- **Sizing:** `{pt.get('sizing_guidance', 'N/A')}` | **Horizon:** `{pt.get('time_horizon', 'N/A')}` | **Confidence:** `{str(pt.get('confidence', 'medium')).upper()}`",
                    f"- **Entry Trigger:** {pt.get('entry_trigger', 'N/A')}",
                    f"- **Stop-Loss Trigger:** {pt.get('stop_loss_trigger', 'N/A')} | **Target Gain / Rebalance:** {pt.get('target_gain_or_rebalance', 'N/A')}",
                    f"- **Max Drawdown Limit:** `{pt.get('max_drawdown_limit', 'N/A')}` | **Review Frequency:** `{pt.get('review_frequency', 'N/A')}`",
                    f"- **Supporting Data:** {', '.join(str(sd) for sd in (pt.get('supporting_data') or [])) or 'None'}",
                    f"- **Observable Refs:** {', '.join(str(r) for r in (pt.get('observable_refs') or [])) or 'None'}",
                ])
                if pt.get("validation_warnings"):
                    lines.append(f"- ⚠️ **Warnings:** {', '.join(str(w) for w in pt['validation_warnings'])}")
                lines.append("")


def _add_risk_scenarios(risk_scenarios: Any, lines: List[str]) -> None:
    if risk_scenarios:
        lines.extend([
            "## 7. Tail Risk Mitigation Scenarios",
            "| Tail Risk / Scenario | Probability | Impact | Hedge Instruments / Action | Trigger Condition |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ])
        for sc in risk_scenarios:
            if isinstance(sc, dict):
                s_name = sc.get("tail_risk") or sc.get("scenario", "N/A")
                s_prob = sc.get("probability", "-")
                s_imp = sc.get("impact", sc.get("impact_severity", "-"))
                hedge_insts = sc.get("hedge_instruments")
                if isinstance(hedge_insts, list) and hedge_insts:
                    s_hedge = ", ".join(str(h) for h in hedge_insts)
                else:
                    s_hedge = sc.get("hedging_action", "-")
                s_trig = sc.get("trigger_to_activate") or sc.get("trigger_condition", "-")
                lines.append(f"| **{s_name}** | {s_prob} | {s_imp} | {s_hedge} | {s_trig} |")
        lines.append("")
        lines.append("### Detailed Tail Risk & Hedging Playbooks")
        for idx, sc in enumerate(risk_scenarios, 1):
            if isinstance(sc, dict):
                s_name = sc.get("tail_risk") or sc.get("scenario", "N/A")
                hedge_insts = ", ".join(str(h) for h in (sc.get("hedge_instruments") or [])) or sc.get("hedging_action", "N/A")
                ewi = ", ".join(str(e) for e in (sc.get("early_warning_indicators") or [])) or "None"
                lines.extend([
                    f"#### Risk {idx}: {s_name}",
                    f"- **Probability:** `{sc.get('probability', 'N/A')}` | **Impact:** `{sc.get('impact', sc.get('impact_severity', 'N/A'))}`",
                    f"- **Trigger to Activate:** {sc.get('trigger_to_activate') or sc.get('trigger_condition', 'N/A')}",
                    f"- **Hedge Instruments:** {hedge_insts} | **Hedge Size:** `{sc.get('hedge_size', 'N/A')}`",
                    f"- **Mitigation Strategy:** {sc.get('mitigation_strategy', 'N/A')}",
                    f"- **Cost / Tradeoff:** {sc.get('cost_or_tradeoff', 'N/A')}",
                    f"- **Volume Threshold:** `{sc.get('volume_threshold', 'N/A')}` | **Unwind / Cover Condition:** {sc.get('unwind_or_cover_condition', 'N/A')}",
                    f"- **Early Warning Indicators:** {ewi}",
                    f"- **Supporting Data:** {', '.join(str(sd) for sd in (sc.get('supporting_data') or [])) or 'None'}",
                ])
                if sc.get("validation_warnings"):
                    lines.append(f"- ⚠️ **Warnings:** {', '.join(str(w) for w in sc['validation_warnings'])}")
                lines.append("")


def _add_thai_stance(thailand_stance: Any, lines: List[str]) -> None:
    if thailand_stance and isinstance(thailand_stance, dict):
        lines.extend([
            "## 8. Thailand Market Stance & Microstructure",
            f"- **Rationale:** {thailand_stance.get('rationale', 'N/A')}",
        ])
        flow = thailand_stance.get("investor_flow", {})
        if flow:
            lines.append(
                f"- **SET Investor Flows (Net):** Foreign `{flow.get('foreign_net_mb', 'N/A')} MB` | "
                f"Institution `{flow.get('institution_net_mb', 'N/A')} MB` | "
                f"Proprietary `{flow.get('prop_net_mb', 'N/A')} MB` | "
                f"Retail `{flow.get('retail_net_mb', 'N/A')} MB`"
            )
        breadth = thailand_stance.get("market_breadth", {})
        if breadth:
            lines.append(
                f"- **SET Advance/Decline Ratio:** `{breadth.get('advance_decline_ratio', 'N/A')}x` "
                f"(Sentiment: `{breadth.get('sentiment', 'N/A')}`)"
            )
        val = thailand_stance.get("valuation", {})
        if val:
            lines.append(
                f"- **SET Valuation:** Trailing P/E `{val.get('pe_ratio', 'N/A')}x` | "
                f"P/BV `{val.get('pbv_ratio', 'N/A')}x` | "
                f"Dividend Yield `{val.get('dividend_yield', 'N/A')}%`"
            )
        gold = thailand_stance.get("physical_gold", {})
        if gold:
            unit = gold.get("unit", "THB")
            lines.append(f"- **GTA Bar Sell:** `{gold.get('bar_sell_thb', 'N/A')} {unit}`")
        if "policy_spread_bps" in thailand_stance:
            lines.append(f"- **Policy Rate Spread (Fed - BOT):** `{thailand_stance.get('policy_spread_bps')} bps`")
        if "yield_curve_spread_10y_2y_bps" in thailand_stance:
            lines.append(f"- **Thai Bond Yield Spread (10Y - 2Y):** `{thailand_stance.get('yield_curve_spread_10y_2y_bps')} bps`")
        lines.append("")


def _add_observable_registry(observables_raw: Any, lines: List[str]) -> None:
    obs_list = []
    if isinstance(observables_raw, dict):
        for k, v in observables_raw.items():
            if isinstance(v, dict):
                v_copy = dict(v)
                v_copy.setdefault("observable_id", k)
                obs_list.append(v_copy)
            elif hasattr(v, "model_dump"):
                d = v.model_dump(mode="json")
                d.setdefault("observable_id", k)
                obs_list.append(d)
            else:
                obs_list.append({"observable_id": k, "value": str(v)})
    elif isinstance(observables_raw, list):
        obs_list = [o if isinstance(o, dict) else (o.model_dump(mode="json") if hasattr(o, "model_dump") else {"value": str(o)}) for o in observables_raw]

    if obs_list:
        enriched_obs = []
        for obs in obs_list:
            reg_label, _ = _resolve_observable_region_and_scope(obs)
            enriched_obs.append((reg_label, str(obs.get("observable_id") or obs.get("id") or "N/A"), obs))
        enriched_obs.sort(key=lambda item: (item[0], item[1]))
        lines.extend([
            "## 9. Observable Registry & Primary Evidence Citations (Grouped by Country / Region)",
            f"Total referenced observables: `{len(obs_list)}` — **DO NOT MIX METRICS ACROSS COUNTRIES.**",
            "",
            "| Country / Region | Observable ID | Provider | Indicator | Value | Unit | Observed Date | Status |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for reg_label, o_id, obs in enriched_obs:
            o_prov = obs.get("provider", "N/A")
            o_ind = obs.get("indicator", "N/A")
            o_val = obs.get("value", "N/A")
            o_unit = obs.get("unit", "")
            o_date = obs.get("observed_at", obs.get("date", "N/A"))
            o_stat = obs.get("status", "ok")
            lines.append(f"| **{reg_label}** | `{o_id}` | {o_prov} | {o_ind} | {o_val} | {o_unit} | {o_date} | {o_stat} |")
        lines.append("")


def _add_references(report_references: List[Any], strategy_evidence: Any, lines: List[str]) -> None:
    if report_references or strategy_evidence:
        lines.append("## 12. Report Citations & Strategy Evidence")
        if report_references:
            lines.append("### Source Files & Report References")
            for ref in report_references:
                if isinstance(ref, dict):
                    label = ref.get("title") or ref.get("file_name") or ref.get("note_id") or ref.get("relative_path") or ref.get("path") or "Reference"
                    loc = ref.get("relative_path") or ref.get("path") or ref.get("url") or ""
                    sha = f" | sha256=`{ref['content_sha256']}`" if ref.get("content_sha256") else ""
                    extras = f" ({loc}{sha})" if loc else (f" ({sha.lstrip(' | ')})" if sha else "")
                    lines.append(f"- **{label}**{extras}: `{json.dumps(ref, ensure_ascii=False, default=str)}`")
                else:
                    lines.append(f"- `{ref}`")
        lines.extend(_format_strategy_evidence_lines(strategy_evidence))
        lines.append("")


def _add_regions(snapshot: MacroCorpusSnapshot, regional_assessments: Any, lines: List[str]) -> None:
    if isinstance(regional_assessments, dict) and regional_assessments:
        active_regions: List[Tuple[str, Dict[str, Any]]] = []
        empty_regions: List[str] = []
        for reg_name, reg_val in regional_assessments.items():
            if not isinstance(reg_val, dict):
                continue
            st_low = str(reg_val.get("economic_state") or "").strip().lower()
            has_score = any(reg_val.get(k) is not None for k in ("growth_score", "inflation_score", "monetary_score"))
            if (st_low and st_low not in ("unknown", "n/a")) or has_score or reg_val.get("fiscal_health"):
                active_regions.append((reg_name, reg_val))
            else:
                empty_regions.append(reg_name)
        lines.extend([
            "## 13. Regional Macroeconomic Assessments",
            "| Region | Economic State | Growth Score | Inflation Score | Monetary Score | Confidence | Coverage | Data Gaps |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for reg_name, reg_val in active_regions:
            gaps = reg_val.get("data_gaps") or []
            gap_str = ", ".join(str(g) for g in gaps) if gaps else "None"
            conf_raw = reg_val.get("confidence")
            cov_raw = reg_val.get("coverage")
            conf_txt = f"{float(conf_raw):.0%}" if isinstance(conf_raw, (int, float)) else "N/A"
            cov_txt = f"{float(cov_raw):.0%}" if isinstance(cov_raw, (int, float)) else "N/A"
            lines.append(
                f"| **{reg_name}** | `{reg_val.get('economic_state', 'Unknown')}` | "
                f"{_fmt_num_val(reg_val.get('growth_score'), 2, signed=True)} | "
                f"{_fmt_num_val(reg_val.get('inflation_score'), 2, signed=True)} | "
                f"{_fmt_num_val(reg_val.get('monetary_score'), 2, signed=True)} | "
                f"{conf_txt} | {cov_txt} | {gap_str} |"
            )
        lines.append("")
        if empty_regions:
            lines.append(
                f"- **Regions Without Verified Quantitative Regime Scores Yet:** `{', '.join(empty_regions)}`"
            )
        for reg_name, reg_val in active_regions:
            if reg_val.get("fiscal_health"):
                fh = reg_val["fiscal_health"]
                if isinstance(fh, dict):
                    freshness_suffix = ""
                    if reg_name.strip().lower() in ("thailand", "th"):
                        fh, freshness_suffix = _resolve_thailand_fiscal_health(fh, snapshot)
                    lines.append(
                        f"- **{reg_name} Fiscal Health:** Debt/GDP `{_fmt_num_val(fh.get('debt_to_gdp_pct'), 2, '%')}` "
                        f"(Limit `{_fmt_num_val(fh.get('statutory_limit_pct'), 1, '%')}`, "
                        f"Status `{fh.get('status', 'N/A')}`, Total Debt `{_fmt_num_val(fh.get('public_debt_million_thb'), 2, ' MB')}`){freshness_suffix}"
                    )
        lines.append("")


def _add_dashboard_indicators(dashboard_indicators: Any, lines: List[str]) -> None:
    if dashboard_indicators:
        lines.append("## 14. Current Quantitative Dashboard Indicators")
        if isinstance(dashboard_indicators, list):
            enriched_di: List[Tuple[str, str, Dict[str, Any]]] = []
            for di in dashboard_indicators:
                if not isinstance(di, dict):
                    continue
                canon_reg, _ = _resolve_observable_region_and_scope(di)
                enriched_di.append((canon_reg, str(di.get("indicator_id") or "N/A"), di))
            enriched_di.sort(key=lambda item: (item[0], item[1]))
            lines.extend([
                f"Total current indicators in snapshot: `{len(enriched_di)}`",
                "",
                "| Indicator | ID | Country / Region | Value | Unit | Observed At | Provider | Status |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            for canon_reg, ind_id, di in enriched_di:
                val_txt = di.get("display_value") if di.get("display_value") not in (None, "") else di.get("value", "N/A")
                lines.append(
                    f"| {di.get('label', ind_id)} | `{ind_id}` | "
                    f"**{canon_reg}** | `{val_txt}` | {di.get('unit', '')} | "
                    f"`{di.get('observed_at', 'N/A')}` | {di.get('provider', 'N/A')} | `{di.get('status', 'ok')}` |"
                )
        elif isinstance(dashboard_indicators, dict):
            lines.extend([
                "| Indicator ID | Value | Unit | Observed At | Provider |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ])
            for dk, dv in dashboard_indicators.items():
                if isinstance(dv, dict):
                    lines.append(
                        f"| `{dk}` | `{dv.get('display_value', dv.get('value', 'N/A'))}` | {dv.get('unit', '')} | "
                        f"`{dv.get('observed_at', dv.get('date', 'N/A'))}` | {dv.get('provider', 'N/A')} |"
                    )
                else:
                    lines.append(f"| `{dk}` | `{dv}` | | | |")
        lines.append("")


def format_current_macro_report(snapshot: MacroCorpusSnapshot) -> str:
    """Part 01: Full text and structured metrics of the latest Macro Strategy Report.

    Fixes C05: Supports canonical asset_allocation, focus_themes, dict/list observable_registry,
    and all risk/evidence/probabilities fields.
    """
    raw_rep = snapshot.latest_report
    if not raw_rep:
        return "# Current Macro Strategy Report\n\n*No active Macro Strategy report is available in the vault.*"
    rep = sanitize_macro_report_copy(raw_rep)

    report_id = rep.get("strategy_report_id") or rep.get("report_id") or "Unknown"
    evaluated_at = rep.get("evaluated_at", "Unknown")
    time_horizon = rep.get("time_horizon", "3-6 Months")
    conviction = rep.get("conviction_level", "medium")
    alignment = rep.get("quant_narrative_alignment", "aligned")
    divergence_note = rep.get("divergence_note", "")

    regime_label, confidence_str = _regime_and_confidence(rep, conviction)

    allocations = rep.get("asset_allocation") or rep.get("allocations") or []
    themes = rep.get("focus_themes") or rep.get("themes") or []
    pair_trades = rep.get("pair_trades") or []
    risk_scenarios = rep.get("risk_scenarios") or []
    regime_probs = rep.get("regime_probabilities") or {}
    regime_evidences = rep.get("regime_evidence") or []
    thailand_stance = rep.get("thailand_market_stance") or {}
    sector_analysis = rep.get("sector_analysis")
    assumptions = rep.get("key_assumptions") or []
    val_warnings = rep.get("validation_warnings") or []
    stale_warnings = rep.get("stale_data_warnings") or []
    data_timestamp_notes = rep.get("data_timestamp_notes") or []
    report_references = _report_sources(rep)
    strategy_evidence = rep.get("strategy_report_evidence")
    observables_raw = rep.get("observable_registry") or {}
    regional_assessments = rep.get("regional_assessments") or {}
    dashboard_indicators = rep.get("dashboard_indicators") or []

    lines = [
        f"# Current Macro Strategy Report ({report_id})",
        "",
        f"- **Evaluated At:** `{evaluated_at}`",
        f"- **Strategy Report ID:** `{report_id}`",
        f"- **Overall Regime:** `{regime_label}` (Confidence: `{confidence_str}`)",
        f"- **Time Horizon:** `{time_horizon}`",
        f"- **Conviction Level:** `{str(conviction).upper()}`",
        f"- **Quant-Narrative Alignment:** `{alignment}`",
    ]
    if rep.get("generated_by"):
        lines.append(f"- **Generated By:** `{rep.get('generated_by')}`")
    if divergence_note:
        lines.append(f"- **Divergence Note:** {divergence_note}")
    lines.append("")

    # 1. Executive Summary
    _add_summary(rep, lines)

    # 2. Key Assumptions
    if assumptions:
        lines.extend([
            "## 2. Key Macroeconomic Assumptions",
        ])
        for asm in assumptions:
            lines.append(f"- {asm}")
        lines.append("")

    # 3. Regime Evidence & Probabilities
    _add_regime_evidence(regime_probs, regime_evidences, lines)

    # 4. Asset Allocation Table & Detailed Rationale
    _add_allocations(time_horizon, allocations, lines)

    # 5. Key Themes
    _add_themes_and_pairs(themes, pair_trades, lines)

    # 7. Risk Scenarios (Canonical RiskMitigationScenario + legacy field fallbacks)
    _add_risk_scenarios(risk_scenarios, lines)

    # 8. Thailand Market Stance
    _add_thai_stance(thailand_stance, lines)

    # 9. Complete Observable Registry (C05: Dict or List handled)
    _add_observable_registry(observables_raw, lines)

    # 10. Audit Warnings & Data Timestamp Notes (always rendered to preserve sequential numbering)
    lines.append("## 10. Integrity Warnings & Guardrail Flags")
    if val_warnings or stale_warnings or data_timestamp_notes:
        for w in val_warnings:
            lines.append(f"- ⚠️ **Validation:** {w}")
        for sw in stale_warnings:
            lines.append(f"- ⏳ **Stale Data:** {sw}")
        for note in data_timestamp_notes:
            lines.append(f"- 🕒 **Data Timestamp Note:** {note}")
    else:
        lines.append("- No active validation or stale data warnings.")
    lines.append("")

    # 11. Sector Analysis (Strategy Report View — supports canonical dict and legacy list)
    lines.extend(_format_sector_analysis_lines(sector_analysis))

    # 12. Report References & Strategy Report Evidence
    _add_references(report_references, strategy_evidence, lines)

    # 13. Regional Macroeconomic Assessments (Multi-Region Quantitative Regime Grid)
    _add_regions(snapshot, regional_assessments, lines)

    # 14. Current Quantitative Dashboard Indicators (All Regions)
    _add_dashboard_indicators(dashboard_indicators, lines)

    # Embedded raw markdown narrative if present
    raw_md = rep.get("raw_markdown") or rep.get("markdown_content") or rep.get("content_md")
    if raw_md:
        lines.extend([
            "## 15. Full Analyst Narrative (Markdown)",
            "",
            str(raw_md),
            "",
        ])

    return "\n".join(lines)


def format_historical_reports(snapshot: MacroCorpusSnapshot) -> str:
    """Part 02: Historical Strategy Reports retained in the vault.

    Fixes C06: Formats ALL retained reports without arbitrary truncation.
    """
    history = snapshot.historical_reports
    if not history:
        return "# Historical Macro Strategy Reports\n\n*No historical strategy reports retained in archive.*"

    lines = [
        "# Historical Macro Strategy Reports Archive",
        "",
        f"Total retained reports in scope: `{len(history)}`",
        "",
        "| Report ID | Evaluated At | Regime | Conviction | Time Horizon | Asset Stances |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for item in history:
        rid = item.get("strategy_report_id") or item.get("report_id") or item.get("_file_origin", "Unknown")
        ev_at = str(item.get("evaluated_at", "N/A"))[:10]
        regime = item.get("regime", {})
        if isinstance(regime, dict):
            reg_name = regime.get("current_regime") or item.get("overall_regime", "N/A")
        else:
            reg_name = item.get("overall_regime") or str(regime)
        conv = str(item.get("conviction_level", "N/A")).upper()
        horiz = item.get("time_horizon", "-")
        allocs = item.get("asset_allocation") or item.get("allocations") or []
        alloc_summary = ", ".join(
            f"{a.get('asset_class')}:{a.get('stance')}" for a in allocs if isinstance(a, dict)
        ) or "None"
        lines.append(f"| `{rid}` | `{ev_at}` | `{reg_name}` | `{conv}` | `{horiz}` | {alloc_summary} |")

    lines.append("")
    lines.append("## Detailed Records for All Retained Historical Reports")
    lines.append("")

    latest_hy_safe = is_false_credit_spread_warning(
        (snapshot.latest_report or {}).get("observable_registry") if isinstance(snapshot.latest_report, dict) else None
    )
    for idx, raw_item in enumerate(history, start=1):
        item = (
            sanitize_macro_report_copy(
                raw_item,
                suppress_unsubstantiated_legacy_credit_warning=latest_hy_safe,
                strip_legacy_missing_spread_disclaimer=True,
            )
            if isinstance(raw_item, dict)
            else raw_item
        )
        rid = item.get("strategy_report_id") or item.get("report_id") or item.get("_file_origin", "Unknown")
        summary_text = (
            item.get("summary")
            or item.get("executive_summary")
            or item.get("conviction_rationale")
            or "N/A"
        )
        h_regime = item.get("overall_regime")
        if not h_regime:
            raw_reg = item.get("regime")
            h_regime = raw_reg.get("current_regime") if isinstance(raw_reg, dict) else raw_reg
        file_orig = item.get("_file_relative") or item.get("_file_origin") or "Vault"
        lines.extend([
            f"### {idx}. Report: {rid}",
            f"- **Evaluated At:** `{item.get('evaluated_at', 'N/A')}`",
            f"- **Source File:** `{file_orig}`",
            f"- **Overall Regime:** `{h_regime or 'N/A'}`",
            f"- **Conviction:** `{item.get('conviction_level', 'N/A')}`",
            f"- **Executive Summary:** {summary_text}",
            "",
        ])
        h_allocs = item.get("asset_allocation") or item.get("allocations") or []
        if h_allocs and isinstance(h_allocs, list):
            lines.extend([
                "| Asset Class | Stance | Delta | Rationale |",
                "| :--- | :--- | :--- | :--- |",
            ])
            for ha in h_allocs:
                if isinstance(ha, dict):
                    h_delta = (
                        ha.get("allocation_delta")
                        or ha.get("delta")
                        or ha.get("weight_pct")
                        or ha.get("target_pct")
                        or "-"
                    )
                    lines.append(f"| {ha.get('asset_class', 'N/A')} | {ha.get('stance', 'N/A')} | {h_delta} | {str(ha.get('rationale', '-')).replace(chr(10), ' ')} |")
            lines.append("")

        h_assumptions = item.get("key_assumptions") or []
        if h_assumptions:
            lines.append("**Key Assumptions:**")
            for asm in h_assumptions:
                lines.append(f"- {asm}")
            lines.append("")

        h_themes = item.get("focus_themes") or item.get("themes") or []
        if h_themes:
            lines.append("**Key Themes:**")
            for th in h_themes:
                if isinstance(th, dict):
                    lines.append(f"- **{th.get('title', 'Theme')}** ({th.get('horizon', 'N/A')}): {th.get('thesis', 'N/A')}")
                else:
                    lines.append(f"- {th}")
            lines.append("")

        h_pairs = item.get("pair_trades") or []
        if h_pairs:
            lines.append("**Pair Trades:**")
            for pt in h_pairs:
                if isinstance(pt, dict):
                    l_leg = pt.get("long_leg") or pt.get("long_asset") or pt.get("long", "N/A")
                    s_leg = pt.get("short_leg") or pt.get("short_asset") or pt.get("short", "N/A")
                    lines.append(
                        f"- **Long `{l_leg}` / Short `{s_leg}`** ({pt.get('sizing_guidance', '-')}, {str(pt.get('confidence', '-')).upper()}): {pt.get('thesis', 'N/A')}"
                    )
                else:
                    lines.append(f"- {pt}")
            lines.append("")

        h_risks = item.get("risk_scenarios") or []
        if h_risks:
            lines.append("**Tail Risk Scenarios:**")
            for sc in h_risks:
                if isinstance(sc, dict):
                    s_name = sc.get("tail_risk") or sc.get("scenario", "N/A")
                    hedges = sc.get("hedge_instruments")
                    hedge_txt = ", ".join(str(h) for h in hedges) if isinstance(hedges, list) and hedges else sc.get("hedging_action", "-")
                    trig = sc.get("trigger_to_activate") or sc.get("trigger_condition", "-")
                    lines.append(
                        f"- **{s_name}** (Prob: `{sc.get('probability', '-')}`, Impact: `{sc.get('impact', sc.get('impact_severity', '-'))}`): Hedge={hedge_txt} | Trigger={trig}"
                    )
                else:
                    lines.append(f"- {sc}")
            lines.append("")

    return "\n".join(lines)
