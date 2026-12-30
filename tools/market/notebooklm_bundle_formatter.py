"""Deterministic Markdown Formatter for Equity NotebookLM Research Export.

Produces structured Markdown documents optimized for NotebookLM's
grounding, indexing, and citation search engine without losing numeric or lineage precision.
Follows deterministic Python math invariants and preserves all institutional metrics.
"""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
import json
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None

from application.equity.notebooklm_export_ports import EquityCorpusSnapshot
from core.equity_analytics.net_position import net_position
from schemas.micro_quant_schemas import has_sentiment
from tools.market.notebooklm_history import analysis_fingerprint


def _present(val: Any, default: Any = "N/A") -> Any:
    """Return val unless None or empty string (preserving numeric 0, 0.0, and False)."""
    if val is None or val == "":
        return default
    return val


def _pick(mapping: Any, *keys: str, default: Any = None) -> Any:
    """Return first key value that is neither None nor empty string."""
    if not isinstance(mapping, dict):
        return default
    for k in keys:
        v = mapping.get(k)
        if v is not None and v != "":
            return v
    return default


def _fmt_pct_ratio(val: Any, default: str = "N/A") -> str:
    """Format a margin/ratio that may be a decimal ratio (-1..1) or already a percentage."""
    if not _is_finite_num(val):
        return default
    fval = float(val)
    scaled = fval * 100.0 if abs(fval) <= 1.0 else fval
    return f"{scaled:,.2f}%"


def _piotroski_status(val: Any) -> str:
    if val is True:
        return "PASS"
    if val is False:
        return "FAIL"
    return "N/A"


def _fmt_num(
    val: Any,
    fmt: str = ",.2f",
    prefix: str = "",
    suffix: str = "",
    default: str = "N/A",
) -> str:
    """Format numeric value safely without raising TypeError on None or unsupported types."""
    if val is None or val == "N/A" or val == "":
        return default
    try:
        fval = float(val)
        formatted = f"{fval:{fmt}}"
        return f"{prefix}{formatted}{suffix}"
    except (ValueError, TypeError):
        return f"{prefix}{val}{suffix}"


def _currency_prefix(snapshot: EquityCorpusSnapshot) -> str:
    """Return display currency symbol based on snapshot market."""
    return "฿" if (snapshot.market or "US").strip().upper() == "TH" else "$"


def _format_margin_item(label: str, item: Any) -> Optional[str]:
    """Render a MarginMetricItem dict or scalar neatly."""
    if item is None:
        return None
    if isinstance(item, dict):
        val = item.get("value_pct")
        if val is None:
            return None
        period = item.get("period_end") or ""
        ptype = item.get("period_type") or ""
        meta = " ".join(x for x in (ptype, period) if x).strip()
        meta_str = f" ({meta})" if meta else ""
        return f"- **{label}:** `{val}%`{meta_str}"
    return f"- **{label}:** `{item}%`"


def _gaap_margin_label(item: Any) -> str:
    """The filed margin covers four quarters or one financial year; the label says which."""
    is_annual = isinstance(item, dict) and item.get("period_type") == "annual"
    return "Annual GAAP Operating Margin" if is_annual else "TTM GAAP Operating Margin"


def _gross_margin_trend(years: Any, improved: Any) -> str:
    """Gross margin of the last two financial years, or the F-Score test where a year is missing."""
    last_two = [y for y in years or [] if isinstance(y, dict)][-2:]
    if len(last_two) == 2 and all(_is_finite_num(y.get("gross_margin_pct")) for y in last_two):
        before, now = (Decimal(str(y["gross_margin_pct"])) for y in last_two)
        word = "Improved" if now > before else "Declined" if now < before else "Unchanged"
        was, latest = (y.get("fiscal_year", "") for y in last_two)
        return f"{word} ({was} {before}% -> {latest} {now}%)"
    if improved is None:
        return "N/A"
    return "Improved" if improved else "Not improved"


def _eps_beats(history: Any) -> tuple[int, int]:
    """Quarters that beat the estimate, and quarters with both a result and an estimate."""
    pairs = [
        (e.get("eps_actual", e.get("actual")), e.get("eps_estimate", e.get("estimate")))
        for e in (history if isinstance(history, list) else []) if isinstance(e, dict)
    ]
    known = [(Decimal(str(a)), Decimal(str(e))) for a, e in pairs if _is_finite_num(a) and _is_finite_num(e)]
    return sum(actual > estimate for actual, estimate in known), len(known)


def _debt_and_tax(dcf: dict) -> str:
    """The cost of debt before tax and the tax rate that the valuation used; "" when neither is kept."""
    used = dcf.get("fixed_parameters") or dcf
    parts = [
        f"{name}: `{used[key]}%`"
        for name, key in (("Pre-Tax Cost of Debt", "cost_of_debt_pct"), ("Tax Rate", "tax_rate_pct"))
        if used.get(key) is not None
    ]
    return " | ".join(parts)


# The stored rating keeps its legacy value for archived sidecars; the display says what it means.
_SLOAN_RATING_LABELS = {
    "EARNINGS_MANIPULATION_WARNING": "HIGH_ACCRUALS (low earnings persistence, not proof of manipulation)",
}


def _format_forensics_lines(sloan: Any, dupont: Any) -> List[str]:
    """Render Sloan Accrual & DuPont 3-Factor forensics tables cleanly."""
    lines: List[str] = []
    if isinstance(sloan, dict) and sloan:
        lines.extend([
            "### Sloan Accrual Quality Audit",
            f"- **Fiscal Period:** `{sloan.get('fiscal_period_end', 'N/A')}` (Prior: `{sloan.get('prior_fiscal_period_end', 'N/A')}` | Basis: `{sloan.get('assets_basis', 'N/A')}`)",
            f"- **Sloan Accrual Ratio:** `{sloan.get('sloan_accrual_ratio', 'N/A')}` (Raw: `{sloan.get('raw_sloan_accrual_ratio', 'N/A')}`)",
            f"- **Earnings Quality Rating:** `{_SLOAN_RATING_LABELS.get(str(sloan.get('earnings_quality_rating')), sloan.get('earnings_quality_rating', 'N/A'))}`",
        ])
        if sloan.get("interpretation"):
            lines.append(f"- **Interpretation:** {sloan['interpretation']}")
        lines.append("")

    if isinstance(dupont, dict) and dupont:
        lines.extend([
            "### DuPont 3-Factor ROE Decomposition",
            f"- **Fiscal Period:** `{dupont.get('fiscal_period_end', 'N/A')}` ({dupont.get('period_type', 'N/A')})",
            f"- **Net Profit Margin:** `{dupont.get('net_profit_margin_pct', 'N/A')}%` | **Asset Turnover:** `{dupont.get('asset_turnover', 'N/A')}x` | **Equity Multiplier:** `{dupont.get('equity_multiplier', 'N/A')}x`",
            f"- **Computed ROE:** `{dupont.get('roe_pct', 'N/A')}%` | **Reconstructed Published ROE:** `{dupont.get('published_roe_reconstructed_pct', 'N/A')}%`",
            f"- **Reconciled:** `{dupont.get('is_published_reconciled', 'N/A')}` (Closure Error: `{dupont.get('closure_error', 'N/A')}`)",
            "",
        ])
    return lines


def _is_finite_num(val: Any) -> bool:
    """Return True when val is convertible to a finite float (rejecting None and NaN)."""
    if val is None or isinstance(val, bool) or val == "" or val == "N/A":
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _to_float_or_none(val: Any) -> Optional[float]:
    """Return float(val) when finite, otherwise None."""
    return float(val) if _is_finite_num(val) else None


def _clean_num_val(val: Any) -> Any:
    """Return val if finite (or non-numeric string without NaN); else None."""
    if val is None:
        return None
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return val if math.isfinite(float(val)) else None
    if isinstance(val, str) and val.strip().lower() in {"nan", "inf", "-inf", "none", "null"}:
        return None
    return val


def _compute_sidecar_age_days(latest: Dict[str, Any], snapshot_at: str) -> Optional[int]:
    """Compute whole-day age of latest analysis sidecar relative to snapshot_at (or UTC now)."""
    raw_ref = str(latest.get("evaluated_at") or latest.get("analysis_date") or "").strip()[:10]
    if not raw_ref:
        return None
    try:
        ref_dt = datetime.strptime(raw_ref, "%Y-%m-%d").date()
        snap_date_str = str(snapshot_at or "").strip()[:10]
        cur_dt = (
            datetime.strptime(snap_date_str, "%Y-%m-%d").date()
            if len(snap_date_str) == 10
            else datetime.now(timezone.utc).date()
        )
        return max(0, (cur_dt - ref_dt).days)
    except ValueError:
        return None


def _fmt_compact_money(val: Any, prefix: str = "$") -> str:
    """Format large financial figures compactly (B/M/K) while staying exact for small values."""
    if not _is_finite_num(val):
        return "N/A"
    fval = float(val)
    sign = "-" if fval < 0 else ""
    av = abs(fval)
    if av >= 1e9:
        return f"{sign}{prefix}{av / 1e9:,.2f}B"
    if av >= 1e6:
        return f"{sign}{prefix}{av / 1e6:,.2f}M"
    if av >= 1e3:
        return f"{sign}{prefix}{av / 1e3:,.2f}K"
    return f"{sign}{prefix}{av:,.2f}"


def _fmt_fin_cell(cell: Any, line_key: str, ccy_prefix: str) -> str:
    """Format a FinancialCellDTO dict or scalar with optional YoY growth."""
    if isinstance(cell, dict):
        val = cell.get("value")
        yoy = cell.get("yoy_growth_pct")
    else:
        val = cell
        yoy = None
    if not _is_finite_num(val):
        return "N/A"
    fval = float(val)
    key_l = line_key.lower()
    if any(k in key_l for k in ("margin", "_pct", "ratio", "roic", "roe")):
        val_str = f"{fval:,.2f}%" if ("margin" in key_l or "_pct" in key_l or "roic" in key_l or "roe" in key_l) else f"{fval:,.2f}x"
    elif "eps" in key_l or "per_share" in key_l:
        val_str = f"{ccy_prefix}{fval:,.2f}"
    elif ("shares" in key_l or "share_count" in key_l) and not any(
        m in key_l for m in ("repurchase", "buyback", "compensation", "equity", "dividend", "price")
    ):
        val_str = _fmt_compact_money(fval, prefix="")
    else:
        val_str = _fmt_compact_money(fval, prefix=ccy_prefix)
    if _is_finite_num(yoy):
        val_str += f" ({float(yoy):+.1f}% YoY)"
    return val_str


def _dedupe_historical_analyses(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep distinct payloads, including revisions with the same timestamps."""
    seen: set[str] = set()
    out: List[Dict[str, Any]] = []
    for item in records:
        if not isinstance(item, dict):
            continue
        fingerprint = analysis_fingerprint(item)
        if fingerprint not in seen:
            seen.add(fingerprint)
            out.append(item)
    return out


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


def _compact_financials(fin: Any) -> Any:
    """Preserve legacy financials dict or summarize FinancialStatementsDTO v6 cleanly for Part 09."""
    if not isinstance(fin, dict) or not fin:
        return fin
    if "quarterly" not in fin and "annual" not in fin:
        return fin
    summary: Dict[str, Any] = {
        k: fin.get(k)
        for k in (
            "schema_version",
            "ticker",
            "market",
            "currency",
            "provider",
            "provider_symbol",
            "data_status",
            "coverage_status",
            "core_coverage_pct",
            "expanded_coverage_pct",
            "synced_at",
        )
        if fin.get(k) is not None
    }
    for kind in ("annual", "quarterly"):
        cats = fin.get(kind)
        if isinstance(cats, list):
            summary[f"{kind}_statements"] = [
                {
                    "statement_type": c.get("statement_type"),
                    "period_keys": [p.get("period_key") for p in (c.get("periods") or []) if isinstance(p, dict)][:8],
                }
                for c in cats
                if isinstance(c, dict)
            ]
    for extra in ("ratios_annual", "ratios_quarterly", "summary_chart_annual", "summary_chart_quarterly"):
        if fin.get(extra) is not None:
            summary[extra] = fin[extra]
    return summary


def _format_financials_v6_section(fin: Dict[str, Any], section_num: int) -> List[str]:
    """Render FinancialStatementsDTO v6 cached multi-period tables & ratios cleanly."""
    ccy_code = str(fin.get("currency") or "USD").upper()
    fin_ccy = "฿" if ccy_code == "THB" else ("$" if ccy_code == "USD" else f"{ccy_code} ")
    lines = [
        f"## {section_num}. Normalized Multi-Period Financial Statements (Cache v{fin.get('schema_version', '6')})",
        f"- **Provider / Symbol:** `{fin.get('provider', 'N/A')}` (`{fin.get('provider_symbol') or fin.get('ticker', 'N/A')}`) | **Currency:** `{ccy_code}`",
        f"- **Data Status:** `{fin.get('data_status', 'N/A')}` | **Coverage:** `{fin.get('coverage_status', 'N/A')}` (Core `{fin.get('core_coverage_pct', 'N/A')}%` | Expanded `{fin.get('expanded_coverage_pct', 'N/A')}%`)",
        "",
    ]

    for kind_key, kind_label in (("annual", "Annual"), ("quarterly", "Quarterly")):
        categories = fin.get(kind_key)
        if not isinstance(categories, list) or not categories:
            continue
        lines.append(f"### {kind_label} Financial Statements")
        for cat in categories:
            if not isinstance(cat, dict):
                continue
            stmt_name = str(cat.get("statement_type") or "statement").replace("_", " ").title()
            periods = [p for p in (cat.get("periods") or []) if isinstance(p, dict)]
            periods.sort(
                key=lambda p: str(p.get("period_end_date") or p.get("period_key") or ""),
                reverse=True,
            )
            recent_periods = periods
            if not recent_periods:
                continue

            item_meta_list = cat.get("line_items") or []
            ordered_items: List[Tuple[str, str]] = []
            seen_keys: set[str] = set()
            for meta in item_meta_list:
                if isinstance(meta, dict):
                    k = str(meta.get("canonical_key") or meta.get("key") or "").strip()
                    if not k or k in seen_keys:
                        continue
                    seen_keys.add(k)
                    ordered_items.append(
                        (k, str(meta.get("display_label") or meta.get("label") or k.replace("_", " ").title()))
                    )
            for p in recent_periods:
                for k in (p.get("items") or {}).keys():
                    if k not in seen_keys:
                        seen_keys.add(k)
                        ordered_items.append((k, str(k).replace("_", " ").title()))

            rows_rendered: List[str] = []
            for k, lbl in ordered_items:
                cells = [
                    _fmt_fin_cell((p.get("items") or {}).get(k), k, fin_ccy)
                    for p in recent_periods
                ]
                if any(c != "N/A" for c in cells):
                    rows_rendered.append(f"| **{lbl}** | " + " | ".join(f"`{c}`" for c in cells) + " |")
            if rows_rendered:
                headers = " | ".join(
                    str(p.get("period_key") or p.get("period_end_date") or "N/A")
                    for p in recent_periods
                )
                seps = " | ".join(":---" for _ in recent_periods)
                lines.append(f"#### {stmt_name} ({kind_label})")
                lines.append(f"| Line Item | {headers} |")
                lines.append(f"| :--- | {seps} |")
                lines.extend(rows_rendered)
                lines.append("")

    for ratio_key, ratio_label in (
        ("ratios_annual", "Annual Financial Ratios"),
        ("ratios_quarterly", "Quarterly Financial Ratios"),
    ):
        ratios = [r for r in (fin.get(ratio_key) or []) if isinstance(r, dict)]
        if not ratios:
            continue
        ratios.sort(key=lambda r: str(r.get("period_end_date") or r.get("period_key") or ""), reverse=True)
        lines.extend([
            f"### {ratio_label}",
            "| Period | Gross Margin | Operating Margin | Net Margin | FCF Margin | D/E | Current Ratio |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for r in ratios:
            lines.append(
                f"| `{r.get('period_key') or r.get('period_end_date', 'N/A')}` | "
                f"`{_fmt_num(r.get('gross_margin_pct'), suffix='%')}` | "
                f"`{_fmt_num(r.get('operating_margin_pct'), suffix='%')}` | "
                f"`{_fmt_num(r.get('net_margin_pct'), suffix='%')}` | "
                f"`{_fmt_num(r.get('fcf_margin_pct'), suffix='%')}` | "
                f"`{_fmt_num(r.get('debt_to_equity'), suffix='x')}` | "
                f"`{_fmt_num(r.get('current_ratio'), suffix='x')}` |"
            )
        lines.append("")

    return lines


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

    es = snapshot.investor_essence_context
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

    mc = snapshot.macro_context
    dg = snapshot.daily_digest
    wdg = snapshot.weekly_digest
    if (isinstance(mc, dict) and mc) or (isinstance(dg, dict) and dg) or (isinstance(wdg, dict) and wdg):
        section_hdr = "### Live @Macro, @Digest & Sidecar Macro Drift Check" if lines else "## 8. Live @Macro, @Digest & Sidecar Macro Drift Check"
        if not lines:
            lines.extend(["---", "", section_hdr])
        else:
            lines.append(section_hdr)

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


def _extract_latest_vault_guidance(earnings_calls: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], str, str]:
    """Parse YAML frontmatter guidance metadata from the newest earnings call note if present."""
    if yaml is None or not earnings_calls:
        return {}, "", ""
    for call in earnings_calls:
        if not isinstance(call, dict):
            continue
        raw_content = str(call.get("content") or "")
        fm_match = re.match(r"\A\ufeff?---\r?\n([\s\S]*?)\r?\n---(?:\r?\n|\Z)", raw_content)
        if not fm_match:
            continue
        try:
            parsed = yaml.safe_load(fm_match.group(1))
        except Exception:
            continue
        if isinstance(parsed, dict) and isinstance(parsed.get("guidance"), dict) and parsed.get("guidance"):
            period = str(parsed.get("period") or call.get("title") or "N/A")
            ec_date = str(parsed.get("date") or call.get("modified_at") or "")[:10] or "N/A"
            return parsed["guidance"], period, ec_date
    return {}, "", ""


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
        f"| **03-financials.md** | Financial statements, SEC 10-K/10-Q, Sloan/DuPont Forensics, 3Y Trajectory | {'Available' if snapshot.sec_financials or snapshot.financials or (snapshot.latest_analysis and snapshot.latest_analysis.get('quant_signals')) else 'Unavailable'} |",
        f"| **04-insider-ownership.md** | Form 4 transactions, SQLite 180D insider intelligence, ownership structure | {'Available' if snapshot.sec_insider_trades or snapshot.insider_db or (snapshot.latest_analysis and snapshot.latest_analysis.get('quant_signals')) else 'Unavailable'} |",
        f"| **05-earnings-calls.md** | Earnings call notes, guidance takeaways, transcripts, runs & 8Q Promise Credibility | {'Available' if (snapshot.earnings_calls or snapshot.promise_scores or snapshot.raw_transcripts or snapshot.earnings_call_runs) else '0 records'} ({len(snapshot.earnings_calls)} notes) |",
        f"| **06-news.md** | Curated news funnel, why-it-matters impact analysis, and YouTube mentions | {len(snapshot.news)} news / {len(snapshot.youtube_mentions)} video |",
        f"| **07-market-derivatives.md** | Analyst consensus, estimates/catalysts, FINRA shortvol, options & Max Pain | {'Available' if snapshot.options_chain or snapshot.max_pain or snapshot.put_call_ratios or snapshot.consensus or snapshot.analyst_context or snapshot.finra_shortvol or snapshot.estimate_records or snapshot.catalyst_ledger or (snapshot.latest_analysis and snapshot.latest_analysis.get('quant_signals')) else 'Unavailable'} |",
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


def format_latest_analysis(snapshot: EquityCorpusSnapshot) -> str:
    """Part 01: Latest Executive Investment Thesis, Scorecard, and Valuation."""
    latest = snapshot.latest_analysis or {}
    quant = latest.get("quant_signals", {})

    # Robust multi-schema compatibility
    scorecard = quant.get("deterministic_scorecard") or quant.get("scorecard") or {}
    rev_dcf = quant.get("reverse_dcf_result") or {}
    dcf_res = quant.get("dcf_result") or {}
    legacy_dcf = quant.get("dcf_valuation") or {}
    tactical = quant.get("tactical_setup") or {}
    kpis = quant.get("sector_kpis") or quant.get("sector_specific_kpis") or {}
    piotroski = quant.get("piotroski_breakdown") or {}
    port_context = (
        snapshot.portfolio_holding
        or latest.get("portfolio_context")
        or quant.get("portfolio_context")
        or {}
    )
    thesis_delta = latest.get("thesis_delta") or {}
    falsifiers = quant.get("thesis_falsifiers") or latest.get("thesis_falsifiers") or []

    # Scorecard fields
    action_stance = scorecard.get("action_stance") or "UNKNOWN"
    stance_reason = scorecard.get("action_stance_reason") or scorecard.get("stance_reason") or "N/A"
    core_conviction = _present(scorecard.get("core_conviction_score"))
    biz_conviction = _present(scorecard.get("business_conviction_score"), core_conviction)
    invest_conviction = _present(scorecard.get("investment_conviction_score"), core_conviction)
    exec_readiness = _present(scorecard.get("execution_readiness_score"))
    macro_alignment = scorecard.get("macro_alignment_status") or "unavailable"
    macro_effect = (
        " (Execution Readiness held to at most 6.0)"
        if "macro_regime_headwind:scorecard" in (scorecard.get("data_quality_flags") or [])
        else ""
    )
    macro_note = scorecard.get("macro_alignment_note") or ""

    # Pillar scores
    pillar1_score = _present(_pick(scorecard, "fundamental_quality_score", "fundamental_score"))
    pillar2_score = _present(_pick(scorecard, "valuation_margin_score", "valuation_score"))
    pillar3_score = _present(
        _pick(scorecard, "guidance_expectation_score", "analyst_expectations_score", "expectations_score")
    )
    pillar4_score = _present(scorecard.get("setup_readiness_score"))

    # Fundamental metrics
    f_score = _present(_pick(piotroski, "f_score") if _pick(piotroski, "f_score") is not None else quant.get("piotroski_f_score"))
    roic = _present(quant.get("roic_pct"))
    wacc = _present(
        _pick(rev_dcf, "effective_wacc_pct")
        if _pick(rev_dcf, "effective_wacc_pct") is not None
        else (
            _pick(rev_dcf.get("fixed_parameters") or {}, "wacc_pct")
            if _pick(rev_dcf.get("fixed_parameters") or {}, "wacc_pct") is not None
            else (
                _pick(rev_dcf, "raw_wacc_pct")
                if _pick(rev_dcf, "raw_wacc_pct") is not None
                else (
                    _pick(dcf_res, "wacc_pct")
                    if _pick(dcf_res, "wacc_pct") is not None
                    else (
                        _pick(legacy_dcf, "wacc_pct")
                        if _pick(legacy_dcf, "wacc_pct") is not None
                        else quant.get("wacc_pct")
                    )
                )
            )
        )
    )
    spread = _present(
        quant.get("economic_spread_pct")
        if quant.get("economic_spread_pct") is not None
        else (
            round(float(roic) - float(wacc), 2)
            if isinstance(roic, (int, float)) and isinstance(wacc, (int, float))
            else None
        )
    )
    gross_margin_trend = _gross_margin_trend(
        rev_dcf.get("historical_financials_3y"), piotroski.get("delta_gross_margin_improved")
    )

    # Valuation & Yield metrics
    adj_value = _present(_pick(quant, "peer_relative_score", "sector_adjusted_value_score", "value_score"))
    net_yield = _present(_pick(quant, "net_shareholder_yield_pct", "fcf_yield_pct"))
    buyback_yield = _present(quant.get("net_buyback_yield_pct"))
    div_yield = _present(quant.get("dividend_yield_pct"))

    # Guidance & Revisions
    beats, compared = _eps_beats((snapshot.analyst_context or {}).get("earnings_history"))
    beat_freq = f"{beats}/{compared} quarters" if compared else "N/A"
    revision_trend = (
        f"{_present(quant.get('eps_revision_net_30d'))} net revisions "
        f"(30D change: {_present(quant.get('eps_estimate_change_30d_pct'))}%)"
    )

    # Tactical setup
    stage = tactical.get("price_stage") or tactical.get("stage") or "N/A"
    setup_status = (
        tactical.get("pullback_entry_status")
        or tactical.get("breakout_entry_status")
        or tactical.get("setup")
        or "N/A"
    )
    setup_reason = tactical.get("setup_reason", "")
    current_price = _present(
        _pick(quant, "raw_analysis_price")
        if _pick(quant, "raw_analysis_price") is not None
        else (_pick(tactical, "current_price") if _pick(tactical, "current_price") is not None else legacy_dcf.get("current_price"))
    )

    # Reverse DCF details
    base_scenario = (dcf_res.get("scenarios") or {}).get("base") or {}
    target_intrinsic = _present(
        _pick(rev_dcf, "intrinsic_value_today")
        if _pick(rev_dcf, "intrinsic_value_today") is not None
        else (_pick(legacy_dcf, "intrinsic_value") if _pick(legacy_dcf, "intrinsic_value") is not None else base_scenario.get("target_price"))
    )
    # Only the reverse DCF produces a 12-month target; the generic DCF base case is a value today.
    target_12m = _present(_pick(rev_dcf, "target_price_12m"))
    upside_is_12m = _pick(rev_dcf, "upside_12m_pct") is not None
    upside_pct = _present(
        _pick(rev_dcf, "upside_12m_pct")
        if upside_is_12m
        else (_pick(legacy_dcf, "upside_pct") if _pick(legacy_dcf, "upside_pct") is not None else base_scenario.get("upside_pct"))
    )
    implied_growth = _present(
        _pick(rev_dcf, "market_implied_growth_pct")
        if _pick(rev_dcf, "market_implied_growth_pct") is not None
        else legacy_dcf.get("implied_revenue_growth_5y_pct")
    )
    implied_margin = _present(
        _pick(rev_dcf, "market_implied_margin_pct")
        if _pick(rev_dcf, "market_implied_margin_pct") is not None
        else legacy_dcf.get("implied_operating_margin_pct")
    )
    terminal_growth = _present(
        _pick(rev_dcf.get("fixed_parameters") or {}, "terminal_growth_pct")
        if _pick(rev_dcf.get("fixed_parameters") or {}, "terminal_growth_pct") is not None
        else legacy_dcf.get("terminal_growth_pct")
    )
    cons = snapshot.consensus if isinstance(snapshot.consensus, dict) else {}
    ac = snapshot.analyst_context if isinstance(snapshot.analyst_context, dict) else {}
    consensus_price = _present(
        _pick(rev_dcf, "consensus_target_price")
        if _pick(rev_dcf, "consensus_target_price") is not None
        else _pick(cons, "target_mean", "target_price")
        if _pick(cons, "target_mean", "target_price") is not None
        else ac.get("target_mean")
    )
    consensus_low = _pick(rev_dcf, "consensus_target_low") if _pick(rev_dcf, "consensus_target_low") is not None else (_pick(cons, "target_low") if _pick(cons, "target_low") is not None else ac.get("target_low"))
    consensus_high = _pick(rev_dcf, "consensus_target_high") if _pick(rev_dcf, "consensus_target_high") is not None else (_pick(cons, "target_high") if _pick(cons, "target_high") is not None else ac.get("target_high"))
    analyst_count = _present(
        _pick(rev_dcf, "analyst_count")
        if _pick(rev_dcf, "analyst_count") is not None
        else (_pick(cons, "num_analysts") if _pick(cons, "num_analysts") is not None else ac.get("num_analysts"))
    )
    sent_ctx = latest.get("sentiment_context") if has_sentiment(latest.get("sentiment_context")) else {}

    guidance_ctx = quant.get("earnings_guidance_context") or {}
    waterfall = quant.get("composite_score_waterfall") or {}
    exec_breakdown = scorecard.get("execution_score_breakdown") or {}
    ccy = _currency_prefix(snapshot)

    lines = [
        f"# {snapshot.ticker} Latest Equity Investment Thesis & Scorecard",
        "",
        f"- **Company Name:** {latest.get('company_name') or quant.get('company_name') or snapshot.ticker}",
        f"- **Analysis Date:** {latest.get('analysis_date', 'N/A')}",
        f"- **Evaluated At (UTC):** {latest.get('evaluated_at', 'N/A')}",
        f"- **Generated By:** `{latest.get('generated_by', 'equity_intel')}`",
    ]
    sidecar_age = _compute_sidecar_age_days(latest, snapshot.snapshot_at)
    if sidecar_age is not None and sidecar_age > 14:
        lines.append(
            f"- ⚠️ **Stale Sidecar Warning:** Analysis is `{sidecar_age}` days old (> 14 days); underlying price, thesis, or macro regime may have shifted."
        )
    lines.extend([
        "",
        "---",
        "",
        "## 1. Executive Action Stance & 4-Pillar Scorecard",
        f"- **Action Stance:** `{action_stance}` (Mode: `{scorecard.get('stance_mode', 'N/A')}`)",
        f"- **Stance Reason:** {stance_reason}",
        f"- **Core Business Conviction:** `{biz_conviction} / 10`",
        f"- **Investment Conviction:** `{invest_conviction} / 10`",
        f"- **Execution Readiness:** `{exec_readiness} / 10`",
        f"- **Macro Alignment:** `{macro_alignment}`{macro_effect}",
    ])
    if macro_note:
        lines.append(f"  - *Note:* {macro_note}")

    # System composite, factor scores, coverage, scale & quality flags
    if quant or scorecard:
        comp_score = quant.get("composite_score")
        lines.extend([
            "",
            "### System Composite, Coverage & Risk Profile",
            f"- **System Composite Score:** `{comp_score if comp_score is not None else 'N/A'} / 100`"
            + f" (Value: `{quant.get('value_score', 'N/A')}` | Quality: `{quant.get('quality_score', 'N/A')}` | Growth: `{quant.get('growth_score', 'N/A')}` | Momentum: `{quant.get('momentum_score', 'N/A')}` | Dividend: `{quant.get('dividend_score', 'N/A')}` | Solvency Gate: `{quant.get('solvency_score', 'N/A')}`)",
            f"- **Scorecard Coverage:** `{scorecard.get('coverage_pct', 'N/A')}%` (Verified: `{scorecard.get('verified_coverage_pct', 'N/A')}%`, Applicable Pillars: `{scorecard.get('applicable_pillars_count', 4)}`)",
        ])
        if waterfall:
            eff_w = waterfall.get("effective_weights") or {}
            miss_d = waterfall.get("missing_dimensions") or []
            solv_ok = waterfall.get("solvency_gate_passed")
            lines.append(
                f"- **Composite Waterfall:** `Weights={eff_w}` | `Missing={miss_d}` | `Solvency Gate Passed={solv_ok}`"
            )
        mkt_snap = quant.get("atomic_market_snapshot") or {}
        mkt_cap = mkt_snap.get("market_cap_str") or _fmt_num(mkt_snap.get("market_cap"), prefix=ccy)
        shares = _fmt_num(mkt_snap.get("shares_outstanding"), fmt=",.0f")
        adtv_str = _fmt_num(quant.get("adtv_local_currency"), prefix=ccy)
        lines.append(
            f"- **Scale & Risk Metrics:** Market Cap `{mkt_cap}` | Shares `{shares}` | Beta `{quant.get('beta', 'N/A')}` | Vol `{quant.get('volatility_pct', 'N/A')}%` | MDD `{quant.get('mdd_pct', 'N/A')}%` | ADTV `{adtv_str}` | Amihud 20D `{quant.get('amihud_illiquidity_20d', 'N/A')}`"
        )
        key_themes = (
            _pick(latest, "key_themes", "sentiment_themes")
            or _pick(sent_ctx, "key_themes", "sentiment_themes", "themes")
        )
        if key_themes:
            themes_str = ", ".join(str(t) for t in key_themes) if isinstance(key_themes, list) else str(key_themes)
            lines.append(f"- **Key Themes:** {themes_str}")
        if sent_ctx.get("market_sentiment") and not latest.get("market_sentiment"):
            lines.append(f"- **Market Sentiment:** `{sent_ctx['market_sentiment']}`")
        sources_sum = latest.get("sources_summary") or sent_ctx.get("sources_summary")
        if sources_sum:
            lines.append(f"- **Sentiment / Evidence Sources:** {sources_sum}")
        all_flags = list(dict.fromkeys([*(scorecard.get("data_quality_flags") or []), *(quant.get("data_quality_flags") or [])]))
        if all_flags:
            lines.append(f"- **Data Quality Flags:** `{', '.join(str(fl) for fl in all_flags)}`")
        if quant.get("dcf_discrepancy_warning"):
            lines.append(f"- ⚠️ **DCF Discrepancy Warning:** {quant['dcf_discrepancy_warning']}")

    lines.extend([
        "",
        "### 4-Pillar Score Breakdown",
        f"1. **Fundamental Quality (Pillar 1):** `{pillar1_score} / 100`",
        f"   - Piotroski F-Score: `{f_score} / 9`",
        f"   - ROIC: `{roic}%` (WACC: `{wacc}%` | Spread: `{spread}%`)",
        f"   - Gross Margin Trend YoY: `{gross_margin_trend}`",
    ])
    gaap_m = _format_margin_item(_gaap_margin_label(quant.get("gaap_operating_margin")), quant.get("gaap_operating_margin"))
    non_gaap_m = _format_margin_item("Non-GAAP Operating Margin", quant.get("non_gaap_operating_margin"))
    if gaap_m or non_gaap_m:
        if gaap_m:
            lines.append(f"   {gaap_m}")
        if non_gaap_m:
            lines.append(f"   {non_gaap_m}")
    metric_basis = quant.get("metric_basis")
    if isinstance(metric_basis, dict) and any(metric_basis.values()):
        mb_str = ", ".join(f"{k}={v}" for k, v in metric_basis.items() if v)
        lines.append(f"   - **Accounting / Metric Basis:** `{mb_str}`")
    credit_src = rev_dcf if rev_dcf.get("synthetic_credit_rating") else dcf_res
    if credit_src.get("synthetic_credit_rating"):
        lines.append(
            f"   - **Damodaran Synthetic Credit Rating:** `{credit_src.get('synthetic_credit_rating')}` "
            f"(Coverage: `{credit_src.get('interest_coverage_ratio', 'N/A')}x` | "
            f"Spread: `{credit_src.get('credit_spread_bps', 'N/A')} bps` | "
            f"Benchmark Cost of Debt: `{credit_src.get('benchmark_cost_of_debt_pct', 'N/A')}%`)"
        )

    pe_part = f" | P/E: `{quant.get('pe_ratio')}x`" if quant.get("pe_ratio") is not None else ""
    lines.extend([
        f"2. **Valuation Attractiveness (Pillar 2):** `{pillar2_score} / 100`",
        f"   - Sector Adjusted Value Score: `{adj_value} / 100`"
        + (f" (Peer Sector: `{quant.get('peer_sector', 'N/A')}`, Peers: `{quant.get('peer_count', 'N/A')}`, P/E vs Peer Median: `{quant.get('pe_vs_peer_avg_pct', 'N/A')}%`{pe_part})" if quant.get("peer_sector") or quant.get("pe_vs_peer_avg_pct") is not None or pe_part else ""),
        f"   - Net Shareholder Yield: `{net_yield}%` (Buyback: `{buyback_yield}%` | Div: `{div_yield}%` | FCF Yield: `{quant.get('fcf_yield_pct', 'N/A')}%`)",
    ])
    if quant.get("price_percentile_5y") is not None or quant.get("price_zscore_5y") is not None:
        lines.append(
            f"   - 5Y Price Context: `{quant.get('price_percentile_5y', 'N/A')}` percentile (Z-Score: `{quant.get('price_zscore_5y', 'N/A')}`)"
        )

    lines.extend([
        f"3. **Guidance & Market Expectations (Pillar 3):** `{pillar3_score} / 100`"
        + (f" (Analyst Expectations: `{_present(scorecard.get('analyst_expectations_score'))}` | Management Guidance: `{_present(scorecard.get('management_guidance_score'))}`)" if scorecard.get("analyst_expectations_score") is not None or scorecard.get("management_guidance_score") is not None else ""),
        f"   - Earnings Beat Frequency: `{beat_freq}` | Earnings Momentum Score: `{_present(quant.get('earnings_momentum_score'))}`",
        f"   - Guidance Revision Trend: `{revision_trend}`",
    ])
    if guidance_ctx:
        lines.append(
            f"   - **Earnings Call Guidance ({guidance_ctx.get('latest_fiscal_period') or guidance_ctx.get('fiscal_quarter', 'N/A')}):** "
            f"Tone=`{guidance_ctx.get('management_tone', 'N/A')}` | "
            f"Rev Guidance=`{guidance_ctx.get('revenue_growth_guidance_pct', guidance_ctx.get('revenue_guidance_yoy_pct', 'N/A'))}%` | "
            f"Margin Trajectory=`{guidance_ctx.get('operating_margin_trajectory', guidance_ctx.get('margin_guidance_direction', 'N/A'))}`"
        )
        if guidance_ctx.get("guidance_summary"):
            lines.append(f"     - *Summary:* {guidance_ctx['guidance_summary']}")
        for q_txt in (guidance_ctx.get("key_executive_quotes") or guidance_ctx.get("guidance_quotes") or []):
            lines.append(f"     - *Exec Quote:* \"{q_txt}\"")
        for claim in (guidance_ctx.get("verified_claims") or []):
            if isinstance(claim, dict):
                lines.append(
                    f"     - *Verified Claim ({claim.get('fiscal_period', 'N/A')}):* `{claim.get('metric_name')}` = `{claim.get('numeric_value') or claim.get('controlled_vocabulary_value')} {claim.get('unit', '')}` — \"{claim.get('quote_text', '')}\""
                )
    else:
        vault_guidance, ec_period, ec_date = _extract_latest_vault_guidance(snapshot.earnings_calls)
        if vault_guidance:
            rev_g = (
                vault_guidance.get("revenue_growth_guidance_pct")
                if vault_guidance.get("revenue_growth_guidance_pct") is not None
                else vault_guidance.get("revenue_guidance_yoy_pct", "N/A")
            )
            margin_t = (
                vault_guidance.get("operating_margin_trajectory")
                or vault_guidance.get("margin_guidance_direction")
                or "N/A"
            )
            lines.append(
                f"   - **Vault Earnings Call Guidance ({ec_period}, date={ec_date}):** "
                f"Tone=`{vault_guidance.get('management_tone', 'N/A')}` | Rev Guidance=`{rev_g}%` | Margin Trajectory=`{margin_t}`"
            )
            g_targets: List[str] = []
            for label, key, is_pct, is_money in (
                ("Revenue", "revenue_guidance_range_usd", False, True),
                ("Billings", "billings_guidance_range_usd", False, True),
                ("Non-GAAP OpMargin", "non_gaap_operating_margin_range_pct", True, False),
                ("Non-GAAP EPS", "non_gaap_eps_range", False, False),
            ):
                rng = vault_guidance.get(key)
                if isinstance(rng, (list, tuple)) and len(rng) >= 2:
                    if is_money:
                        g_targets.append(f"{label}={_fmt_num(rng[0], prefix='$')}–{_fmt_num(rng[1], prefix='$')}")
                    elif is_pct:
                        g_targets.append(f"{label}={rng[0]}%–{rng[1]}%")
                    else:
                        g_targets.append(f"{label}={_fmt_num(rng[0], prefix=ccy)}–{_fmt_num(rng[1], prefix=ccy)}")
            if g_targets:
                lines.append(f"     - *Guidance Targets:* {' | '.join(g_targets)}")
            for q_txt in (vault_guidance.get("key_executive_quotes") or vault_guidance.get("guidance_quotes") or []):
                lines.append(f"     - *Exec Quote:* \"{q_txt}\"")

    lines.extend([
        f"4. **Execution & Technical Momentum (Pillar 4):** `{pillar4_score} / 100`",
        f"   - Market Stage: `{stage}`",
        f"   - Tactical Setup: `{setup_status}` {f'({setup_reason})' if setup_reason else ''}",
        f"   - Key Levels: Support `{ccy}{tactical.get('key_support_level', 'N/A')}` | Resistance `{ccy}{tactical.get('key_resistance_level', 'N/A')}` | Invalidation Stop `{ccy}{tactical.get('invalidation_stop_loss', 'N/A')}`",
        f"   - Buy Zone: `{ccy}{tactical.get('buy_zone_min', 'N/A')} - {ccy}{tactical.get('buy_zone_max', 'N/A')}` (R/R: `{tactical.get('tactical_risk_reward_ratio', 'N/A')}`, Current R/R: `{tactical.get('current_rr_ratio', 'N/A')}`, Tactical Target: `{ccy}{tactical.get('tactical_target_price', 'N/A')}`)",
    ])
    if tactical.get("breakout_trigger_price") is not None or tactical.get("breakout_entry_status"):
        lines.append(
            f"   - Breakout Plan (`{tactical.get('breakout_entry_status', 'N/A')}`, Eligible: `{tactical.get('breakout_entry_eligible', False)}`): "
            f"Trigger `{ccy}{tactical.get('breakout_trigger_price', 'N/A')}` | Target `{ccy}{tactical.get('breakout_target_price', 'N/A')}` | "
            f"Stop `{ccy}{tactical.get('breakout_stop_loss', 'N/A')}` | Planned R/R `{tactical.get('breakout_planned_rr', 'N/A')}` | Vol Ratio `{tactical.get('breakout_volume_ratio', 'N/A')}x`"
        )
    if exec_breakdown:
        lines.append(f"   - Execution Score Breakdown: `{json.dumps(exec_breakdown, default=str)}`")

    lines.extend([
        "",
        "---",
        "",
        "## 2. Reverse DCF & Intrinsic Value Forensic",
        f"- **Target Intrinsic Price Today:** `{ccy}{target_intrinsic}`",
        f"- **12-Month Target Price:** `{ccy}{target_12m}`",
        f"- **DCF Upside / Downside ({'12M' if upside_is_12m else 'vs value today'}):** `{upside_pct}%`",
        f"- **Market Price Discounted:** `{ccy}{current_price}`",
        f"- **Implied Revenue Growth (Next 5Y):** `{implied_growth}%`",
        f"- **Implied Operating Margin:** `{implied_margin}%`",
        f"- **WACC Applied:** `{wacc}%` | **Terminal Growth:** `{terminal_growth}%`",
    ])

    if consensus_price != "N/A":
        lines.append(
            f"- **Wall Street Consensus Target:** `{ccy}{consensus_price}` "
            f"(Range: `{ccy}{consensus_low}` - `{ccy}{consensus_high}`, Analysts: `{analyst_count}`)"
        )

    # Deeper Reverse DCF details (MoS, PV breakdown, Exit Multiple, Archetype, Sanity Audit, Sensitivity)
    if rev_dcf:
        net_name, net_size = net_position(rev_dcf.get("net_cash_debt"))
        lines.extend([
            "",
            "### Reverse DCF Forensics, Margin-of-Safety & PV Breakdown",
            f"- **MoS Entry Price Today (15% Buffer):** `{_fmt_num(rev_dcf.get('mos_entry_price_today'), prefix=ccy)}` | **Current Margin of Safety:** `{rev_dcf.get('current_margin_of_safety_pct', 'N/A')}%` | **In Buy Zone:** `{rev_dcf.get('is_in_buy_zone', False)}` | **Required Pullback:** `{rev_dcf.get('required_pullback_pct', 'N/A')}%`",
            f"- **Exit-Multiple 12M Target:** `{_fmt_num(rev_dcf.get('target_price_exit_multiple_12m'), prefix=ccy)}` (Intrinsic Exit Multiple: `{_fmt_num(rev_dcf.get('intrinsic_value_exit_multiple'), prefix=ccy)}` | Exit Multiple Used: `{rev_dcf.get('exit_multiple_used', 'N/A')}x` | Implied Exit EV/EBITDA: `{rev_dcf.get('implied_exit_ebitda_multiple', 'N/A')}x` | Implied Perpetual g: `{rev_dcf.get('implied_perpetual_growth_from_exit_pct', 'N/A')}%`)",
            f"- **Valuation Verdict:** `{rev_dcf.get('valuation_verdict', 'unavailable')}` | **Actionable:** `{rev_dcf.get('is_actionable', True)}`"
            + (f" ({rev_dcf.get('actionability_reason')})" if rev_dcf.get("actionability_reason") else ""),
            f"- **Present Value Waterfall:** Sum PV 5Y FCF `{_fmt_num(rev_dcf.get('sum_pv_5y_fcf'), prefix=ccy)}` + Terminal Value PV `{_fmt_num(rev_dcf.get('terminal_value_pv'), prefix=ccy)}` = EV `{_fmt_num(rev_dcf.get('enterprise_value'), prefix=ccy)}` | {net_name.replace('_', ' ').title()} `{_fmt_num(net_size, prefix=ccy)}` -> Equity Value `{_fmt_num(rev_dcf.get('equity_value'), prefix=ccy)}` (Base Rev: `{_fmt_num(rev_dcf.get('base_revenue'), prefix=ccy)}`)",
            f"- **WACC & Archetype Basis:** Effective WACC `{rev_dcf.get('effective_wacc_pct', wacc)}%` (Raw: `{rev_dcf.get('raw_wacc_pct', wacc)}%` {rev_dcf.get('wacc_adjustment_reason') or ''}) | Archetype: `{rev_dcf.get('company_archetype', 'general')}` | Mid-Cycle Normalized: `{rev_dcf.get('is_mid_cycle_normalized', False)}` (Normalized Margin: `{rev_dcf.get('normalized_mid_cycle_ebit_margin_pct', 'N/A')}%` vs Reported `{rev_dcf.get('reported_ebit_margin_pct', 'N/A')}%`) | Source: `{quant.get('valuation_margin_source_used', 'N/A')}`",
        ])
        debt_and_tax = _debt_and_tax(rev_dcf) or _debt_and_tax(dcf_res)
        if debt_and_tax:
            lines.append(f"  - *Debt & Tax Assumptions:* {debt_and_tax}")
        if rev_dcf.get("archetype_rationale"):
            lines.append(f"  - *Archetype Rationale:* {rev_dcf['archetype_rationale']}")
        if rev_dcf.get("alternative_valuation_model"):
            lines.append(
                f"- **Alternative Valuation Model (`{rev_dcf['alternative_valuation_model']}`):** "
                f"Intrinsic `{_fmt_num(rev_dcf.get('alternative_intrinsic_value'), prefix=ccy)}` | "
                f"12M Target `{_fmt_num(rev_dcf.get('alternative_target_price_12m'), prefix=ccy)}` "
                f"(Upside: `{rev_dcf.get('alternative_upside_12m_pct', 'N/A')}%`, Implied ROE: `{rev_dcf.get('market_implied_roe_pct', 'N/A')}%`)"
            )
        audit = rev_dcf.get("valuation_sanity_audit") or {}
        if audit:
            lines.append(
                f"- **Valuation Sanity Audit:** Reliability=`{audit.get('model_reliability_tier', 'N/A')}` (Score: `{audit.get('reliability_score', 'N/A')}`) | "
                f"TV % of EV=`{audit.get('terminal_value_pct_of_ev', 'N/A')}%` | Terminal Dependent=`{audit.get('is_terminal_dependent', False)}` | Warnings: `{audit.get('sanity_warnings', [])}`"
            )
        sens = rev_dcf.get("sensitivity_summary") or {}
        if sens:
            lines.append(
                f"- **Sensitivity Range:** Target `{_fmt_num(sens.get('min_target_price'), prefix=ccy)} - {_fmt_num(sens.get('max_target_price'), prefix=ccy)}` "
                f"(Upside `{sens.get('min_upside_pct', 'N/A')}% to {sens.get('max_upside_pct', 'N/A')}%` | Primary Driver: `{sens.get('primary_operating_driver', 'N/A')}` | "
                f"10Y Yield Shock +50bps Delta: `{sens.get('macro_yield_shock_50bps_delta', 'N/A')}%`, +100bps: `{sens.get('macro_yield_shock_100bps_delta', 'N/A')}%`)"
            )

    # Forward DCF Bear / Base / Bull scenarios
    if dcf_res:
        scenarios = dcf_res.get("scenarios") if isinstance(dcf_res.get("scenarios"), dict) else {}
        if scenarios or dcf_res.get("valuation_verdict"):
            lines.extend([
                "",
                "### Forward DCF Scenarios (Bear / Base / Bull)",
                f"- **Forward Verdict:** `{dcf_res.get('valuation_verdict', 'N/A')}` | **Actionable:** `{dcf_res.get('is_actionable', True)}`"
                + (f" | **Invalidation Reasons:** `{dcf_res.get('invalidation_reasons')}`" if dcf_res.get("invalidation_reasons") else ""),
                f"- **WACC Inputs:** Risk-Free `{dcf_res.get('risk_free_rate_pct', 'N/A')}%` | ERP `{dcf_res.get('erp_pct', 'N/A')}%` | Cost of Equity `{dcf_res.get('cost_of_equity_pct', 'N/A')}%` | Cost of Debt `{dcf_res.get('cost_of_debt_pct', 'N/A')}%` | WACC `{dcf_res.get('wacc_pct', wacc)}%`",
            ])
            for scen_name in ("bear", "base", "bull"):
                sc = scenarios.get(scen_name)
                if isinstance(sc, dict):
                    lines.append(
                        f"  - **{scen_name.title()} Case:** Fair Value Today `{_fmt_num(sc.get('target_price'), prefix=ccy)}` | "
                        f"Upside `{sc.get('upside_pct', 'N/A')}%` | MoS `{sc.get('margin_of_safety_pct', 'N/A')}%` | "
                        f"Exit EV/EBITDA `{_fmt_num(sc.get('implied_exit_ebitda_multiple'), suffix='x')}`"
                    )
            fwd_audit = dcf_res.get("valuation_sanity_audit") or {}
            if fwd_audit:
                lines.append(
                    f"- **Forward Sanity Audit:** Reliability=`{fwd_audit.get('model_reliability_tier', 'N/A')}` | Warnings: `{fwd_audit.get('sanity_warnings', [])}`"
                )
    lines.append("")

    if kpis:
        sector_label = kpis.get("sector_name") or kpis.get("sector") or quant.get("peer_sector", "N/A")
        lines.extend([
            "---",
            "",
            "## 3. Sector-Specific Operating KPIs",
            f"- **Sector Classification:** `{sector_label}`",
        ])
        if kpis.get("sector_health_score") is not None:
            lines.append(f"- **Sector Health Score:** `{kpis.get('sector_health_score')} / 100`")
        kpi_items = kpis.get("kpis")
        if isinstance(kpi_items, list):
            for item in kpi_items:
                if isinstance(item, dict):
                    name = item.get("name", "KPI")
                    val = item.get("value", "N/A")
                    unit = item.get("unit", "")
                    unit_str = "%" if unit == "percent" else (f" {unit}" if unit and unit != "%" else unit)
                    bench = item.get("benchmark")
                    bench_str = f" (Benchmark: `{bench}`)" if bench else ""
                    lines.append(f"- **{name}:** `{val}{unit_str}`{bench_str}")
        else:
            for k, v in kpis.items():
                if k not in ("sector", "sector_name", "as_of_date", "status", "flags", "sector_health_score"):
                    lines.append(f"- **{k.replace('_', ' ').title()}:** `{v}`")
        lines.append("")

    if port_context or snapshot.holding_advisory or snapshot.watchlist_item:
        lines.extend([
            "---",
            "",
            "## 4. Portfolio Position Context, Watchlist & Advisory",
        ])
        if port_context:
            is_held = bool(port_context.get("is_held"))
            hint = _present(port_context.get("position_action_hint"))
            units_str = _fmt_num(port_context.get("units"), fmt=",.4f", default="0.0")
            avg_cost_str = _fmt_num(port_context.get("avg_cost"), fmt=",.4f", prefix=ccy, default="N/A")
            weight_str = _fmt_num(port_context.get("current_weight_pct"), fmt=",.2f", suffix="%", default="0.0%")
            pnl_str = _fmt_num(port_context.get("unrealized_pnl_pct"), fmt=",.2f", suffix="%", default="N/A")
            lines.extend([
                f"- **Holding Status:** `{'Currently Held' if is_held else 'Not Held'}`",
                f"- **Position Action Hint:** `{hint}`",
                f"- **Units Held:** `{units_str}` @ `{avg_cost_str}`",
                f"- **Portfolio Weight:** `{weight_str}`",
                f"- **Unrealized PnL:** `{pnl_str}`",
            ])
            if port_context.get("company_name"):
                lines.append(f"- **Company:** {port_context['company_name']}")
            if port_context.get("market_value_thb") is not None:
                mv_thb_str = _fmt_num(
                    port_context.get("market_value_thb"),
                    fmt=",.2f",
                    prefix="THB ",
                    default="N/A",
                )
                lines.append(f"- **Market Value (THB):** `{mv_thb_str}`")
            div_bits: List[str] = []
            if port_context.get("accumulated_dividend_thb") is not None:
                div_bits.append(f"Acc Div=`THB {_fmt_num(port_context.get('accumulated_dividend_thb'))}`")
            if port_context.get("upcoming_dividend_thb") is not None:
                div_bits.append(f"Upcoming Div=`THB {_fmt_num(port_context.get('upcoming_dividend_thb'))}`")
            if port_context.get("dividend_yield") is not None:
                div_bits.append(f"Div Yield=`{_fmt_num(port_context.get('dividend_yield'), suffix='%')}`")
            if port_context.get("pe_ratio") is not None:
                div_bits.append(f"P/E=`{_fmt_num(port_context.get('pe_ratio'), suffix='x')}`")
            if port_context.get("eps") is not None:
                div_bits.append(f"EPS=`{_fmt_num(port_context.get('eps'), prefix=ccy)}`")
            if port_context.get("payout_ratio") is not None:
                div_bits.append(f"Payout=`{_fmt_num(port_context.get('payout_ratio'), suffix='%')}`")
            if div_bits:
                lines.append(f"- **Holding Fundamentals & Dividends:** {' | '.join(div_bits)}")
        if isinstance(snapshot.holding_advisory, dict) and snapshot.holding_advisory:
            adv = snapshot.holding_advisory
            adv_rationale = adv.get("action_rationale") or adv.get("rationale")
            lines.extend([
                f"- **Portfolio Advisory Action:** `{_present(adv.get('action_code'))}` (Immediate Execution: `{adv.get('is_immediate_execution', False)}` | Track: `{_present(adv.get('evaluation_track'))}` | Macro Alignment: `{_present(adv.get('macro_alignment'))}`)",
                f"- **Target Weight / Drift:** Target `{_present(adv.get('target_weight_pct'))}%` | Current `{_present(adv.get('current_weight_pct'))}%` | Drift `{_present(adv.get('weight_drift_pct'))}%` | Bucket: `{_present(adv.get('bucket_name') or adv.get('bucket_id'))}`",
                f"- **Live Upside / Sector Quadrant:** `{_present(adv.get('live_upside_12m_pct'))}%` | Quadrant: `{_present(adv.get('sector_quadrant'))}` | Risk Contribution: `{_present(adv.get('risk_contribution_pct'))}%`",
            ])
            if adv.get("conditional_buy_zone_min") is not None or adv.get("conditional_buy_zone_max") is not None:
                lines.append(
                    f"  - *Conditional Buy Zone:* `{_fmt_num(adv.get('conditional_buy_zone_min'), prefix=ccy)}` – `{_fmt_num(adv.get('conditional_buy_zone_max'), prefix=ccy)}` | *Price Stage:* `{_present(adv.get('price_stage'))}`"
                )
            if adv.get("breached_falsifiers"):
                lines.append(f"  - *Breached Falsifiers:* `{adv['breached_falsifiers']}`")
            if adv.get("data_warnings"):
                lines.append(f"  - *Advisory Data Warnings:* `{adv['data_warnings']}`")
            if adv_rationale:
                lines.append(f"  - *Advisory Rationale:* {adv_rationale}")
        if isinstance(snapshot.watchlist_item, dict) and snapshot.watchlist_item:
            wl = snapshot.watchlist_item
            wl_target = _present(wl.get("target_price"))
            wl_curr = f" {wl['target_currency']}" if wl.get("target_currency") else ""
            lines.extend([
                f"- **Watchlist Entry Target:** `{wl_target}{wl_curr}` (Asset Type: `{_present(wl.get('asset_type'))}` | Basis: `{_present(wl.get('target_price_basis'))}` | Bucket: `{_present(wl.get('applied_bucket_name') or wl.get('suggested_bucket_id'))}`)",
            ])
            if wl.get("notes"):
                lines.append(f"  - *Watchlist Notes:* {wl['notes']}")
        lines.append("")

    if thesis_delta:
        lines.extend([
            "---",
            "",
            "## 5. Thesis Evolution Delta",
            f"- **Previous Analysis Date:** `{thesis_delta.get('previous_analysis_date', 'N/A')}`",
            f"- **Stance Change:** `{thesis_delta.get('previous_action_stance', 'N/A')}` ➔ `{thesis_delta.get('current_action_stance', action_stance)}`",
            f"- **Price Change Since Previous:** `{thesis_delta.get('price_change_pct', 0)}%`",
            f"- **Conviction Score Delta:** `{thesis_delta.get('conviction_score_delta', 0)}`",
            f"- **Target Price Delta:** `{thesis_delta.get('target_price_change_pct', 0)}%`",
            f"- **Breached Falsifiers:** {len(thesis_delta.get('breached_falsifiers', []))}",
            "",
        ])

    if falsifiers or snapshot.active_thesis or snapshot.thesis_pending_exceptions:
        lines.extend([
            "---",
            "",
            "## 6. Thesis Falsifiers, Active Vault Thesis & Watchdog Triggers",
        ])
        for f in falsifiers:
            if not isinstance(f, dict):
                continue
            name = f.get("metric_name") or f.get("falsifier_id", "Falsifier")
            cond = str(f.get("condition") or "").strip()
            thr = f.get("threshold_value")
            if thr is not None and str(thr) not in cond:
                unit = f" {f['unit']}" if f.get("unit") else ""
                cond_display = f"{cond} {thr}{unit}".strip() if cond else f"{thr}{unit}"
            else:
                cond_display = cond or "N/A"
            expl = f.get("narrative_explanation") or f.get("explanation", "")
            lines.append(f"- **{name}:** `{cond_display}`")
            if expl:
                lines.append(f"  - *Impact:* {expl}")
        if isinstance(snapshot.active_thesis, dict) and snapshot.active_thesis:
            lines.extend(_format_active_thesis_lines(snapshot.active_thesis))
        if snapshot.thesis_pending_exceptions:
            lines.extend(_format_pending_exceptions_lines(snapshot.thesis_pending_exceptions))
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 7. Narrative Investment Thesis",
        "### Base Case Summary",
        f"{latest.get('base_case_summary', 'No executive summary provided.')}",
        "",
        "### Detailed Narrative Analysis",
        f"{latest.get('narrative_analysis', 'No detailed narrative analysis provided.')}",
        "",
    ])

    for list_key, heading in (
        ("key_catalysts", "### Key Catalysts"),
        ("tail_risks", "### Tail Risks & Downside Scenarios"),
        ("key_risks", "### Key Investment Risks"),
        ("report_references", "### Sentiment & Report References"),
    ):
        items = latest.get(list_key) or sent_ctx.get(list_key)
        if isinstance(items, list) and items:
            lines.append(heading)
            for it in items:
                lines.append(f"- {it}" if isinstance(it, str) else f"- {json.dumps(it, default=str)}")
            lines.append("")

    if isinstance(snapshot.position_review, dict) and snapshot.position_review:
        lines.extend(_format_position_review_lines(snapshot.position_review, ccy=ccy))

    parity_lines = _format_roundtable_parity_sections(
        snapshot,
        ccy=ccy,
        analysis_date=latest.get("analysis_date"),
        macro_alignment=macro_alignment,
        macro_note=macro_note,
    )
    if parity_lines:
        lines.extend(parity_lines)

    return "\n".join(lines)


def format_historical_analyses(snapshot: EquityCorpusSnapshot) -> str:
    """Part 02: Historical Analysis Sidecars (deduplicated & valuation-enriched)."""
    records = _dedupe_historical_analyses(snapshot.historical_analyses)
    ccy = _currency_prefix(snapshot)
    lines = [
        f"# {snapshot.ticker} Analysis History & Thesis Evolution",
        "",
        f"Total retained sidecars: {len(records)}",
        "",
    ]

    if not records:
        lines.append("No historical analysis records available beyond the latest report.")
        return "\n".join(lines)

    for idx, item in enumerate(records, start=1):
        quant = item.get("quant_signals") if isinstance(item.get("quant_signals"), dict) else {}
        sent = item.get("sentiment_context") if isinstance(item.get("sentiment_context"), dict) else {}
        read_the_news = has_sentiment(sent) or not sent
        if not read_the_news:
            sent = {}
        scorecard = (
            _pick(quant, "deterministic_scorecard", "scorecard")
            or _pick(item, "deterministic_scorecard", "scorecard")
            or {}
        )
        piotroski = quant.get("piotroski_breakdown") or item.get("piotroski_breakdown") or {}
        rev_dcf = quant.get("reverse_dcf_result") or item.get("reverse_dcf_result") or {}
        dcf_obj = quant.get("dcf_result") or item.get("dcf_result") or {}
        dcf_scenarios = (dcf_obj.get("scenarios") if isinstance(dcf_obj, dict) else None) or {}
        fwd_base = dcf_scenarios.get("base") if isinstance(dcf_scenarios, dict) else {}
        sentiment = _present(
            (_pick(item, "market_sentiment") if read_the_news else None) or _pick(sent, "market_sentiment", "sentiment")
        )
        stance = scorecard.get("action_stance") or (sentiment if sentiment != "N/A" else "N/A")
        conviction = _present(
            _pick(scorecard, "core_conviction_score", "business_conviction_score")
            if _pick(scorecard, "core_conviction_score", "business_conviction_score") is not None
            else item.get("composite_score")
        )
        comp_score = _present(_pick(quant, "composite_score") if _pick(quant, "composite_score") is not None else item.get("composite_score"))
        px = _pick(quant, "raw_analysis_price") if _pick(quant, "raw_analysis_price") is not None else _pick(item, "raw_analysis_price", "price_at_analysis")
        intrinsic_today = rev_dcf.get("intrinsic_value_today")
        target_12m = rev_dcf.get("target_price_12m")
        mos_entry = rev_dcf.get("mos_entry_price_today")
        upside_12m = rev_dcf.get("upside_12m_pct")
        fwd_target = fwd_base.get("target_price") if isinstance(fwd_base, dict) else None
        fwd_upside = fwd_base.get("upside_pct") if isinstance(fwd_base, dict) else None
        f_score = _present(_pick(piotroski, "f_score") if _pick(piotroski, "f_score") is not None else _pick(quant, "piotroski_f_score") if _pick(quant, "piotroski_f_score") is not None else item.get("piotroski_f_score"))
        roic = _present(_pick(quant, "roic_pct") if _pick(quant, "roic_pct") is not None else item.get("roic_pct"))
        rev_growth = _present(_pick(quant, "revenue_growth_yoy_pct") if _pick(quant, "revenue_growth_yoy_pct") is not None else item.get("revenue_growth_yoy_pct"))
        eval_at = str(item.get("evaluated_at") or quant.get("evaluated_at") or "N/A")[:16]
        hist_themes = _pick(item, "key_themes", "sentiment_themes") or _pick(sent, "key_themes", "sentiment_themes")

        rec_lines = [
            f"## Record {idx}: {item.get('analysis_date', 'N/A')} ({eval_at})",
            f"- **Narrative Status:** `{item.get('narrative_status') or 'unspecified'}`",
            f"- **Stance:** `{stance}` | **Sentiment:** `{sentiment}` | **Price at Analysis:** `{_fmt_num(px, prefix=ccy)}`",
            f"- **Conviction:** `{conviction} / 10` | **Composite Score:** `{comp_score} / 100`",
            f"- **Valuation Targets:** Intrinsic Today `{_fmt_num(intrinsic_today, prefix=ccy)}` | "
            f"12M Reverse Target `{_fmt_num(target_12m, prefix=ccy)}` (`{_fmt_num(upside_12m, suffix='%')}`) | "
            f"MoS Entry `{_fmt_num(mos_entry, prefix=ccy)}` | Forward DCF Base `{_fmt_num(fwd_target, prefix=ccy)}` (`{_fmt_num(fwd_upside, suffix='%')}`)",
            f"- **F-Score:** `{f_score} / 9` | **ROIC:** `{roic}%` | **Revenue Growth YoY:** `{rev_growth}%`",
        ]
        if hist_themes:
            ht_str = ", ".join(str(t) for t in hist_themes) if isinstance(hist_themes, list) else str(hist_themes)
            rec_lines.append(f"- **Key Themes:** {ht_str}")
        rec_lines.extend([
            f"- **Base Case Summary:** {item.get('base_case_summary', 'N/A')}",
            str(item.get("narrative_analysis") or ""),
            "",
            "---",
            "",
        ])
        lines.extend(rec_lines)

    return "\n".join(lines)


def format_financials(snapshot: EquityCorpusSnapshot) -> str:
    """Part 03: Financial Statements & SEC EDGAR Filings."""
    sec_fin = snapshot.sec_financials
    fin = snapshot.financials
    quant = (snapshot.latest_analysis or {}).get("quant_signals", {})
    piotroski = quant.get("piotroski_breakdown") or {}

    lines = [
        f"# {snapshot.ticker} Financial Statements & Regulatory Filings",
        "",
    ]

    section_idx = 1
    if sec_fin:
        sec_ccy = str(sec_fin.get("reporting_currency") or "USD")
        sec_prefix = "$" if sec_ccy == "USD" else f"{sec_ccy} "
        lines.extend([
            f"## {section_idx}. SEC EDGAR 10-K / 10-Q Financial Statements",
            f"- **Source:** SEC EDGAR (CIK: `{sec_fin.get('cik', 'N/A')}`)",
            f"- **Entity Name:** `{sec_fin.get('entity_name', snapshot.ticker)}`",
            f"- **Latest Filing / As-of Date:** `{sec_fin.get('as_of_date') or sec_fin.get('latest_filing_date', 'N/A')}`",
            "",
        ])
        section_idx += 1

        # Summary Metrics if present
        if sec_fin.get("revenue_usd") is not None or sec_fin.get("operating_cash_flow_usd") is not None:
            lines.extend([
                f"### Key Reported Summary Metrics ({sec_ccy})",
                "- **Period:** the last four quarters up to the as-of date; debt and shares on that date",
                f"- **Revenue:** `{_fmt_num(sec_fin.get('revenue_usd'), prefix=sec_prefix, default='N/A')}`",
                f"- **Operating Cash Flow:** `{_fmt_num(sec_fin.get('operating_cash_flow_usd'), prefix=sec_prefix, default='N/A')}`",
                f"- **Capital Expenditures:** `{_fmt_num(sec_fin.get('capex_usd'), prefix=sec_prefix, default='N/A')}`",
                f"- **Free Cash Flow:** `{_fmt_num(sec_fin.get('free_cash_flow_usd'), prefix=sec_prefix, default='N/A')}` (Margin: `{_fmt_pct_ratio(sec_fin.get('free_cash_flow_margin'), default='N/A')}`)",
                f"- **Long-Term Debt:** `{_fmt_num(sec_fin.get('long_term_debt_usd'), prefix=sec_prefix, default='N/A')}`",
                f"- **Debt to OCF Ratio:** `{_fmt_num(sec_fin.get('debt_to_ocf_ratio'), suffix='x', default='N/A')}`",
                f"- **Shares Outstanding:** `{_fmt_num(sec_fin.get('shares_outstanding'), fmt=',.0f', default='N/A')}`",
                "",
            ])

        sec_facts = sec_fin.get("facts") or []
        if isinstance(sec_facts, list) and sec_facts:
            lines.extend([
                "### SEC EDGAR XBRL Reported Facts (10-K / 10-Q Provenance)",
                "| Concept Tag | Label | Form | FY / FP | Value | Unit | Period Start | Period End | Filed | Accession |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            for sf in sec_facts:
                if not isinstance(sf, dict):
                    continue
                fy_fp = f"{sf.get('fy', '-')}/{sf.get('fp', '-')}"
                unit = str(sf.get("unit") or "-")
                raw_val = sf.get("val")
                val_str = _fmt_num(raw_val, prefix="$" if "USD" in unit.upper() else "", fmt=",.2f" if isinstance(raw_val, float) and abs(raw_val) < 1000 else ",.0f", default="N/A") if isinstance(raw_val, (int, float)) else str(raw_val or "N/A")
                lines.append(
                    f"| `{sf.get('concept_tag', 'N/A')}` | {sf.get('label', '-')} | `{sf.get('form', '-')}` | "
                    f"`{fy_fp}` | `{val_str}` | `{unit}` | `{sf.get('start') or '-'}` | `{sf.get('end', '-')}` | `{sf.get('filed', '-')}` | `{sf.get('accn', '-')}` |"
                )
            lines.append("")

        statements = sec_fin.get("statements", {})
        if statements:
            for name, data in statements.items():
                lines.append(f"### {name.title().replace('_', ' ')}")
                if isinstance(data, dict):
                    lines.append("| Metric | Value | Currency |")
                    lines.append("| :--- | :--- | :--- |")
                    for k, v in data.items():
                        lines.append(f"| {k} | {v} | {sec_ccy} |")
                    lines.append("")

    if isinstance(fin, dict) and fin:
        if "quarterly" in fin or "annual" in fin:
            lines.extend(_format_financials_v6_section(fin, section_num=section_idx))
        else:
            lines.extend([
                f"## {section_idx}. Standard Financial Statements",
                f"- **Fiscal Year / Period:** `{fin.get('period', 'N/A')}`",
                "",
            ])
            for statement_type in ("income_statement", "balance_sheet", "cash_flow"):
                data = fin.get(statement_type)
                if data and isinstance(data, dict):
                    lines.append(f"### {statement_type.replace('_', ' ').title()}")
                    lines.append("| Line Item | Value |")
                    lines.append("| :--- | :--- |")
                    for k, v in data.items():
                        lines.append(f"| {k} | {v} |")
                    lines.append("")

    # Fallback to rich quantitative financial statement tables from quant_signals
    if quant:
        lines.extend([
            "## Quantitative Financial Performance & Capital Health",
            "",
            "### Operating Performance & Cash Flow Quality",
            "| Metric | Value | Institutional Interpretation |",
            "| :--- | :--- | :--- |",
            f"| **Revenue Growth (YoY)** | `{_present(quant.get('revenue_growth_yoy_pct'))}%` | Top-line expansion rate |",
            f"| **Net Income Growth (YoY)** | `{_present(quant.get('net_income_growth_yoy_pct'))}%` | GAAP bottom-line earnings growth |",
            f"| **ROIC (Return on Invested Capital)** | `{_present(quant.get('roic_pct'))}%` | Capital deployment efficiency |",
            f"| **Free Cash Flow Margin** | `{_present(quant.get('fcf_margin_pct'))}%` | FCF as % of revenues |",
            f"| **Free Cash Flow Yield** | `{_present(quant.get('fcf_yield_pct'))}%` | Cash generated per market cap |",
            f"| **FCF 3-Year CAGR** | `{_present(quant.get('fcf_cagr_3y'))}%` | Multi-year cash generation trajectory |",
            f"| **OCF to Net Income Ratio** | `{_present(quant.get('ocf_to_net_income'))}` | Earnings quality / accrual check |",
            "",
            "### Solvency & Balance Sheet Strength",
            "| Solvency Metric | Value | Benchmark / Health |",
            "| :--- | :--- | :--- |",
            f"| **Net Debt / EBITDA** | `{_present(quant.get('net_debt_ebitda'))}x` | Leverage multiple (< 2.5x healthy) |",
            f"| **Interest Coverage** | `{_present(quant.get('interest_coverage'))}x` | Operating profit to interest expense |",
            f"| **Debt to Equity (D/E)** | `{_present(quant.get('de_ratio_pct'))}%` | Capital structure ratio |",
            f"| **Current Ratio** | `{_present(quant.get('current_ratio'))}x` | Short-term liquidity buffer |",
            f"| **Debt Quality Score** | `{_present(quant.get('debt_quality_score'))} / 100` | Proprietary debt distress model |",
            f"| **Solvency Score** | `{_present(quant.get('solvency_score'))} / 100` | Aggregate balance sheet score |",
            "",
        ])

        if piotroski:
            lines.extend([
                f"### Piotroski F-Score Structural Forensic (`{_present(piotroski.get('f_score'))} / 9`)",
                "| Audit Dimension | Test Criteria | Result |",
                "| :--- | :--- | :--- |",
                f"| **Profitability** | Positive Return on Assets (ROA > 0) | `{_piotroski_status(piotroski.get('roa_positive'))}` |",
                f"| **Profitability** | Positive Operating Cash Flow (CFO > 0) | `{_piotroski_status(piotroski.get('cfo_positive'))}` |",
                f"| **Profitability** | Improving ROA YoY | `{_piotroski_status(piotroski.get('delta_roa_positive'))}` |",
                f"| **Cash Quality** | Accrual Quality (CFO > ROA) | `{_piotroski_status(piotroski.get('accrual_quality'))}` |",
                f"| **Leverage** | Decreased Long-Term Leverage YoY | `{_piotroski_status(piotroski.get('delta_leverage_improved'))}` |",
                f"| **Liquidity** | Improved Current Ratio YoY | `{_piotroski_status(piotroski.get('delta_liquidity_improved'))}` |",
                f"| **Dilution** | No Ordinary Share Dilution | `{_piotroski_status(piotroski.get('no_share_dilution'))}` |",
                f"| **Operating Efficiency** | Gross Margin Expansion YoY | `{_piotroski_status(piotroski.get('delta_gross_margin_improved'))}` |",
                f"| **Operating Efficiency** | Asset Turnover Ratio Expansion YoY | `{_piotroski_status(piotroski.get('delta_asset_turnover_improved'))}` |",
                "",
            ])

        # GAAP vs Non-GAAP Operating Margins & Damodaran Synthetic Credit Benchmark
        gaap_m = _format_margin_item(_gaap_margin_label(quant.get("gaap_operating_margin")), quant.get("gaap_operating_margin"))
        non_gaap_m = _format_margin_item("Non-GAAP Operating Margin", quant.get("non_gaap_operating_margin"))
        hist_m = _format_margin_item("Historical GAAP Operating Margin", quant.get("historical_gaap_operating_margin"))
        prov_m = _format_margin_item("Provider EBIT Margin", quant.get("provider_ebit_margin"))
        mb_dict = quant.get("metric_basis") if isinstance(quant.get("metric_basis"), dict) else {}
        rev_dcf_fin = quant.get("reverse_dcf_result") or {}
        dcf_fin = quant.get("dcf_result") or {}
        credit_src = rev_dcf_fin if rev_dcf_fin.get("synthetic_credit_rating") else dcf_fin
        if gaap_m or non_gaap_m or hist_m or prov_m or credit_src.get("synthetic_credit_rating"):
            lines.append("### Margin Reconciliation & Synthetic Credit Profile")
            for m_line in (gaap_m, non_gaap_m, hist_m, prov_m):
                if m_line:
                    lines.append(m_line)
            if quant.get("valuation_margin_source_used"):
                lines.append(f"- **Valuation Margin Basis Used:** `{quant['valuation_margin_source_used']}`")
            if mb_dict and any(mb_dict.values()):
                lines.append(
                    "- **Metric Basis Metadata:** `" + ", ".join(f"{k}={v}" for k, v in mb_dict.items() if v) + "`"
                )
            if credit_src.get("synthetic_credit_rating"):
                debt_and_tax = _debt_and_tax(credit_src)
                tax_str = f" | {debt_and_tax}" if debt_and_tax else ""
                lines.append(
                    f"- **Damodaran Synthetic Credit Rating:** `{credit_src.get('synthetic_credit_rating')}` | "
                    f"Spread: `{credit_src.get('credit_spread_bps', 'N/A')} bps` | "
                    f"Benchmark Cost of Debt: `{credit_src.get('benchmark_cost_of_debt_pct', 'N/A')}%`{tax_str}"
                )
            lines.append("")

        # Sloan Accrual & DuPont 3-Factor Forensics
        lines.extend(_format_forensics_lines(quant.get("sloan_accrual"), quant.get("dupont_breakdown")))

        # 3-Year Historical Revenue / Margin / R&D / SG&A / ROIC / FCF / CapEx Trajectory
        hist_3y = (
            rev_dcf_fin.get("historical_financials_3y")
            or dcf_fin.get("historical_financials_3y")
            or quant.get("historical_financials_3y")
            or []
        )
        if isinstance(hist_3y, list) and hist_3y:
            lines.extend([
                "### 3-Year Historical Financial Trajectory",
                "| Fiscal Year | Revenue | YoY Growth | Gross Margin | EBIT | EBIT Margin | R&D % | SG&A % | ROIC % | CapEx | CapEx/D&A | FCF | Reinvestment Phase |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            ccy = _currency_prefix(snapshot)
            for yr in hist_3y:
                if isinstance(yr, dict):
                    lines.append(
                        f"| `{yr.get('fiscal_year', 'N/A')}` | "
                        f"`{_fmt_num(yr.get('revenue'), prefix=ccy)}` | "
                        f"`{_fmt_num(yr.get('revenue_growth_pct'), suffix='%')}` | "
                        f"`{_fmt_num(yr.get('gross_margin_pct'), suffix='%')}` | "
                        f"`{_fmt_num(yr.get('ebit'), prefix=ccy)}` | "
                        f"`{_fmt_num(yr.get('ebit_margin_pct'), suffix='%')}` | "
                        f"`{_fmt_num(yr.get('rd_pct_of_rev'), suffix='%')}` | "
                        f"`{_fmt_num(yr.get('sga_pct_of_rev'), suffix='%')}` | "
                        f"`{_fmt_num(yr.get('roic_pct'), suffix='%')}` | "
                        f"`{_fmt_num(yr.get('capex'), prefix=ccy)}` | "
                        f"`{_fmt_num(yr.get('capex_to_depreciation_ratio'), suffix='x')}` | "
                        f"`{_fmt_num(yr.get('fcf'), prefix=ccy)}` | "
                        f"`{yr.get('reinvestment_lifecycle_phase', 'N/A')}` |"
                    )
            lines.append("")

    if not sec_fin and not fin and not quant:
        lines.append("No stored financial statement records available for this stock.")

    return "\n".join(lines)


def format_insider_ownership(snapshot: EquityCorpusSnapshot) -> str:
    """Part 04: Form 4 Insider Trades, SQLite 180D Insider Intelligence & Conviction."""
    sec_insider = snapshot.sec_insider_trades
    insider_db = snapshot.insider_db or snapshot.insider_filings
    quant = (snapshot.latest_analysis or {}).get("quant_signals", {})
    insider_conv = quant.get("insider_conviction") or {}
    smart_money = quant.get("smart_money_flags") or {}
    ccy = _currency_prefix(snapshot)

    lines = [
        f"# {snapshot.ticker} Insider Transactions & Management Conviction",
        "",
    ]

    insider_section_idx = 1
    if isinstance(insider_db, dict) and insider_db:
        recl = int(insider_db.get("reclassified_zero_dollar_buys") or 0)
        win_val = insider_db.get("window_days", "ALL")
        win_heading = f"{win_val}-Day" if isinstance(win_val, int) else "Full Retained"
        win_short = f"{win_val}D" if isinstance(win_val, int) else "Retained"
        lines.extend([
            f"## {insider_section_idx}. Audited {win_heading} Insider Intelligence (SQLite Ledger)",
            f"- **Source Provenance:** `{insider_db.get('source_provenance', 'N/A')}` (Window: `{win_val}` | Total Rows: `{insider_db.get('total_rows', 0)}`)",
            f"- **Open-Market Paid Buys (Code P):** `{insider_db.get('open_market_buy_count', 0)}` txns | `{_fmt_num(insider_db.get('open_market_buy_shares'), fmt=',.0f', default='0')}` shares | `{_fmt_num(insider_db.get('open_market_buy_usd'), prefix='$', default='$0.00')}`",
            f"- **Discretionary Open-Market Sales (Code S):** `{insider_db.get('open_market_sale_count', 0)}` txns | **Option/Award Paired Sales:** `{insider_db.get('paired_exercise_sale_count', 0)}` txns | Total Sale Value: `{_fmt_num(insider_db.get('total_sale_usd'), prefix='$', default='$0.00')}`",
            f"- **Compensation Events:** Exercise (M) `{insider_db.get('exercise_count', 0)}` | Award/Grant (A) `{insider_db.get('award_grant_count', 0)}` | Tax Withhold (F) `{insider_db.get('tax_withhold_count', 0)}`",
        ])
        insider_section_idx += 1
        if recl > 0:
            lines.append(
                f"- ⚠️ **Data Hygiene Adjustment:** Reclassified `{recl}` zero-dollar ($0) yfinance P rows as Code A grants/awards (not discretionary open-market conviction buys)."
            )
        notable = insider_db.get("recent_notable") or []
        if notable:
            lines.extend([
                "",
                f"### Recent Notable Open-Market Insider Transactions ({win_short})",
                "| Date | Insider | Title | Code | Shares | Price | USD Value | Paired Exercise |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            for row in notable:
                if isinstance(row, dict):
                    lines.append(
                        f"| {row.get('transaction_date', 'N/A')} | {row.get('owner', 'Unknown')} | "
                        f"{row.get('officer_title', '')} | {row.get('effective_code', 'N/A')} | "
                        f"{row.get('shares', 0)} | `{_fmt_num(row.get('price_per_share'), prefix='$')}` | "
                        f"`{_fmt_num(row.get('usd_value'), fmt=',.0f', prefix='$')}` | `{row.get('paired_exercise', False)}` |"
                    )
        all_tx = insider_db.get("transactions") or []
        if all_tx:
            lines.extend([
                "",
                f"### Full {win_short} SQLite Insider Filings & Non-Open-Market Transactions",
                "| Date | Filed At | Tx ID | Accession | Insider | Title | Raw Code | Eff Code | A/D | Shares | Price | USD Value | Shares Following | Nature | Deriv | Weight | Roles | Amend | XML | YF |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            for row in all_tx:
                if isinstance(row, dict):
                    roles = "/".join(
                        r_lbl
                        for r_lbl, r_flag in (
                            ("Dir", row.get("is_director")),
                            ("Off", row.get("is_officer")),
                            ("10%", row.get("is_ten_percent_owner")),
                        )
                        if r_flag
                    ) or "-"
                    lines.append(
                        f"| {row.get('transaction_date', 'N/A')} | {row.get('filed_at', 'N/A')} | "
                        f"`{row.get('transaction_id', 'N/A')}` | `{row.get('accession_number', 'N/A')}` | "
                        f"{row.get('owner', 'Unknown')} | {row.get('officer_title', '')} | "
                        f"`{row.get('raw_code', row.get('effective_code', 'N/A'))}` | `{row.get('effective_code', 'N/A')}` | "
                        f"`{row.get('acquired_or_disposed', '')}` | {row.get('shares', 0)} | "
                        f"`{_fmt_num(row.get('price_per_share'), prefix='$')}` | "
                        f"`{_fmt_num(row.get('usd_value'), fmt=',.0f', prefix='$')}` | "
                        f"`{_fmt_num(row.get('shares_owned_following'), fmt=',.0f')}` | "
                        f"`{_present(row.get('ownership_nature'), '-')}` | `{bool(row.get('is_derivative', False))}` | "
                        f"`{_fmt_num(row.get('normalized_weight'), fmt='.4f')}` | `{roles}` | "
                        f"`{bool(row.get('is_amendment', False))}` | `{row.get('has_raw_xml', '')}` | `{row.get('is_yf', False)}` |"
                    )
        lines.append("")

    if sec_insider:
        raw_sentiment = sec_insider.get("sentiment")
        if not raw_sentiment:
            p_val = _to_float_or_none(sec_insider.get("p_notional_sum_90d")) or 0.0
            s_val = _to_float_or_none(sec_insider.get("s_notional_sum_90d")) or 0.0
            nbr = _to_float_or_none(sec_insider.get("net_buy_ratio_90d"))
            if nbr is not None:
                raw_sentiment = "BULLISH" if nbr > 0.05 else ("BEARISH" if nbr < -0.05 else "NEUTRAL")
            elif p_val > 0 and p_val > s_val:
                raw_sentiment = "BULLISH"
            elif s_val > 0 and s_val > p_val:
                raw_sentiment = "BEARISH"
            else:
                raw_sentiment = "NEUTRAL"
        lines.extend([
            f"## {insider_section_idx}. SEC Form 4 Filings Summary",
            f"- **Net Insider Sentiment:** `{raw_sentiment}`",
            f"- **Net Buy Ratio (90D):** `{sec_insider.get('net_buy_ratio_90d', 'N/A')}`",
            f"- **Total Open Market Purchases (90D):** `{_fmt_num(sec_insider.get('p_notional_sum_90d'), prefix='$', default='$0.00')}`",
            f"- **Total Open Market Sales (90D):** `{_fmt_num(sec_insider.get('s_notional_sum_90d'), prefix='$', default='$0.00')}`",
            "",
            "### Form 4 Filings Log",
            "| Filing Date | Insider Name | Title | Transaction | Shares | Price | Value |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        insider_section_idx += 1

        trades = sec_insider.get("transactions", [])
        if isinstance(trades, list):
            for t in trades:
                if not isinstance(t, dict):
                    continue
                date_val = t.get("filing_date") or t.get("transaction_date", "N/A")
                name_val = t.get("insider_name") or t.get("reporting_owner", "N/A")
                title_val = t.get("title") or t.get("officer_title", "N/A")
                type_val = t.get("transaction_type") or t.get("transaction_code", "N/A")
                shares_val = t.get("shares", "N/A")
                price_val = t.get("price") if t.get("price") is not None else t.get("price_per_share")
                notional_val = t.get("value") if t.get("value") is not None else t.get("notional_usd")
                lines.append(
                    f"| {date_val} | {name_val} | {title_val} | {type_val} | "
                    f"{_fmt_num(shares_val, fmt=',.0f', default=str(shares_val))} | "
                    f"`{_fmt_num(price_val, fmt=',.2f', prefix='$')}` | "
                    f"`{_fmt_num(notional_val, fmt=',.0f', prefix='$')}` |"
                )
        lines.append("")

    # Fallback to quant engine smart money & insider conviction
    if insider_conv or smart_money:
        lines.extend([
            f"## {insider_section_idx}. Ownership Structure & Smart Money Conviction",
            "",
            "### Institutional & Insider Ownership Breakdown",
            f"- **Institutional Ownership:** `{smart_money.get('institutional_ownership_pct', 'N/A')}%`",
            f"- **Insider Ownership:** `{smart_money.get('insider_ownership_pct', 'N/A')}%`",
            f"- **Short Interest:** `{smart_money.get('short_interest_pct', 'N/A')}%` (Short Squeeze Risk: `{'YES' if smart_money.get('short_squeeze_risk') else 'NO'}`)",
            f"- **Overall Smart Money Signal:** `{smart_money.get('overall_smart_money_flag') or smart_money.get('insider_signal') or 'neutral'}`",
            "",
            "### 90-Day Insider Trading Activity (Quant Audited)",
            f"- **Open Market Purchases (Code P):** `{insider_conv.get('open_market_p_count_90d', 0)}` transactions (Total: `${insider_conv.get('open_market_p_value_usd_str', '0.00')}`)",
            f"- **Open Market Sales (Code S):** `{insider_conv.get('open_market_s_count_90d', 0)}` transactions (Total: `${insider_conv.get('open_market_s_value_usd_str', '0.00')}`)",
            f"- **Rule 10b5-1 Planned Sales:** `{insider_conv.get('rule_10b5_1_s_count_90d', 0)}` transactions (Total: `${insider_conv.get('rule_10b5_1_s_value_usd_str', '0.00')}`)",
            f"- **Signal Status:** `{insider_conv.get('status', 'neutral_no_signal')}` (Confidence: `{insider_conv.get('signal_confidence', 'moderate')}`)",
            "",
        ])

    if not sec_insider and not insider_conv and not smart_money and not insider_db:
        lines.append("No SEC Form 4 insider transaction records available.")

    return "\n".join(lines)


def format_earnings_calls(snapshot: EquityCorpusSnapshot) -> str:
    """Part 05: Earnings Call Transcripts, Management Notes & Promise Track Record."""
    lines = [
        f"# {snapshot.ticker} Earnings Call Transcripts & Management Notes",
        "",
        f"Total earnings call notes: {len(snapshot.earnings_calls)}",
        "",
    ]

    # Incorporate Promise Check management credibility ledger (prefer injected snapshot field)
    try:
        from tools.market.adapters.transcript_vault_adapter import load_promise_ledger

        scores: Optional[Dict[str, Any]] = None
        ledger_data: Optional[Dict[str, Any]] = None
        if isinstance(snapshot.promise_scores, dict) and snapshot.promise_scores:
            if "scores" in snapshot.promise_scores and isinstance(snapshot.promise_scores["scores"], dict):
                scores = snapshot.promise_scores["scores"]
                ledger_data = snapshot.promise_scores.get("ledger") if isinstance(snapshot.promise_scores.get("ledger"), dict) else None
                if ledger_data is None and isinstance(snapshot.promise_scores.get("promises"), list):
                    ledger_data = {"promises": snapshot.promise_scores["promises"]}
            elif isinstance(snapshot.promise_scores.get("promises"), list) and "credibility" not in snapshot.promise_scores:
                ledger_data = snapshot.promise_scores
                from core.promise_check.scoring import compute_promise_scores

                try:
                    computed = compute_promise_scores(ledger_data)
                    scores = computed if isinstance(computed, dict) and computed else {"n_promises": len(ledger_data["promises"])}
                except Exception as exc:
                    import logging
                    logging.getLogger(__name__).warning(
                        "Failed to compute promise scores for %s: %s", snapshot.ticker, exc
                    )
                    scores = {"n_promises": len(ledger_data["promises"])}
            else:
                scores = snapshot.promise_scores
                if isinstance(snapshot.promise_scores.get("promises"), list):
                    ledger_data = {"promises": snapshot.promise_scores["promises"]}
            if ledger_data is None:
                raw_ledger = load_promise_ledger(snapshot.ticker)
                if isinstance(raw_ledger, dict):
                    ledger_data = raw_ledger
        else:
            from core.promise_check.scoring import compute_promise_scores

            raw_ledger = load_promise_ledger(snapshot.ticker)
            if raw_ledger:
                ledger_data = raw_ledger
                scores = compute_promise_scores(raw_ledger)

        if scores:
            bias = scores.get("bias", {}) or {}
            trend = scores.get("trend", {}) or {}
            window = scores.get("window", {}) or {}
            lines.extend([
                "## 🏆 Rolling 8-Quarter Management Credibility & Promise Track Record",
                f"- **Overall Credibility Score:** `{scores.get('credibility', 'N/A')} / 100` (Grade: `{scores.get('grade', 'N/A')}`, Confidence: `{scores.get('confidence', 'N/A')}`)",
                f"- **Window Covered:** `{window.get('from', 'N/A')} -> {window.get('to', 'N/A')}` ({window.get('calls', 'N/A')} calls | {scores.get('n_resolved', 0)}/{scores.get('n_promises', 0)} promises resolved)",
                f"- **Guidance Delivery Rate:** `{scores.get('delivery', 'N/A')}%` | **Transparency Score:** `{scores.get('transparency', 'N/A')}%`",
                f"- **Management Bias:** `{bias.get('label', 'N/A')}` — {bias.get('message', '')}",
                f"- **Median Guidance Delta:** `{bias.get('median_delta_pct', 'N/A')}%` (Beat Rate: `{bias.get('beat_rate', 'N/A')}%` over {bias.get('n', 0)} calls)",
                f"- **Average Milestone Slip:** `{scores.get('milestone_slip_quarters', 'N/A')} quarters` ({scores.get('milestone_slip_n', 0)} milestones tracked)",
                f"- **Trend Verdict:** `{trend.get('verdict', 'N/A')}` (Older Half Hit Rate: `{trend.get('older_half_hit_rate', 'N/A')}%` -> Newer Half: `{trend.get('newer_half_hit_rate', 'N/A')}%`)",
                "",
                "### Summary of Commitment Outcomes",
                f"- **Delivered:** `{scores.get('counts', {}).get('Delivered', 0)}`",
                f"- **Partial / Missed / Restated:** `{scores.get('counts', {}).get('Partial', 0)}` Partial, `{scores.get('counts', {}).get('Missed', 0)}` Missed, `{scores.get('counts', {}).get('Restated', 0)}` Restated",
                f"- **Quietly Dropped / Not Mentioned / Unverifiable:** `{scores.get('counts', {}).get('Quietly dropped', 0)}` Dropped, `{scores.get('counts', {}).get('Not mentioned', 0)}` Not mentioned, `{scores.get('counts', {}).get('Unverifiable', 0)}` Unverifiable",
                f"- **Pending (Future Quarters):** `{scores.get('counts', {}).get('Pending', 0)}`",
            ])
            if scores.get("top_kept"):
                lines.append(f"- **Standout Kept Promises:** `{', '.join(str(x) for x in scores['top_kept'])}`")
            if scores.get("top_broken"):
                lines.append(f"- **Standout Broken / Dropped Promises:** `{', '.join(str(x) for x in scores['top_broken'])}`")
            if isinstance(ledger_data, dict) and ledger_data.get("promises"):
                lines.extend(["", "### Notable Commitment Records"])
                for p in (ledger_data.get("promises") or []):
                    if isinstance(p, dict):
                        metric_txt = p.get("metric") or p.get("metric_th") or p.get("promise_text") or ""
                        retired_badge = " [RETIRED]" if p.get("retired") else ""
                        lines.append(
                            f"- **`{p.get('id', 'P')}`{retired_badge} [{p.get('made_in', 'N/A')} -> Due {p.get('due', 'N/A')} | {p.get('status', 'Pending')}]:** "
                            f"{metric_txt} (Delta: `{p.get('delta_pct', 'N/A')}` | Quote: \"{p.get('quote', '')}\")"
                        )
            lines.extend(["", "---", ""])
    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning("Promise ledger formatting error for %s: %s", snapshot.ticker, exc)

    if not snapshot.earnings_calls:
        lines.extend(["No retained earnings call notes found for this company.", ""])
    else:
        for call in snapshot.earnings_calls:
            rel = call.get("relative_path")
            path_line = f"- **Path:** `{rel}`" if rel else f"- **Filename:** `{call.get('filename', 'N/A')}`"
            lines.extend([
                f"## {call.get('title', 'Earnings Call')}",
                path_line,
                f"- **Recorded Date:** `{call.get('modified_at', 'N/A')}`",
                "",
                f"{call.get('content', '')}",
                "",
                "---",
                "",
            ])

    if snapshot.raw_transcripts and isinstance(snapshot.raw_transcripts, dict):
        lines.append("## Cached Raw Earnings Call Transcripts")
        for qtr in sorted(snapshot.raw_transcripts.keys(), reverse=True):
            entry = snapshot.raw_transcripts[qtr]
            txt = entry.get("text", "") if isinstance(entry, dict) else str(entry or "")
            wc = entry.get("word_count", len(txt.split())) if isinstance(entry, dict) else len(txt.split())
            lines.extend([
                f"### {qtr} Raw Transcript (`{wc:,}` words)",
                "",
                txt,
                "",
                "---",
                "",
            ])

    if snapshot.earnings_call_runs:
        lines.extend([
            "## Earnings Call Processing Runs (SQLite)",
            "| Period | Status | Kanban | Revision Ref | Transcript Hash | Vault Path |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for run in snapshot.earnings_call_runs:
            if isinstance(run, dict):
                lines.append(
                    f"| `{_present(run.get('period'))}` | `{_present(run.get('status'))}` | "
                    f"`{_present(run.get('kanban_status'), 'none')}` | `{_present(run.get('revision_ref'))}` | "
                    f"`{_present(run.get('transcript_hash'))}` | `{run.get('vault_path', '')}` |"
                )
        for run in snapshot.earnings_call_runs:
            if isinstance(run, dict) and run.get("highlights"):
                lines.extend([
                    "",
                    f"### Highlights: {_present(run.get('period'))} (Run `{_present(run.get('run_id'))}`)",
                    str(run["highlights"]),
                ])
        lines.append("")

    return "\n".join(lines)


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
    quant = (snapshot.latest_analysis or {}).get("quant_signals", {})
    rev_dcf = quant.get("reverse_dcf_result") or {}
    ccy = _currency_prefix(snapshot)

    # 1. Consensus Resolution & Upcoming/Surprise Earnings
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
            beats, compared = _eps_beats(e_hist)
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
    quant = (snapshot.latest_analysis or {}).get("quant_signals", {})
    tactical = quant.get("tactical_setup") or {}
    ccy = _currency_prefix(snapshot)

    lines.append("## 1. Market Price Telemetry")
    if ohlcv:
        lines.extend([
            f"- **Analysis Close Price:** `{ccy}{ohlcv.get('analysis_price', ohlcv.get('current_price', 'N/A'))}` (as of `{ohlcv.get('analysis_price_as_of', 'N/A')}`)",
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
        price = quant.get("raw_analysis_price") or tactical.get("current_price", "N/A")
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
    quant = (snapshot.latest_analysis or {}).get("quant_signals", {})
    resolved_insider = snapshot.insider_filings if snapshot.insider_filings is not None else snapshot.insider_db
    payload = {
        "ticker": snapshot.ticker,
        "market": snapshot.market,
        "snapshot_at": snapshot.snapshot_at,
        "metadata": snapshot.metadata,
        "latest_scorecard": quant.get("deterministic_scorecard") or quant.get("scorecard"),
        "latest_dcf": {
            "reverse_dcf_result": quant.get("reverse_dcf_result"),
            "dcf_result": quant.get("dcf_result"),
            "dcf_valuation": quant.get("dcf_valuation"),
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
