"""Accounts, insiders and ownership, and earnings calls."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from application.equity.notebooklm_export_ports import EquityCorpusSnapshot
from core.equity_analytics.f_score import f_score_text
from schemas.analysis_fields import Fields, fields_of_detail
from tools.market.notebooklm.shared import (
    _currency_prefix,
    _debt_and_tax,
    _fmt_num,
    _gaap_margin_line,
    _is_finite_num,
    _margin_line,
    _present,
)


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


def _to_float_or_none(val: Any) -> Optional[float]:
    """Return float(val) when finite, otherwise None."""
    return float(val) if _is_finite_num(val) else None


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


def format_financials(snapshot: EquityCorpusSnapshot) -> str:
    """Part 03: Financial Statements & SEC EDGAR Filings."""
    sec_fin = snapshot.sec_financials
    fin = snapshot.financials
    quant = fields_of_detail(snapshot.latest_analysis)
    piotroski = quant.section("piotroski_breakdown")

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

    # The figures of our own analysis
    if quant:
        lines.extend([
            "## Quantitative Financial Performance & Capital Health",
            "",
            "### Operating Performance & Cash Flow Quality",
            "| Metric | Value | Institutional Interpretation |",
            "| :--- | :--- | :--- |",
            f"| **Revenue Growth (YoY)** | `{quant.get('revenue_growth_yoy_pct', 'N/A')}%` | Top-line expansion rate |",
            f"| **Net Income Growth (YoY)** | `{quant.get('net_income_growth_yoy_pct', 'N/A')}%` | GAAP bottom-line earnings growth |",
            f"| **ROIC (Return on Invested Capital)** | `{quant.get('roic_pct', 'N/A')}%` | Capital deployment efficiency |",
            f"| **Free Cash Flow Margin** | `{quant.get('fcf_margin_pct', 'N/A')}%` | FCF as % of revenues |",
            f"| **Free Cash Flow Yield** | `{quant.get('fcf_yield_pct', 'N/A')}%` | Cash generated per market cap |",
            f"| **FCF 3-Year CAGR** | `{quant.get('fcf_cagr_3y', 'N/A')}%` | Multi-year cash generation trajectory |",
            f"| **OCF to Net Income Ratio** | `{quant.get('ocf_to_net_income', 'N/A')}` | Earnings quality / accrual check |",
            "",
            "### Solvency & Balance Sheet Strength",
            "| Solvency Metric | Value | Benchmark / Health |",
            "| :--- | :--- | :--- |",
            f"| **Net Debt / EBITDA** | `{quant.get('net_debt_ebitda', 'N/A')}x` | Leverage multiple (< 2.5x healthy) |",
            f"| **Interest Coverage** | `{quant.get('interest_coverage', 'N/A')}x` | Operating profit to interest expense |",
            f"| **Debt to Equity (D/E)** | `{quant.get('de_ratio_pct', 'N/A')}%` | Capital structure ratio |",
            f"| **Current Ratio** | `{quant.get('current_ratio', 'N/A')}x` | Short-term liquidity buffer |",
            f"| **Debt Quality Score** | `{quant.get('debt_quality_score', 'N/A')} / 100` | Proprietary debt distress model |",
            f"| **Solvency Score** | `{quant.get('solvency_score', 'N/A')} / 100` | Aggregate balance sheet score |",
            "",
        ])

        if piotroski:
            lines.extend([
                f"### Piotroski F-Score Structural Forensic (`{f_score_text(piotroski)}`)",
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
        gaap_m = _gaap_margin_line(quant)
        non_gaap_m = _margin_line("Non-GAAP Operating Margin", quant.section("non_gaap_operating_margin"))
        hist_m = _margin_line("Historical GAAP Operating Margin", quant.section("historical_gaap_operating_margin"))
        prov_m = _margin_line("Provider EBIT Margin", quant.section("provider_ebit_margin"))
        mb_dict = quant.get("metric_basis", {})
        rev_dcf_fin = quant.section("reverse_dcf_result")
        dcf_fin = quant.section("dcf_result")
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
                debt_and_tax = _debt_and_tax(rev_dcf_fin, dcf_fin)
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
        hist_3y = rev_dcf_fin.get("historical_financials_3y", [])
        if hist_3y:
            lines.extend([
                "### 3-Year Historical Financial Trajectory",
                "| Fiscal Year | Revenue | YoY Growth | Gross Margin | EBIT | EBIT Margin | R&D % | SG&A % | CapEx | CapEx/D&A | FCF | Reinvestment Phase |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            ccy = _currency_prefix(snapshot)
            for yr in hist_3y:
                lines.append(
                    f"| `{yr.get('fiscal_year', 'N/A')}` | "
                    f"`{_fmt_num(yr.get('revenue'), prefix=ccy)}` | "
                    f"`{_fmt_num(yr.get('revenue_growth_pct'), suffix='%')}` | "
                    f"`{_fmt_num(yr.get('gross_margin_pct'), suffix='%')}` | "
                    f"`{_fmt_num(yr.get('ebit'), prefix=ccy)}` | "
                    f"`{_fmt_num(yr.get('ebit_margin_pct'), suffix='%')}` | "
                    f"`{_fmt_num(yr.get('rd_pct_of_rev'), suffix='%')}` | "
                    f"`{_fmt_num(yr.get('sga_pct_of_rev'), suffix='%')}` | "
                    f"`{_fmt_num(yr.get('capex'), prefix=ccy)}` | "
                    f"`{_fmt_num(yr.get('capex_to_depreciation_ratio'), suffix='x')}` | "
                    f"`{_fmt_num(yr.get('fcf'), prefix=ccy)}` | "
                    f"`{yr.get('reinvestment_lifecycle_phase', 'N/A')}` |"
                )
            lines.append("")

    if not sec_fin and not fin and not quant:
        lines.append("No stored financial statement records available for this stock.")

    return "\n".join(lines)


def _insider_trades(insider: Fields, kind: str) -> str:
    """No filing that could be read is not the same as no trade."""
    if insider.get("data_status") not in ("available", "partial"):
        return "`N/A`"
    return f"`{insider[f'{kind}_count_90d']}` transactions (Total: `${insider[f'{kind}_value_usd_str']}`)"


def format_insider_ownership(snapshot: EquityCorpusSnapshot) -> str:
    """Part 04: Form 4 Insider Trades, SQLite 180D Insider Intelligence & Conviction."""
    sec_insider = snapshot.sec_insider_trades
    insider_db = snapshot.insider_db or snapshot.insider_filings
    quant = fields_of_detail(snapshot.latest_analysis)
    insider_conv = quant.section("insider_conviction")
    smart_money = quant.section("smart_money_flags")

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
            f"- **Short Interest:** `{smart_money.get('short_interest_pct', 'N/A')}%` (Short Squeeze Risk: `{'YES' if smart_money.get('short_squeeze_risk') else 'NO' if smart_money.get('short_interest_pct') is not None else 'N/A'}`)",
            f"- **Overall Smart Money Signal:** `{smart_money.get('overall_smart_money_flag', 'N/A')}`",
            "",
            "### 90-Day Insider Trading Activity (Quant Audited)",
            f"- **Open Market Purchases (Code P):** {_insider_trades(insider_conv, 'open_market_p')}",
            f"- **Open Market Sales (Code S):** {_insider_trades(insider_conv, 'open_market_s')}",
            f"- **Rule 10b5-1 Planned Sales:** {_insider_trades(insider_conv, 'rule_10b5_1_s')}",
            f"- **Signal Status:** `{insider_conv.get('status', 'N/A')}` (Confidence: `{insider_conv.get('signal_confidence', 'N/A')}`)",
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
