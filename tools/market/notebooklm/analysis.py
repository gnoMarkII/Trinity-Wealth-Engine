"""The latest analysis of the stock and the past ones."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import ValidationError

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None

from application.equity.notebooklm_export_ports import EquityCorpusSnapshot
from core.equity_analytics.bank_value_text import bank_value_lines
from core.equity_analytics.cyclical_text import cyclical_text
from core.equity_analytics.earnings_bridge import eps_beats
from core.equity_analytics.f_score import f_score_text
from core.equity_analytics.net_position import net_position
from schemas.analysis_fields import Fields, fields_of, fields_of_detail
from schemas.micro_quant_schemas import MicroQuantOutput, has_sentiment
from tools.market.analysis_reader import complete_signals
from tools.market.notebooklm.context import (
    _format_active_thesis_lines,
    _format_pending_exceptions_lines,
    _format_position_review_lines,
    _format_roundtable_parity_sections,
)
from tools.market.notebooklm.shared import (
    _currency_prefix,
    _debt_and_tax,
    _fmt_num,
    _gaap_margin_line,
    _is_finite_num,
    _margin_line,
    _pick,
    _present,
)
from tools.market.notebooklm_history import analysis_fingerprint


def _gross_margin_trend(rev_dcf: Fields, piotroski: Fields) -> str:
    """Gross margin of the last two financial years, or the F-Score test where a year is missing."""
    last_two = rev_dcf.get("historical_financials_3y", [])[-2:]
    if len(last_two) == 2 and all(_is_finite_num(year["gross_margin_pct"]) for year in last_two):
        before, now = (Decimal(str(year["gross_margin_pct"])) for year in last_two)
        word = "Improved" if now > before else "Declined" if now < before else "Unchanged"
        was, latest = (year["fiscal_year"] for year in last_two)
        return f"{word} ({was} {before}% -> {latest} {now}%)"
    improved = piotroski.get("delta_gross_margin_improved")
    if improved is None:
        return "N/A"
    return "Improved" if improved else "Not improved"


def _economic_spread(roic: Any, wacc: Any) -> str:
    if not (_is_finite_num(roic) and _is_finite_num(wacc)):
        return "N/A"
    return str((Decimal(str(roic)) - Decimal(str(wacc))).quantize(Decimal("0.01")))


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


def _add_quant_summary(
    latest: Dict[str, Any], quant: Fields, scorecard: Dict[str, Any], sent_ctx: Dict[str, Any], waterfall: Any,
    ccy: str, lines: List[str],
) -> None:
    if quant or scorecard:
        lines.extend([
            "",
            "### System Composite, Coverage & Risk Profile",
            f"- **System Composite Score:** `{quant.get('composite_score', 'N/A')} / 100`"
            + f" (Value: `{quant.get('value_score', 'N/A')}` | Quality: `{quant.get('quality_score', 'N/A')}` | Growth: `{quant.get('growth_score', 'N/A')}` | Momentum: `{quant.get('momentum_score', 'N/A')}` | Dividend: `{quant.get('dividend_score', 'N/A')}` | Solvency Gate: `{quant.get('solvency_score', 'N/A')}`)",
            f"- **Scorecard Coverage:** `{scorecard.get('coverage_pct', 'N/A')}%` (Verified: `{scorecard.get('verified_coverage_pct', 'N/A')}%`, Applicable Pillars: `{scorecard.get('applicable_pillars_count', 4)}`)",
        ])
        if waterfall:
            lines.append(
                f"- **Composite Waterfall:** `Weights %={waterfall.get('base_weight_normalized_pct') or 'N/A'}` | "
                f"`Points={waterfall.get('pillar_contributions') or 'N/A'}` | "
                f"`Dimensions with data={waterfall.get('available_dimensions_count', 'N/A')} of 5`"
            )
        mkt_snap = quant.section("atomic_market_snapshot")
        mkt_cap = mkt_snap.get("market_cap_str") or _fmt_num(mkt_snap.get("market_cap"), prefix=ccy)
        shares = _fmt_num(mkt_snap.get("shares_outstanding"), fmt=",.0f")
        adtv_str = _fmt_num(quant.get("adtv_local_currency"), prefix=ccy)
        lines.append(
            f"- **Scale & Risk Metrics:** Market Cap `{mkt_cap}` | Shares `{shares}` | Beta `{quant.get('beta', 'N/A')}` | Vol `{quant.get('volatility_pct', 'N/A')}%` | MDD `{quant.get('mdd_pct', 'N/A')}%` | ADTV `{adtv_str}` | Amihud 20D `{quant.get('amihud_illiquidity_20d', 'N/A')}`"
        )
        if sent_ctx.get("key_themes"):
            lines.append(f"- **Key Themes:** {', '.join(sent_ctx['key_themes'])}")
        if sent_ctx.get("market_sentiment") and not latest.get("market_sentiment"):
            lines.append(f"- **Market Sentiment:** `{sent_ctx['market_sentiment']}`")
        if sent_ctx.get("sources_summary"):
            lines.append(f"- **Sentiment / Evidence Sources:** {sent_ctx['sources_summary']}")
        all_flags = list(dict.fromkeys([*scorecard.get("data_quality_flags", []), *quant.get("data_quality_flags", [])]))
        if all_flags:
            lines.append(f"- **Data Quality Flags:** `{', '.join(str(fl) for fl in all_flags)}`")
        if quant.get("dcf_discrepancy_warning"):
            lines.append(f"- ⚠️ **DCF Discrepancy Warning:** {quant['dcf_discrepancy_warning']}")


def _add_margins_and_credit(
    quant: Fields, rev_dcf: Dict[str, Any], dcf_res: Dict[str, Any], lines: List[str],
) -> None:
    gaap_m = _gaap_margin_line(quant)
    non_gaap_m = _margin_line("Non-GAAP Operating Margin", quant.section("non_gaap_operating_margin"))
    if gaap_m or non_gaap_m:
        if gaap_m:
            lines.append(f"   {gaap_m}")
        if non_gaap_m:
            lines.append(f"   {non_gaap_m}")
    metric_basis = quant.get("metric_basis", {})
    if any(metric_basis.values()):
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


def _add_guidance(snapshot: EquityCorpusSnapshot, guidance_ctx: Dict[str, Any], ccy: str, lines: List[str]) -> None:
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
        for claim in guidance_ctx.get("verified_claims", []):
            stated = claim.get("numeric_value", claim.get("controlled_vocabulary_value", "N/A"))
            lines.append(
                f"     - *Verified Claim ({claim['fiscal_period']}):* `{claim['metric_name']}` = `{stated} {claim['unit']}` — \"{claim['quote_text']}\""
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


def _add_setup(tactical: Dict[str, Any], pillar4_score: Any, exec_breakdown: Any, ccy: str, lines: List[str]) -> None:
    lines.extend([
        f"4. **Execution & Technical Momentum (Pillar 4):** `{pillar4_score} / 100`",
        f"   - Market Stage: `{tactical.get('price_stage', 'N/A')}`",
        f"   - Tactical Setup: `{tactical.get('pullback_entry_status', 'N/A')}`",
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


def _add_price_targets(
    snapshot: EquityCorpusSnapshot, quant: Fields, rev_dcf: Dict[str, Any], dcf_res: Dict[str, Any],
    tactical: Dict[str, Any], wacc: Any, ccy: str, lines: List[str],
) -> None:
    current_price = quant.get("raw_analysis_price", tactical.get("current_price", "N/A"))

    # Only the reverse DCF produces a 12-month target; the generic DCF base case is a value today.
    base_scenario = dcf_res.get("scenarios", {}).get("base") or {}
    target_intrinsic = _present(rev_dcf.get("intrinsic_value_today", base_scenario.get("target_price")))
    target_12m = rev_dcf.get("target_price_12m", "N/A")
    upside_is_12m = rev_dcf.get("upside_12m_pct") is not None
    upside_pct = _present(rev_dcf.get("upside_12m_pct", base_scenario.get("upside_pct")))
    implied_growth = rev_dcf.get("market_implied_growth_pct", "N/A")
    implied_margin = rev_dcf.get("market_implied_margin_pct", "N/A")
    terminal_growth = rev_dcf.get("terminal_growth_pct", rev_dcf.get("fixed_parameters", {}).get("terminal_growth_pct", "N/A"))
    cons = snapshot.consensus or {}
    ac = snapshot.analyst_context or {}
    consensus_price = _present(rev_dcf.get("consensus_target_price", _pick(cons, "target_mean", default=ac.get("target_mean"))))
    consensus_low = _present(rev_dcf.get("consensus_target_low", _pick(cons, "target_low", default=ac.get("target_low"))))
    consensus_high = _present(rev_dcf.get("consensus_target_high", _pick(cons, "target_high", default=ac.get("target_high"))))
    analyst_count = _present(rev_dcf.get("analyst_count", _pick(cons, "num_analysts", default=ac.get("num_analysts"))))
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


def _add_reverse_dcf(
    quant: Fields, rev_dcf: Dict[str, Any], dcf_res: Dict[str, Any], wacc: Any, ccy: str, lines: List[str],
) -> None:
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
            f"- **WACC & Archetype Basis:** Effective WACC `{rev_dcf.get('effective_wacc_pct', wacc)}%` (Raw: `{rev_dcf.get('raw_wacc_pct', wacc)}%` {rev_dcf.get('wacc_adjustment_reason') or ''}) | Archetype: `{rev_dcf.get('company_archetype', 'N/A')}` | Mid-Cycle Normalized: `{rev_dcf.get('is_mid_cycle_normalized', False)}` (Normalized Margin: `{rev_dcf.get('normalized_mid_cycle_ebit_margin_pct', 'N/A')}%` vs Reported `{rev_dcf.get('reported_ebit_margin_pct', 'N/A')}%`) | Source: `{quant.get('valuation_margin_source_used') or 'N/A'}`",
        ])
        debt_and_tax = _debt_and_tax(rev_dcf, dcf_res)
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
        elif rev_dcf.get("alternative_withheld_reason"):
            lines.append(f"- **ทำไมไม่มีมูลค่า:** {rev_dcf['alternative_withheld_reason']}")
        lines.extend(f"  - {line}" for line in bank_value_lines(rev_dcf.section("bank_value_basis"), ccy))
        audit = rev_dcf.section("valuation_sanity_audit")
        if audit:
            lines.append(
                f"- **Valuation Sanity Audit:** Reliability=`{audit.get('model_reliability_tier', 'N/A')}` (Score: `{audit.get('reliability_score', 'N/A')}`) | "
                f"TV % of EV=`{audit.get('terminal_value_pct_of_ev', 'N/A')}%` | Terminal Dependent=`{audit.get('is_terminal_dependent', False)}` | Warnings: `{audit.get('sanity_warnings', [])}`"
            )
        sens = rev_dcf.section("sensitivity_summary")
        if sens:
            lines.append(
                f"- **Sensitivity Range:** Target `{_fmt_num(sens.get('min_target_price'), prefix=ccy)} - {_fmt_num(sens.get('max_target_price'), prefix=ccy)}` "
                f"(Upside `{sens.get('min_upside_pct', 'N/A')}% to {sens.get('max_upside_pct', 'N/A')}%` | Primary Driver: `{sens.get('primary_operating_driver', 'N/A')}` | "
                f"Target Price Change if 10Y Yield +50bps: `{_fmt_num(sens.get('macro_yield_shock_50bps_delta'), prefix=ccy)}`, "
                f"+100bps: `{_fmt_num(sens.get('macro_yield_shock_100bps_delta'), prefix=ccy)}`)"
            )


def _add_forward_dcf(dcf_res: Dict[str, Any], wacc: Any, ccy: str, lines: List[str]) -> None:
    if dcf_res:
        scenarios = dcf_res.get("scenarios", {})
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
                if sc:
                    lines.append(
                        f"  - **{scen_name.title()} Case:** Fair Value Today `{_fmt_num(sc.get('target_price'), prefix=ccy)}` | "
                        f"Upside `{sc.get('upside_pct', 'N/A')}%` | MoS `{sc.get('margin_of_safety_pct', 'N/A')}%` | "
                        f"Exit EV/EBITDA `{_fmt_num(sc.get('implied_exit_ebitda_multiple'), suffix='x')}`"
                    )
            fwd_audit = dcf_res.section("valuation_sanity_audit")
            if fwd_audit:
                lines.append(
                    f"- **Forward Sanity Audit:** Reliability=`{fwd_audit.get('model_reliability_tier', 'N/A')}` | Warnings: `{fwd_audit.get('sanity_warnings', [])}`"
                )


def _add_sector_kpis(quant: Fields, kpis: Any, lines: List[str]) -> None:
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


def _add_position(snapshot: EquityCorpusSnapshot, port_context: Any, ccy: str, lines: List[str]) -> None:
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


def _add_thesis(
    snapshot: EquityCorpusSnapshot, falsifiers: Any, thesis_delta: Dict[str, Any], action_stance: Any,
    lines: List[str],
) -> None:
    if thesis_delta:
        lines.extend([
            "---",
            "",
            "## 5. Thesis Evolution Delta",
            f"- **Previous Analysis Date:** `{thesis_delta.get('previous_analysis_date', 'N/A')}`",
            f"- **Stance Change:** `{_present(thesis_delta.get('previous_action_stance'))}` ➔ `{_present(thesis_delta.get('current_action_stance'), action_stance)}`",
            f"- **Price Change Since Previous:** `{_present(thesis_delta.get('price_change_pct'))}%`",
            f"- **Conviction Score Delta:** `{_present(thesis_delta.get('conviction_score_delta'))}`",
            f"- **Target Price Delta:** `{_present(thesis_delta.get('target_price_change_pct'))}%`",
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
            cond, thr = f["condition"].strip(), f["threshold_value"]
            if thr is not None and str(thr) not in cond:
                cond = f"{cond} {thr}".strip()
            lines.append(f"- **{f['metric_name'] or f['falsifier_id']}:** `{cond or 'N/A'}`")
            if f["narrative_explanation"]:
                lines.append(f"  - *Impact:* {f['narrative_explanation']}")
        if isinstance(snapshot.active_thesis, dict) and snapshot.active_thesis:
            lines.extend(_format_active_thesis_lines(snapshot.active_thesis))
        if snapshot.thesis_pending_exceptions:
            lines.extend(_format_pending_exceptions_lines(snapshot.thesis_pending_exceptions))
        lines.append("")


def _add_narrative(latest: Dict[str, Any], sent_ctx: Dict[str, Any], lines: List[str]) -> None:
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


def format_latest_analysis(snapshot: EquityCorpusSnapshot) -> str:
    """Part 01: Latest Executive Investment Thesis, Scorecard, and Valuation."""
    latest = snapshot.latest_analysis or {}
    quant = fields_of_detail(snapshot.latest_analysis)

    scorecard = quant.section("deterministic_scorecard")
    rev_dcf = quant.section("reverse_dcf_result")
    dcf_res = quant.section("dcf_result")
    tactical = quant.section("tactical_setup")
    piotroski = quant.section("piotroski_breakdown")
    kpis = quant.get("sector_kpis", {})
    falsifiers = quant.get("thesis_falsifiers", [])
    port_context = snapshot.portfolio_holding or latest.get("portfolio_context") or {}
    thesis_delta = latest.get("thesis_delta") or {}

    # Scorecard fields
    action_stance = scorecard.get("action_stance", "UNKNOWN")
    stance_reason = scorecard.get("action_stance_reason") or "N/A"
    core_conviction = scorecard.get("core_conviction_score", "N/A")
    biz_conviction = scorecard.get("business_conviction_score", core_conviction)
    invest_conviction = scorecard.get("investment_conviction_score", "N/A")
    exec_readiness = scorecard.get("execution_readiness_score", "N/A")
    macro_alignment = scorecard.get("macro_alignment_status", "unavailable")
    macro_effect = (
        " (Execution Readiness held to at most 6.0)"
        if "macro_regime_headwind:scorecard" in scorecard.get("data_quality_flags", [])
        else ""
    )
    macro_note = scorecard.get("macro_alignment_note") or ""

    # Pillar scores
    pillar1_score = scorecard.get("fundamental_quality_score", "N/A")
    pillar2_score = scorecard.get("valuation_margin_score", "N/A")
    pillar3_score = scorecard.get("guidance_expectation_score", "N/A")
    pillar4_score = scorecard.get("setup_readiness_score", "N/A")

    # Fundamental metrics
    roic = quant.get("roic_pct", "N/A")
    wacc = rev_dcf.get("effective_wacc_pct", dcf_res.get("wacc_pct", "N/A"))
    spread = _economic_spread(roic, wacc)
    gross_margin_trend = _gross_margin_trend(rev_dcf, piotroski)

    # Guidance & Revisions
    beats, compared = eps_beats((snapshot.analyst_context or {}).get("earnings_history"))
    beat_freq = f"{beats}/{compared} quarters" if compared else "N/A"
    revision_trend = (
        f"{quant.get('eps_revision_net_30d', 'N/A')} net revisions "
        f"(30D change: {quant.get('eps_estimate_change_30d_pct', 'N/A')}%)"
    )

    sent_ctx = latest.get("sentiment_context") if has_sentiment(latest.get("sentiment_context")) else {}

    guidance_ctx = quant.section("earnings_guidance_context")
    waterfall = quant.get("composite_score_waterfall", {})
    exec_breakdown = scorecard.get("execution_score_breakdown", {})
    ccy = _currency_prefix(snapshot)

    lines = [
        f"# {snapshot.ticker} Latest Equity Investment Thesis & Scorecard",
        "",
        f"- **Company Name:** {latest.get('company_name') or snapshot.ticker}",
        f"- **Analysis Date:** {latest.get('analysis_date', 'N/A')}",
        f"- **Evaluated At (UTC):** {latest.get('evaluated_at') or 'N/A'}",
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
    _add_quant_summary(latest, quant, scorecard, sent_ctx, waterfall, ccy, lines)

    lines.extend([
        "",
        "### 4-Pillar Score Breakdown",
        f"1. **Fundamental Quality (Pillar 1):** `{pillar1_score} / 100`",
        f"   - Piotroski F-Score: `{f_score_text(piotroski)}`",
        f"   - ROIC: `{roic}%` (WACC: `{wacc}%` | Spread: `{spread}%`)",
        f"   - Gross Margin Trend YoY: `{gross_margin_trend}`",
    ])
    _add_margins_and_credit(quant, rev_dcf, dcf_res, lines)

    pe_part = f" | P/E: `{quant.get('pe_ratio')}x`" if quant.get("pe_ratio") is not None else ""
    lines.extend([
        f"2. **Valuation Attractiveness (Pillar 2):** `{pillar2_score} / 100`",
        f"   - Sector Adjusted Value Score: `{quant.get('peer_relative_score', 'N/A')} / 100`"
        + (f" (Peer Sector: `{quant.get('peer_sector', 'N/A')}`, Peers: `{quant.get('peer_count', 'N/A')}`, P/E vs Peer Median: `{quant.get('pe_vs_peer_avg_pct', 'N/A')}%`{pe_part})" if quant.get("peer_sector") or quant.get("pe_vs_peer_avg_pct") is not None or pe_part else ""),
        f"   - Net Shareholder Yield: `{quant.get('net_shareholder_yield_pct', 'N/A')}%` (Buyback: `{quant.get('net_buyback_yield_pct', 'N/A')}%` | Div: `{quant.get('dividend_yield_pct', 'N/A')}%` | FCF Yield: `{quant.get('fcf_yield_pct', 'N/A')}%`)",
    ])
    if quant.get("price_percentile_5y") is not None or quant.get("price_zscore_5y") is not None:
        lines.append(
            f"   - 5Y Price Context: `{quant.get('price_percentile_5y', 'N/A')}` percentile (Z-Score: `{quant.get('price_zscore_5y', 'N/A')}`)"
        )

    lines.extend([
        f"3. **Guidance & Market Expectations (Pillar 3):** `{pillar3_score} / 100`"
        + (f" (Analyst Expectations: `{_present(scorecard.get('analyst_expectations_score'))}` | Management Guidance: `{_present(scorecard.get('management_guidance_score'))}`)" if scorecard.get("analyst_expectations_score") is not None or scorecard.get("management_guidance_score") is not None else ""),
        f"   - Earnings Beat Frequency: `{beat_freq}` | Earnings Momentum Score: `{quant.get('earnings_momentum_score', 'N/A')}`",
        f"   - Guidance Revision Trend: `{revision_trend}`",
    ])
    _add_guidance(snapshot, guidance_ctx, ccy, lines)
    _add_setup(tactical, pillar4_score, exec_breakdown, ccy, lines)
    if snapshot.cyclical_business:
        lines.append(f"- **{cyclical_text(snapshot.cyclical_business)}** (ไม่ได้รวมอยู่ในคะแนนหรือมูลค่าที่ประเมิน)")
    _add_price_targets(snapshot, quant, rev_dcf, dcf_res, tactical, wacc, ccy, lines)

    # Deeper Reverse DCF details (MoS, PV breakdown, Exit Multiple, Archetype, Sanity Audit, Sensitivity)
    _add_reverse_dcf(quant, rev_dcf, dcf_res, wacc, ccy, lines)

    # Forward DCF Bear / Base / Bull scenarios
    _add_forward_dcf(dcf_res, wacc, ccy, lines)
    lines.append("")

    _add_sector_kpis(quant, kpis, lines)
    _add_position(snapshot, port_context, ccy, lines)
    _add_thesis(snapshot, falsifiers, thesis_delta, action_stance, lines)
    _add_narrative(latest, sent_ctx, lines)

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


def _record_figures(item: Dict[str, Any]) -> Fields:
    """The figures of one kept report; empty when the file does not have the shape of a report."""
    try:
        return fields_of(complete_signals(MicroQuantOutput.model_validate(item)))
    except ValidationError:
        return fields_of(None)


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
        quant = _record_figures(item)
        sent = item.get("sentiment_context") or {}
        read_the_news = has_sentiment(sent)
        scorecard = quant.section("deterministic_scorecard")
        rev_dcf = quant.section("reverse_dcf_result")
        fwd_base = quant.section("dcf_result").get("scenarios", {}).get("base") or {}
        sentiment = (sent.get("market_sentiment") if read_the_news else None) or "N/A"
        eval_at = str(quant.get("evaluated_at", "N/A"))[:16]

        rec_lines = [
            f"## Record {idx}: {item.get('analysis_date', 'N/A')} ({eval_at})",
            f"- **Narrative Status:** `{item.get('narrative_status') or 'unspecified'}`",
            f"- **Stance:** `{scorecard.get('action_stance', 'N/A')}` | **Sentiment:** `{sentiment}` | "
            f"**Price at Analysis:** `{_fmt_num(quant.get('raw_analysis_price'), prefix=ccy)}`",
            f"- **Conviction:** `{scorecard.get('core_conviction_score', 'N/A')} / 10` | **Composite Score:** `{quant.get('composite_score', 'N/A')} / 100`",
            f"- **Valuation Targets:** Intrinsic Today `{_fmt_num(rev_dcf.get('intrinsic_value_today'), prefix=ccy)}` | "
            f"12M Reverse Target `{_fmt_num(rev_dcf.get('target_price_12m'), prefix=ccy)}` (`{_fmt_num(rev_dcf.get('upside_12m_pct'), suffix='%')}`) | "
            f"MoS Entry `{_fmt_num(rev_dcf.get('mos_entry_price_today'), prefix=ccy)}` | "
            f"Forward DCF Base `{_fmt_num(fwd_base.get('target_price'), prefix=ccy)}` (`{_fmt_num(fwd_base.get('upside_pct'), suffix='%')}`)",
            f"- **F-Score:** `{f_score_text(quant.section('piotroski_breakdown'))}` | **ROIC:** `{quant.get('roic_pct', 'N/A')}%` | "
            f"**Revenue Growth YoY:** `{quant.get('revenue_growth_yoy_pct', 'N/A')}%`",
        ]
        if not quant:
            rec_lines.append("- **Figures:** this version is damaged or older than the present shape, so only its text is shown")
        if read_the_news and sent.get("key_themes"):
            rec_lines.append(f"- **Key Themes:** {', '.join(str(theme) for theme in sent['key_themes'])}")
        rec_lines.extend([
            f"- **Base Case Summary:** {item.get('base_case_summary', 'N/A')}",
            str(item.get("narrative_analysis") or ""),
            "",
            "---",
            "",
        ])
        lines.extend(rec_lines)

    return "\n".join(lines)
