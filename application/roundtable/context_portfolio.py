"""Portfolio overview and holding guard text for the roundtable context."""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

from application.roundtable.context_format import (
    _clip,
    _first_non_none,
    _fmt_compact_money,
    _fmt_hhi,
    _fmt_num,
    _format_watchlist_entry_line,
    _safe_str_dec,
)
from core.portfolio.security_identity import bare_symbol, classify_asset_type, is_coop
from core.portfolio.stock_cap import DEFAULT_SINGLE_STOCK_CAP_PCT, StockCap
from core.roundtable.models import ContextAttachmentState, PortfolioHoldingGuardState


def _normalize_symbol_key(symbol: Optional[str]) -> str:
    return bare_symbol(str(symbol or ""))


def _deduplicate_pending_exceptions(
    raw_rows: Optional[Sequence[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Group sequential pending watchdog breaches by claim+metric+expected so duplicates don't bloat prompts."""
    if not raw_rows:
        return []
    grouped: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = {}
    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        status = str(row.get("status") or "PENDING").strip().upper()
        if status and status not in ("PENDING", "OPEN", "UNRESOLVED", "REVIEW_REQUIRED"):
            continue
        key = (
            str(row.get("claim_id") or "").strip(),
            str(row.get("exception_type") or "").strip().upper(),
            str(row.get("metric_name") or "").strip(),
            str(row.get("expected_value") or "").strip(),
        )
        grouped.setdefault(key, []).append(row)

    out: List[Dict[str, Any]] = []
    for items in grouped.values():
        items_sorted = sorted(
            items,
            key=lambda x: str(x.get("detected_at_utc") or ""),
            reverse=True,
        )
        latest = dict(items_sorted[0])
        latest["repeat_count"] = len(items_sorted)
        out.append(latest)
    out.sort(key=lambda x: str(x.get("detected_at_utc") or ""), reverse=True)
    return out


def _weigh_holdings(
    portfolio_state: Dict[str, Any], holdings: List[Any], nav_dec: Decimal,
) -> Tuple[List[Tuple[Decimal, Dict[str, Any]]], List[Tuple[str, Decimal]], StockCap, List[Tuple[str, Decimal]], Dict[str, Decimal], Decimal]:
    weighted_items: List[Tuple[Decimal, Dict[str, Any]]] = []
    non_cash_weights: List[Tuple[str, Decimal]] = []
    stock_cap = StockCap(
        Decimal(str(portfolio_state.get("single_stock_cap_pct") or DEFAULT_SINGLE_STOCK_CAP_PCT)),
        bool(portfolio_state.get("single_stock_cap_is_investors_own")),
    )
    over_own_cap: List[Tuple[str, Decimal]] = []
    bucket_actual_weights: Dict[str, Decimal] = {}
    unassigned_weight = Decimal("0")

    for h in holdings:
        sym = str(h.get("symbol") or "").strip()
        if not sym:
            continue
        asset_type = str(h.get("asset_type") or "").strip()
        w_dec: Optional[Decimal] = None
        if h.get("current_weight_pct") is not None:
            try:
                w_dec = Decimal(str(h.get("current_weight_pct")))
            except Exception:
                w_dec = None
        if w_dec is None and nav_dec > 0 and h.get("market_value_thb") is not None:
            try:
                w_dec = (Decimal(str(h.get("market_value_thb"))) / nav_dec) * Decimal("100")
            except Exception:
                w_dec = None
        w_val = w_dec if w_dec is not None else Decimal("0")
        weighted_items.append((w_val, h))
        is_cash = asset_type.lower() == "cash" or sym.upper() in {"CASH_THB", "CASH_USD", "CASH"}
        if not is_cash and not is_coop(asset_type) and w_val > 0:  # neither can be too large a bet on one asset
            non_cash_weights.append((sym, w_val))
            asset_class = classify_asset_type(sym, asset_type_raw=asset_type, name=h.get("company_name"))
            limit = stock_cap.for_asset(asset_class)
            if limit.is_investors_own and w_val > limit.pct:
                over_own_cap.append((sym, w_val))
        b_id = str(h.get("bucket_id") or "").strip()
        if b_id:
            bucket_actual_weights[b_id] = bucket_actual_weights.get(b_id, Decimal("0")) + w_val
        elif not is_cash:
            unassigned_weight += w_val
    return weighted_items, non_cash_weights, stock_cap, over_own_cap, bucket_actual_weights, unassigned_weight


def _add_holdings(lines: List[str], weighted_items: List[Tuple[Decimal, Dict[str, Any]]]) -> None:
    weighted_items.sort(key=lambda x: x[0], reverse=True)
    max_detailed_holdings = 25
    if weighted_items:
        lines.append("- Top Holdings (เรียงตามน้ำหนักพอร์ต) [Sym|Type/Ccy|Wt%|MV_THB|PnL%|Bucket]:")
        for w_val, h in weighted_items[:max_detailed_holdings]:
            sym = str(h.get("symbol") or "")
            at = str(h.get("asset_type") or "Asset")
            ccy = str(h.get("currency") or "")
            pnl_s = _safe_str_dec(
                h.get("unrealized_pnl_pct")
                if h.get("unrealized_pnl_pct") is not None
                else h.get("unrealized_pnl_percent"),
                "0.01",
            )
            b_id = str(h.get("bucket_id") or "unassigned")
            w_str = str(w_val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            mv_s = _safe_str_dec(h.get("market_value_thb"), "0")
            meta_parts = [p for p in (at, ccy) if p]
            type_ccy = "/".join(meta_parts) if meta_parts else "-"
            mv_cell = mv_s if mv_s else "-"
            pnl_cell = f"{pnl_s}%" if pnl_s is not None else "-"
            lines.append(f"  {sym}|{type_ccy}|{w_str}%|{mv_cell}|{pnl_cell}|{b_id}")
        if len(weighted_items) > max_detailed_holdings:
            rest_items = [
                (w, h)
                for w, h in weighted_items[max_detailed_holdings:]
                if h.get("symbol") and not (w == 0 and str(h.get("asset_type") or "").lower() == "cash")
            ]
            if rest_items:
                rest_w_sum = sum((w for w, _ in rest_items), Decimal("0")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                rest_str = ", ".join(
                    f"{str(h.get('symbol') or '')} {w.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}%"
                    for w, h in rest_items[:15]
                )
                if len(rest_items) > 15:
                    rest_str += f", +{len(rest_items) - 15} more"
                lines.append(f"  * Other Holdings (#{max_detailed_holdings + 1}-{max_detailed_holdings + len(rest_items)}, รวม {rest_w_sum}%): {rest_str}")


def _add_concentration(
    portfolio_state: Dict[str, Any], lines: List[str], non_cash_weights: List[Tuple[str, Decimal]],
    stock_cap: StockCap, over_own_cap: List[Tuple[str, Decimal]],
) -> None:
    # Deterministic concentration metrics
    non_cash_weights.sort(key=lambda x: x[1], reverse=True)
    if non_cash_weights:
        top1_sym, top1_w = non_cash_weights[0]
        top3_w = sum((w for _, w in non_cash_weights[:3]), Decimal("0"))
        hhi = sum(((w / Decimal("100")) ** 2 for _, w in non_cash_weights), Decimal("0")) * Decimal("10000")
        c_warnings: List[str] = []
        over_own_cap.sort(key=lambda x: x[1], reverse=True)
        for sym, w in over_own_cap:
            c_warnings.append(f"{sym} น้ำหนักเดี่ยว {w.quantize(Decimal('0.01'))}% (>{float(stock_cap.pct):g}% ตามหลักลงทุนของผู้ใช้)")
        if top1_w > Decimal("15") and top1_sym not in {sym for sym, _ in over_own_cap}:
            c_warnings.append(f"{top1_sym} น้ำหนักเดี่ยว {top1_w.quantize(Decimal('0.01'))}% (>15%)")
        if top3_w > Decimal("50"):
            c_warnings.append(f"Top-3 รวม {top3_w.quantize(Decimal('0.01'))}% (>50%)")
        warn_str = f" | Alert: {', '.join(c_warnings)}" if c_warnings else " | กระจายความเสี่ยงปกติ"
        lines.append(
            f"- Concentration Risk: Top-1 = {top1_sym} ({top1_w.quantize(Decimal('0.01'))}%), "
            f"Top-3 = {top3_w.quantize(Decimal('0.01'))}%, HHI ≈ {hhi.quantize(Decimal('1'))}{warn_str}"
        )
    if portfolio_state.get("single_stock_cap_pct") is not None:
        source = "หลักลงทุนของผู้ใช้" if stock_cap.is_investors_own else "ค่าเริ่มต้นของระบบ"
        lines.append(f"- เพดานหุ้นเดี่ยว: ไม่เกิน {float(stock_cap.pct):g}% ({source}; ไม่ใช้กับกองทุนและ ETF)")


def _add_buckets(
    portfolio_state: Dict[str, Any], bucket_policy: Optional[Dict[str, Any]], lines: List[str],
    bucket_actual_weights: Dict[str, Decimal], unassigned_weight: Decimal,
) -> None:
    # Bucket Target vs Actual & Room
    effective_policy = bucket_policy or portfolio_state.get("allocation_targets") or []
    if effective_policy:
        lines.append("- สัดส่วนถังเงิน (Bucket Actual vs Target):")
        for bp in effective_policy:
            b_id = str(bp.get("id") or bp.get("bucket_id") or "")
            b_name = str(bp.get("name") or b_id)
            t_raw = bp.get("target_pct") if bp.get("target_pct") is not None else bp.get("target_percent")
            t_dec = Decimal(str(t_raw or 0))
            actual_dec = bucket_actual_weights.get(b_id, Decimal("0"))
            diff_dec = actual_dec - t_dec
            status_lbl = (
                f"เต็ม/เกินเป้า +{diff_dec.quantize(Decimal('0.01'))}%"
                if diff_dec > Decimal("1.0")
                else f"เหลือ Room เติม {(-diff_dec).quantize(Decimal('0.01'))}%"
                if diff_dec < Decimal("-1.0")
                else "สมดุลตามเป้า"
            )
            lines.append(
                f"  * {b_name} [{b_id}]: จริง {actual_dec.quantize(Decimal('0.01'))}% vs เป้า {t_dec.quantize(Decimal('0.01'))}% ({status_lbl})"
            )
        if unassigned_weight > Decimal("0"):
            lines.append(f"  * สินทรัพย์ยังไม่ระบุ Bucket: {unassigned_weight.quantize(Decimal('0.01'))}%")


def _add_look_through(portfolio_state: Dict[str, Any], lines: List[str]) -> None:
    # Offline cached Look-Through overlap (if available from Finnomena cache / static catalog)
    lt = portfolio_state.get("look_through_summary")
    if isinstance(lt, dict):
        overlaps = lt.get("top_overlapped_stocks") or []
        hidden_warns = lt.get("hidden_concentration_warnings") or []
        crowded_secs = lt.get("crowded_sectors") or []
        if overlaps or hidden_warns or crowded_secs:
            lines.append("- Fund Look-Through (ข้อมูลซ้อนทับจากกองทุนในพอร์ต):")
            if overlaps:
                ov_parts: List[str] = []
                for o in overlaps[:12]:
                    if not o.get("ticker"):
                        continue
                    flags = []
                    if o.get("is_cap_breached"):
                        flags.append("CAP_BREACH")
                    if o.get("is_hidden_concentration"):
                        flags.append("HIDDEN_CONC")
                    ftag = f"[{','.join(flags)}]" if flags else ""
                    ov_parts.append(
                        f"{o.get('ticker')}={_fmt_num(o.get('total_weight_pct'), '%')}{ftag}"
                        f"(ตรง {_fmt_num(o.get('direct_weight_pct'), '%')}+ผ่านกองทุน {_fmt_num(o.get('indirect_weight_pct'), '%')})"
                    )
                if ov_parts:
                    lines.append(f"  * Top Look-Through Stocks: {', '.join(ov_parts)}")
            if crowded_secs:
                cs = ", ".join(f"{s.get('sector_name')} {_fmt_num(s.get('weight_pct'), '%')}" for s in crowded_secs[:8])
                lines.append(f"  * Crowded Sectors: {cs}")
            for hw in hidden_warns[:6]:
                lines.append(f"  * Warning: {hw}")


def _add_goals(portfolio_state: Dict[str, Any], lines: List[str]) -> None:
    # Portfolio Financial Goals Progress (computed deterministically by Goals service)
    goals = [g for g in (portfolio_state.get("goals_progress") or []) if isinstance(g, dict)]
    if goals:
        prio_rank = {"needs": 0, "wants": 1, "wishes": 2}
        goals.sort(
            key=lambda g: (
                prio_rank.get(str(g.get("priority_tier") or "wants").lower(), 1),
                int(g.get("deadline_days_left")) if g.get("deadline_days_left") is not None else 999999,
            )
        )
        lines.append("- เป้าหมายการเงินของพอร์ต (Portfolio Goals Progress):")
        for g in goals[:10]:
            cur_s = _fmt_compact_money(g.get("current_amount_thb"), suffix=" THB")
            tgt_s = _fmt_compact_money(g.get("target_amount_thb"), suffix=" THB")
            pct_s = _fmt_num(g.get("progress_pct"), "%")
            prio = str(g.get("priority_tier") or "wants")
            gtype = str(g.get("goal_type") or "goal")
            dl_s = str(g.get("deadline") or "N/A")
            sav_part = (
                f" | ออม/เดือน: {_fmt_compact_money(g.get('monthly_savings_thb'), suffix=' THB')}"
                if g.get("monthly_savings_thb") not in (None, 0, 0.0)
                else ""
            )
            req_part = (
                f" | Req CAGR: {_fmt_num(g.get('required_return_pct'), '%')}"
                if g.get("required_return_pct") is not None
                else ""
            )
            flex_raw = str(g.get("flexibility") or "").strip()
            flex_part = f" | Flex: {flex_raw}" if flex_raw and flex_raw.lower() != "none" else ""
            ten_s = str(g.get("tension_level") or "N/A")
            lines.append(
                f"  * {g.get('name', 'Goal')} [{gtype} | {prio}]: {cur_s} / {tgt_s} ({pct_s}) | "
                f"Deadline: {dl_s}{sav_part}{req_part}{flex_part} | Tension: {ten_s}"
            )
            levers = g.get("adjustment_levers")
            if isinstance(levers, dict) and levers and ten_s not in ("BALANCED", "INSUFFICIENT_DATA"):
                lever_parts: List[str] = []
                if levers.get("save_more_monthly_thb") is not None:
                    tot_m = (
                        f" (รวม {_fmt_compact_money(levers.get('total_monthly_savings_needed_thb'), suffix=' THB/ด.')})"
                        if levers.get("total_monthly_savings_needed_thb") is not None
                        else ""
                    )
                    lever_parts.append(
                        f"ออมเพิ่ม +{_fmt_compact_money(levers.get('save_more_monthly_thb'), suffix=' THB/ด.')}{tot_m}"
                    )
                if levers.get("extend_timeline_months") is not None:
                    tot_mo = (
                        f" (รวม {levers.get('total_months_needed')} ด.)"
                        if levers.get("total_months_needed") is not None
                        else ""
                    )
                    lever_parts.append(f"ยืดเวลา +{levers.get('extend_timeline_months')} เดือน{tot_mo}")
                if levers.get("downsized_target_thb") is not None:
                    lever_parts.append(
                        f"ลดเป้าเหลือ {_fmt_compact_money(levers.get('downsized_target_thb'), suffix=' THB')}"
                    )
                if lever_parts:
                    lines.append(f"    -> Goal Adjustment Levers: {' | '.join(lever_parts)}")


def _add_watchlist(portfolio_state: Dict[str, Any], session_tickers: Sequence[str], lines: List[str]) -> None:
    # Watchlist items (session tickers prioritized first, then items with target_price)
    wl_items = [w for w in (portfolio_state.get("watchlist_items") or []) if isinstance(w, dict) and w.get("symbol")]
    if wl_items:
        sess_keys = {_normalize_symbol_key(t) for t in session_tickers if t}
        wl_items.sort(
            key=lambda w: (
                0 if _normalize_symbol_key(w.get("symbol")) in sess_keys else 1,
                0 if w.get("target_price") is not None else 1,
                str(w.get("symbol") or "").upper(),
            )
        )
        lines.append("- รายการติดตามใน Watchlist (Portfolio Watchlist):")
        for wl in wl_items[:15]:
            sym = str(wl.get("symbol") or "").upper()
            atype = str(wl.get("asset_type") or "Stock")
            lines.append(f"  * {sym} ({atype}): {_format_watchlist_entry_line(wl, notes_clip=240)}")


def _add_advice(session_tickers: Sequence[str], advisory_summary: Dict[str, Any], lines: List[str]) -> None:
    rr = advisory_summary.get("risk_radar") if isinstance(advisory_summary.get("risk_radar"), dict) else {}
    if rr:
        lines.append(
            f"- Portfolio Risk Radar (Mode={advisory_summary.get('data_mode', 'N/A')}): "
            f"Beta={_fmt_num(rr.get('weighted_beta'))} | Vol={_fmt_num(rr.get('total_portfolio_volatility_pct'), '%')} | "
            f"EffHoldings={_fmt_num(rr.get('effective_holdings_count'))} (HHI={_fmt_hhi(rr.get('hhi'))}, Risk={rr.get('concentration_risk_level', 'N/A')}) | "
            f"BucketActiveShare={_fmt_num(rr.get('bucket_active_share_pct'), '%')} | Drawdown={_fmt_num(rr.get('drawdown_pct'), '%')} "
            f"(Posture={rr.get('drawdown_posture_tier', 'N/A')}) | UnassignedNAV={_fmt_num(rr.get('unassigned_holdings_nav_pct'), '%')}"
        )
    cp = advisory_summary.get("cash_plan") if isinstance(advisory_summary.get("cash_plan"), dict) else {}
    if cp:
        lines.append(
            f"- Dual-Currency Cash Plan (FX USD/THB={_fmt_num(cp.get('usd_thb_fx_rate'))}): "
            f"Available=[{_fmt_compact_money(cp.get('cash_thb_available'), suffix=' THB')}, ${_fmt_num(cp.get('cash_usd_available'))} USD] | "
            f"ImmediateDeploy=[{_fmt_compact_money(cp.get('immediate_deploy_thb'), suffix=' THB')}, ${_fmt_num(cp.get('immediate_deploy_usd'))} USD] | "
            f"ConditionalLimit=[{_fmt_compact_money(cp.get('conditional_limit_order_thb'), suffix=' THB')}, ${_fmt_num(cp.get('conditional_limit_order_usd'))} USD] | "
            f"FXConversionNeeded={_fmt_compact_money(cp.get('fx_conversion_needed_thb'), suffix=' THB')}"
        )
    hadvs = [h for h in (advisory_summary.get("holdings_advisory") or []) if isinstance(h, dict) and h.get("symbol")]
    if hadvs:
        sess_keys = {_normalize_symbol_key(t) for t in session_tickers if t}
        hadvs.sort(
            key=lambda h: (
                0 if _normalize_symbol_key(h.get("symbol")) in sess_keys else 1,
                0 if str(h.get("action_code") or "").upper() not in ("", "HOLD", "BALANCED", "NO_ACTION") else 1,
                -(float(h.get("current_weight_pct") or 0.0)),
            )
        )
        lines.append("- Holdings Advisory Signals (แผนจัดสรรเชิงปริมาณรายตัว) [Sym|Action|Track|Wt%|Tgt%|Drift%|Extra]:")
        for h in hadvs[:30]:
            exec_tag = "IMMEDIATE" if h.get("is_immediate_execution") else str(h.get("evaluation_track") or "TRACK")
            extras: List[str] = []
            if h.get("live_upside_12m_pct") is not None:
                extras.append(f"Upside12M={_fmt_num(h.get('live_upside_12m_pct'), '%')}")
            if h.get("risk_contribution_pct") is not None:
                extras.append(f"RiskC={_fmt_num(h.get('risk_contribution_pct'), '%')}")
            if h.get("macro_alignment"):
                extras.append(f"Macro={h.get('macro_alignment')}")
            if h.get("sector_quadrant"):
                extras.append(f"Quad={h.get('sector_quadrant')}")
            extra_col = ", ".join(extras) if extras else "-"
            lines.append(
                f"  {h.get('symbol')}|{h.get('action_code', 'HOLD')}|{exec_tag}|"
                f"{_fmt_num(h.get('current_weight_pct'), '%')}|{_fmt_num(h.get('target_weight_pct'), '%')}|"
                f"{_fmt_num(h.get('weight_drift_pct'), '%')}|{extra_col}"
            )
        if len(hadvs) > 30:
            extra_h = ", ".join(
                f"{h.get('symbol')}={h.get('action_code', 'HOLD')}({_fmt_num(h.get('current_weight_pct'), '%')})"
                for h in hadvs[30:]
            )
            lines.append(f"  * Other Holdings Advisory (+{len(hadvs) - 30}): {extra_h}")
    warns = [w for w in (advisory_summary.get("anomaly_warnings") or []) if isinstance(w, dict)]
    if warns:
        lines.append("- Portfolio Advisory Anomaly Warnings:")
        for w in warns[:8]:
            t_tag = f" ({w.get('ticker')})" if w.get("ticker") else ""
            lines.append(
                f"  * [{w.get('severity', 'WARN')}] {w.get('guardrail_code', 'GUARD')}{t_tag}: {_clip(w.get('message'), 220)}"
            )


def _build_portfolio_overview_lines(
    *,
    portfolio_state: Dict[str, Any],
    nav_thb: str,
    cash_pct: Optional[str],
    bucket_policy: Optional[List[Dict[str, Any]]] = None,
    session_tickers: Sequence[str] = (),
    advisory_summary: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Deterministically build curated portfolio overview, concentration & bucket room lines."""
    holdings = list(portfolio_state.get("holdings") or [])
    nav_dec = Decimal(nav_thb) if _safe_str_dec(nav_thb) else Decimal("0")
    cash_thb_s = _safe_str_dec(portfolio_state.get("cash_thb"), "0.01")
    cash_thb_only_s = _safe_str_dec(portfolio_state.get("cash_thb_only"), "0.01")
    cash_usd_val_s = _safe_str_dec(portfolio_state.get("cash_usd_val_thb"), "0.01")
    fx_s = _safe_str_dec(portfolio_state.get("fx_usd_thb"), "0.01")
    tot_cost_s = _safe_str_dec(portfolio_state.get("total_cost_basis_thb"), "0.01")
    tot_unreal_s = _safe_str_dec(portfolio_state.get("total_unrealized_profit_thb"), "0.01")

    lines: List[str] = ["[PORTFOLIO OVERVIEW & ALLOCATION DETAIL]"]
    cash_desc = f"{cash_pct or 'N/A'}%"
    if cash_thb_s:
        cash_desc = f"{cash_thb_s} THB ({cash_pct or 'N/A'}%)"
        if cash_thb_only_s and cash_usd_val_s and Decimal(cash_usd_val_s) > 0:
            cash_desc += f" [THB {cash_thb_only_s} + USD eq {cash_usd_val_s} THB]"
    fx_part = f" | FX USD/THB: {fx_s}" if fx_s else ""
    cost_part = f" | ต้นทุนรวม: {tot_cost_s} THB" if tot_cost_s else ""
    pnl_part = f" | Total Unrealized P&L: {tot_unreal_s} THB" if tot_unreal_s else ""
    lines.append(f"- NAV รวม: {nav_thb} THB | เงินสด: {cash_desc}{fx_part}{cost_part}{pnl_part} | จำนวนรายการถือครอง: {len(holdings)}")

    # Compute normalized holding weights with Decimal
    weighted_items, non_cash_weights, stock_cap, over_own_cap, bucket_actual_weights, unassigned_weight = _weigh_holdings(
        portfolio_state, holdings, nav_dec,
    )
    _add_holdings(lines, weighted_items)
    _add_concentration(portfolio_state, lines, non_cash_weights, stock_cap, over_own_cap)
    _add_buckets(portfolio_state, bucket_policy, lines, bucket_actual_weights, unassigned_weight)
    _add_look_through(portfolio_state, lines)
    _add_goals(portfolio_state, lines)
    _add_watchlist(portfolio_state, session_tickers, lines)

    # Tier 1 Deterministic Portfolio Advisory (Risk Radar, Cash Plan, Holdings Advisory, Anomaly Warnings)
    if isinstance(advisory_summary, dict) and advisory_summary:
        _add_advice(session_tickers, advisory_summary, lines)

    return lines


def _build_portfolio_guard(
    *,
    is_attached: bool,
    primary_ticker: Optional[str],
    portfolio_state: Optional[Dict[str, Any]],
    bucket_policy: Optional[List[Dict[str, Any]]] = None,
    session_tickers: Sequence[str] = (),
    advisory_summary: Optional[Dict[str, Any]] = None,
) -> PortfolioHoldingGuardState:
    if not is_attached:
        return PortfolioHoldingGuardState(
            attachment_state=ContextAttachmentState.NOT_ATTACHED_DO_NOT_ASSUME,
            portfolio_attached=False,
            is_held=False,
            state_hash="not_attached",
            summary_text=(
                "[PORTFOLIO_STATE: NOT_ATTACHED_DO_NOT_ASSUME] "
                "ผู้ใช้ไม่ได้แนบการ์ด @Portfolio เข้าห้องประชุม ห้ามสมมติว่าผู้ใช้ถือหุ้นนี้อยู่ "
                "ห้ามเดาจำนวนหุ้น ต้นทุนเฉลี่ย หรือน้ำหนักในพอร์ต"
            ),
        )

    if not portfolio_state:
        return PortfolioHoldingGuardState(
            attachment_state=ContextAttachmentState.ATTACHED_EMPTY,
            portfolio_attached=True,
            is_held=False,
            state_hash="attached_empty",
            summary_text=(
                "[PORTFOLIO_STATE: ATTACHED_EMPTY] "
                "แนบการ์ด @Portfolio แล้ว แต่ยังไม่มีข้อมูล Snapshot พอร์ตในระบบ"
            ),
        )

    holdings = portfolio_state.get("holdings") or []
    watchlist_items = [w for w in (portfolio_state.get("watchlist_items") or []) if isinstance(w, dict)]
    goals_progress = [g for g in (portfolio_state.get("goals_progress") or []) if isinstance(g, dict)]
    nav_thb = _safe_str_dec(portfolio_state.get("total_value_thb"), "0.01") or "0.00"
    cash_pct = _safe_str_dec(portfolio_state.get("cash_pct"), "0.01")
    state_hash = str(portfolio_state.get("state_hash") or "")
    if not state_hash:
        sig_payload: Dict[str, Any] = {
            "nav": nav_thb,
            "cash_pct": cash_pct,
            "h": [
                (
                    str(h.get("symbol", "")),
                    str(h.get("units", 0)),
                    str(h.get("market_value_thb", 0)),
                    str(h.get("bucket_id", "")),
                )
                for h in holdings
            ],
            "bp": [
                (str(b.get("id") or b.get("bucket_id") or ""), str(b.get("target_pct") or b.get("target_percent") or ""))
                for b in (bucket_policy or [])
            ],
            "wl": [
                (
                    str(w.get("symbol", "")).upper(),
                    str(w.get("target_price", "")),
                    str(w.get("target_currency", "")),
                    str(w.get("target_price_basis", "")),
                    str(w.get("suggested_bucket_id", "")),
                )
                for w in watchlist_items
            ],
            "goals": [
                (
                    str(g.get("name", "")),
                    str(g.get("target_amount_thb", "")),
                    str(g.get("progress_pct", "")),
                    str(g.get("deadline", "")),
                    str(g.get("tension_level", "")),
                )
                for g in goals_progress
            ],
        }
        if isinstance(advisory_summary, dict) and advisory_summary:
            rr_sig = advisory_summary.get("risk_radar") or {}
            cp_sig = advisory_summary.get("cash_plan") or {}
            sig_payload["advisory"] = {
                "mode": advisory_summary.get("data_mode"),
                "posture": rr_sig.get("drawdown_posture_tier"),
                "deploy_thb": cp_sig.get("immediate_deploy_thb"),
                "deploy_usd": cp_sig.get("immediate_deploy_usd"),
                "n_warns": len(advisory_summary.get("anomaly_warnings") or []),
            }
        raw_sig = json.dumps(sig_payload, sort_keys=True)
        state_hash = hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()[:16]

    matched_holding: Optional[Dict[str, Any]] = None
    matched_wl: Optional[Dict[str, Any]] = None
    if primary_ticker:
        target_clean = _normalize_symbol_key(primary_ticker)
        for h in holdings:
            h_sym = str(h.get("symbol", "")).strip().upper()
            if h_sym == primary_ticker.strip().upper() or _normalize_symbol_key(h_sym) == target_clean:
                matched_holding = h
                break
        for w in watchlist_items:
            w_sym = str(w.get("symbol", "")).strip().upper()
            if w_sym == primary_ticker.strip().upper() or _normalize_symbol_key(w_sym) == target_clean:
                matched_wl = w
                break

    overview_lines = _build_portfolio_overview_lines(
        portfolio_state=portfolio_state,
        nav_thb=nav_thb,
        cash_pct=cash_pct,
        bucket_policy=bucket_policy,
        session_tickers=session_tickers or ((primary_ticker,) if primary_ticker else ()),
        advisory_summary=advisory_summary,
    )
    overview_block = "\n" + "\n".join(overview_lines)

    held_units = 0.0
    if matched_holding:
        try:
            held_units = float(matched_holding.get("units") or 0)
        except (TypeError, ValueError):
            held_units = 0.0

    if matched_holding and held_units > 0:
        units_s = _safe_str_dec(matched_holding.get("units"), "0.0001") or "0"
        avg_cost_val = _first_non_none(
            matched_holding.get("avg_cost"),
            matched_holding.get("avg_cost_usd"),
            matched_holding.get("avg_cost_thb"),
        )
        avg_cost_s = _safe_str_dec(avg_cost_val, "0.01")
        pnl_s = _safe_str_dec(
            matched_holding.get("unrealized_pnl_pct")
            if matched_holding.get("unrealized_pnl_pct") is not None
            else matched_holding.get("unrealized_pnl_percent"),
            "0.01",
        )
        mkt_val_thb = _safe_str_dec(matched_holding.get("market_value_thb"), "0.01")
        weight_s = _safe_str_dec(matched_holding.get("current_weight_pct"), "0.01")
        if weight_s is None and mkt_val_thb and Decimal(nav_thb) > Decimal("0"):
            weight_dec = (Decimal(mkt_val_thb) / Decimal(nav_thb)) * Decimal("100")
            weight_s = str(weight_dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        bucket_id = matched_holding.get("bucket_id")

        summary = (
            f"[PORTFOLIO_STATE: ATTACHED_HELD] พอร์ต NAV รวม {nav_thb} THB "
            f"(Cash {cash_pct or 'N/A'}%) | ถือหุ้น {primary_ticker} อยู่จริง {units_s} หน่วย, "
            f"ต้นทุนเฉลี่ย {avg_cost_s or 'N/A'}, น้ำหนัก {weight_s or 'N/A'}% ของพอร์ต, "
            f"Unrealized P&L {pnl_s or 'N/A'}%, ถังเงิน {bucket_id or 'ยังไม่ระบุ'}"
            + overview_block
        )
        return PortfolioHoldingGuardState(
            attachment_state=ContextAttachmentState.ATTACHED_HELD,
            portfolio_attached=True,
            is_held=True,
            units=units_s,
            avg_cost=avg_cost_s,
            current_weight_pct=weight_s,
            unrealized_pnl_pct=pnl_s,
            bucket_id=str(bucket_id) if bucket_id else None,
            portfolio_total_nav_thb=nav_thb,
            portfolio_cash_pct=cash_pct,
            state_hash=state_hash,
            summary_text=summary,
        )

    top_symbols = ", ".join(str(h.get("symbol", "")) for h in holdings[:8] if h.get("symbol"))
    wl_note = f" | กำลังติดตามใน Watchlist ({_format_watchlist_entry_line(matched_wl)})" if matched_wl else ""
    flat_note = (
        f"ปัจจุบันยังไม่ได้ถือหุ้น {primary_ticker} ในพอร์ต (Flat Position){wl_note}"
        if primary_ticker
        else f"ถือครองสินทรัพย์ทั้งหมด {len(holdings)} รายการ ({top_symbols or 'ไม่มีสินทรัพย์'})"
    )
    summary = (
        f"[PORTFOLIO_STATE: ATTACHED_FLAT_BOOK] พอร์ต NAV รวม {nav_thb} THB "
        f"(Cash {cash_pct or 'N/A'}%) | {flat_note}"
        + overview_block
    )
    return PortfolioHoldingGuardState(
        attachment_state=ContextAttachmentState.ATTACHED_FLAT_BOOK,
        portfolio_attached=True,
        is_held=False,
        portfolio_total_nav_thb=nav_thb,
        portfolio_cash_pct=cash_pct,
        state_hash=state_hash,
        summary_text=summary,
    )
