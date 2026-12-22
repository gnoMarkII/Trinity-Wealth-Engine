"""Macro facts, warnings and the @Macro brief for the roundtable context."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from application.roundtable.context_format import (
    _clip,
    _fmt_compact_money,
    _fmt_num,
)
from core.financial_parsers import extract_valuation_decimal
from core.macro.constants import (
    CREDIT_SPREAD_DANGER_THRESHOLD_DEC,
    CREDIT_SPREAD_WIDENING_3M_BPS_DEC,
)
from core.macro.sanitizers import (
    resolve_verified_us_th_policy_spread_bps,
    sanitize_policy_spread_copy,
)
from schemas.warning_registry import CREDIT_SPREAD_WARNING, WarningMessage


def _compute_macro_drift_warning(
    scorecard: Dict[str, Any],
    live_macro_dash: Optional[Dict[str, Any]],
    holding_advisory: Optional[Dict[str, Any]] = None,
    *,
    portfolio_attached: bool = False,
) -> Optional[str]:
    """Detect regime drift between Sidecar analysis timestamp and live @Macro / advisory context."""
    sc_regime = str((scorecard or {}).get("macro_regime") or "").strip()
    sc_status = str((scorecard or {}).get("macro_alignment_status") or "").strip()
    live_regime = (
        str(live_macro_dash.get("overall_regime") or live_macro_dash.get("regime") or "").strip()
        if isinstance(live_macro_dash, dict)
        else ""
    )

    notes: List[str] = []
    if live_regime and sc_regime and sc_regime.lower() != live_regime.lower():
        notes.append(
            f"Sidecar อ้าง Regime='{sc_regime}' ({sc_status or 'N/A'}) "
            f"ซึ่งคลาดเคลื่อนจาก Live @Macro ปัจจุบัน='{live_regime}'"
        )
    if portfolio_attached and isinstance(holding_advisory, dict):
        h_align = str(holding_advisory.get("macro_alignment") or "").strip()
        h_quad = str(holding_advisory.get("sector_quadrant") or "").strip()
        if h_align and sc_status and h_align.lower() != sc_status.lower():
            notes.append(f"Live Advisory MacroAlign='{h_align}' (Sidecar='{sc_status}')")
        elif (h_align or h_quad) and not sc_regime and live_regime:
            notes.append(f"Live MacroFit={h_align or 'N/A'}, SectorQuadrant={h_quad or 'N/A'}")
    if not notes:
        return None
    return "[MACRO_ALIGNMENT_DRIFT_WARNING]: " + " | ".join(notes) + " — กรุณาประเมินผลกระทบต่อสมมติฐานในภาวะปัจจุบันใหม่"


def _parse_dec_value(raw: Any) -> Optional[Decimal]:
    """Parse finite Decimal from numeric or formatted string values without raising."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, Decimal):
        return raw if raw.is_finite() else None
    if isinstance(raw, (int, float)):
        try:
            d = Decimal(str(raw))
            return d if d.is_finite() else None
        except (InvalidOperation, ValueError):
            return None
    txt = str(raw).strip()
    if not txt:
        return None
    parsed = extract_valuation_decimal(txt)
    if parsed is not None and parsed.is_finite():
        return parsed
    cleaned = txt.replace(",", "")
    m = re.search(r"[-+]?\d+(?:\.\d+)?", cleaned)
    if not m:
        return None
    try:
        d = Decimal(m.group(0))
        return d if d.is_finite() else None
    except (InvalidOperation, ValueError):
        return None


def _dec_to_clean_str(d: Optional[Decimal], *, places: str = "0.01", strip_trailing: bool = False) -> Optional[str]:
    if d is None or not d.is_finite():
        return None
    q = d.quantize(Decimal(places), rounding=ROUND_HALF_UP)
    if strip_trailing:
        s = format(q.normalize(), "f")
        return s if "." in s else f"{s}.0" if places != "1" else s
    return str(q)


def _fmt_signed_bps(val: Any) -> str:
    d = _parse_dec_value(val)
    if d is None:
        return "N/A"
    q = d.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    num_s = str(q.to_integral_value()) if q == q.to_integral_value() else str(q)
    sign = "+" if q > Decimal("0") else ""
    return f"{sign}{num_s} bps"


def _is_false_credit_spread_warning(registry: Any) -> bool:
    """Return True when the report's own valid HY Credit Spread (BAMLH0A0HYM2/OAS)
    is strictly within safe limits (<= 5.0% and 3M widening <= 100 bps), proving a
    legacy persisted CREDIT_SPREAD_WARNING was falsely triggered by the HYG ETF price bug.
    """
    if not isinstance(registry, dict) or not registry:
        return False

    exact_match: Optional[Dict[str, Any]] = None
    fallback_match: Optional[Dict[str, Any]] = None
    for key, item in registry.items():
        if not isinstance(item, dict) or item.get("is_valid") is False:
            continue
        oid = str(item.get("observable_id") or key or "").lower()
        indicator = str(item.get("indicator") or item.get("canonical_name") or "").lower()
        unit = str(item.get("unit") or "").strip().lower()
        if oid == "obs_hy_spread" or "bamlh0a0hym2" in oid or "hy_oas" in oid:
            exact_match = item
            break
        if unit in ("usd", "$", "ratio", "shares"):
            continue
        if any(tok in oid or tok in indicator for tok in ("etf", "(hyg)", "_hyg_", "hyg/", "/hyg", "ratio")):
            continue
        if "high yield" in indicator and ("spread" in indicator or "oas" in indicator):
            fallback_match = item

    hy_item = exact_match or fallback_match
    if not hy_item:
        return False

    meta = hy_item.get("metadata") if isinstance(hy_item.get("metadata"), dict) else {}
    val_dec = _parse_dec_value(meta.get("hy_spread_pct")) if meta.get("hy_spread_pct") is not None else None
    if val_dec is None:
        val_dec = _parse_dec_value(hy_item.get("value"))
    if val_dec is None:
        return False

    widening_dec = _parse_dec_value(meta.get("widening_3m_bps")) if meta.get("widening_3m_bps") is not None else Decimal("0")
    if widening_dec is None:
        widening_dec = Decimal("0")

    return (
        val_dec <= CREDIT_SPREAD_DANGER_THRESHOLD_DEC
        and widening_dec <= CREDIT_SPREAD_WIDENING_3M_BPS_DEC
    )


def _filter_macro_warnings(raw_warnings: Sequence[Any], registry: Any) -> List[str]:
    """Filter legacy false-positive CREDIT_SPREAD_WARNING entries while preserving genuine warnings."""
    if not raw_warnings:
        return []
    suppress_credit = _is_false_credit_spread_warning(registry)
    out: List[str] = []
    seen: Set[str] = set()
    for entry in raw_warnings:
        txt = str(entry or "").strip()
        if not txt or txt in seen:
            continue
        parsed = WarningMessage.from_str(txt)
        is_credit_warning = (
            (parsed is not None and parsed.id == CREDIT_SPREAD_WARNING)
            or txt == CREDIT_SPREAD_WARNING
            or txt.startswith(f"[{CREDIT_SPREAD_WARNING}]")
        )
        if suppress_credit and is_credit_warning:
            continue
        seen.add(txt)
        out.append(txt)
    return out


def _extract_macro_structured_country_data(
    dash: Optional[Dict[str, Any]],
    live_observables: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a strictly country-separated macro dictionary from AI snapshot + live observables.

    Guarantees:
    - Never mixes countries (e.g. Euro Area CPI never leaks into US CPI; US Debt never leaks into TH).
    - Never treats HYG ETF price ($ USD) as US High Yield Credit Spread (BAMLH0A0HYM2 %).
    - Respects `is_valid=False` on observable_registry entries and ignores non-dict registry noise.
    - Tracks which dashboard_indicators entries were already categorized so Key Macro Indicators
      only prints remaining unmapped indicators without duplication.
    """
    dash_d = dash if isinstance(dash, dict) else {}
    live_d = live_observables if isinstance(live_observables, dict) else {}
    live_us = live_d.get("us") if isinstance(live_d.get("us"), dict) else {}
    live_th = live_d.get("th") if isinstance(live_d.get("th"), dict) else {}
    live_global = live_d.get("global") if isinstance(live_d.get("global"), dict) else {}
    live_cb = live_d.get("central_banks") if isinstance(live_d.get("central_banks"), dict) else {}
    snap_date = str(dash_d.get("evaluated_at") or "").strip()[:10]

    # Collect valid dict entries from observable_registry (strictly ignore mock string noise)
    raw_reg = dash_d.get("observable_registry")
    valid_reg: Dict[str, Dict[str, Any]] = {}
    all_reg: Dict[str, Dict[str, Any]] = {}
    if isinstance(raw_reg, dict):
        for k, v in raw_reg.items():
            if not isinstance(v, dict):
                continue
            oid = str(v.get("observable_id") or k or "").strip().lower()
            if not oid:
                continue
            all_reg[oid] = v
            if v.get("is_valid") is not False:
                valid_reg[oid] = v

    # Index dashboard_indicators cleanly while recording indices consumed into country blocks
    indics = dash_d.get("dashboard_indicators") if isinstance(dash_d.get("dashboard_indicators"), list) else []
    consumed_indic_idx: Set[int] = set()

    def _find_reg_dec(
        *,
        exact_ids: Sequence[str] = (),
        substrings: Sequence[str] = (),
        exclude_substrings: Sequence[str] = (),
        exclude_units: Sequence[str] = (),
        allow_invalid: bool = False,
    ) -> Tuple[Optional[Decimal], Optional[Dict[str, Any]]]:
        pool = all_reg if allow_invalid else valid_reg
        for eid in exact_ids:
            e_low = eid.lower()
            if e_low in pool:
                item = pool[e_low]
                unit_l = str(item.get("unit") or "").strip().lower()
                if exclude_units and unit_l in exclude_units:
                    continue
                val = _parse_dec_value(item.get("value"))
                if val is not None:
                    return val, item
        for oid, item in pool.items():
            unit_l = str(item.get("unit") or "").strip().lower()
            if exclude_units and unit_l in exclude_units:
                continue
            if exclude_substrings and any(ex in oid for ex in exclude_substrings):
                continue
            if substrings and any(sub in oid for sub in substrings):
                val = _parse_dec_value(item.get("value"))
                if val is not None:
                    return val, item
        return None, None

    def _find_indic_dec(
        *,
        exact_ids: Sequence[str] = (),
        substrings: Sequence[str] = (),
        exclude_substrings: Sequence[str] = (),
        mark_consumed: bool = True,
    ) -> Optional[Decimal]:
        for idx, item in enumerate(indics):
            if not isinstance(item, dict):
                continue
            iid = str(item.get("indicator_id") or item.get("series_key") or item.get("observable_id") or "").strip().lower()
            lbl = str(item.get("label") or item.get("name") or "").strip().lower()
            hay = f"{iid} {lbl}"
            if exclude_substrings and any(ex in hay for ex in exclude_substrings):
                continue
            matched = (iid in {e.lower() for e in exact_ids}) or (
                bool(substrings) and any(sub in iid for sub in substrings)
            )
            if matched:
                if mark_consumed:
                    consumed_indic_idx.add(idx)
                if item.get("is_valid") is False:
                    continue  # same rule as the registry: a stale reading is not a current value
                val = _parse_dec_value(item.get("value") if item.get("value") is not None else item.get("display_value"))
                if val is not None:
                    return val
        return None

    def _mark_indics_by_substrings(substrings: Sequence[str]) -> None:
        for idx, item in enumerate(indics):
            if not isinstance(item, dict):
                continue
            iid = str(item.get("indicator_id") or item.get("series_key") or item.get("observable_id") or "").strip().lower()
            if any(sub in iid for sub in substrings):
                consumed_indic_idx.add(idx)

    def _reg_or_indic(
        *,
        exact_ids: Sequence[str] = (),
        substrings: Sequence[str] = (),
        exclude_substrings: Sequence[str] = (),
        exclude_units: Sequence[str] = (),
    ) -> Optional[Decimal]:
        val, _ = _find_reg_dec(
            exact_ids=exact_ids,
            substrings=substrings,
            exclude_substrings=exclude_substrings,
            exclude_units=exclude_units,
        )
        indic_val = _find_indic_dec(
            exact_ids=exact_ids,
            substrings=substrings,
            exclude_substrings=exclude_substrings,
            mark_consumed=True,
        )
        return val if val is not None else indic_val

    # Map live BIS central bank rates by ISO country code
    bis_rates_by_cc: Dict[str, Dict[str, Any]] = {}
    for row in (live_cb.get("rates") or []):
        if isinstance(row, dict) and row.get("country"):
            cc = str(row["country"]).strip().upper()
            bis_rates_by_cc[cc] = row
    bis_as_of = str(live_cb.get("as_of_date") or "").strip()

    # =========================================================================
    # 1. UNITED STATES (US)
    # =========================================================================
    us: Dict[str, Any] = {}
    us["real_gdp_yoy"] = _reg_or_indic(substrings=("_gdpc1_",))
    us["indpro_yoy"] = _reg_or_indic(substrings=("_indpro_",))
    us["retail_sales_yoy"] = _reg_or_indic(substrings=("_rsafs_",))
    us["unemployment_pct"] = _reg_or_indic(substrings=("_unrate_",))
    us["consumer_sentiment"] = _reg_or_indic(substrings=("_umcsent_",))
    us["core_pce_yoy"] = _reg_or_indic(substrings=("_pcepilfe_",))
    us["pce_yoy"] = _reg_or_indic(substrings=("_pcepi_",), exclude_substrings=("pcepilfe",))
    us["cpi_yoy"] = _reg_or_indic(substrings=("_cpiaucsl_",))  # US CPI ONLY, respects is_valid
    us["ppi_yoy"] = _reg_or_indic(substrings=("_ppiaco_",))
    us["breakeven_10y"] = _reg_or_indic(substrings=("_t10yie_",))
    us["tips_10y"] = _reg_or_indic(substrings=("_dfii10_",))

    # Fed Funds: prefer live BIS US -> fallback obs_us_policy_rate_bis -> FEDFUNDS
    _mark_indics_by_substrings(("_fedfunds_", "obs_us_policy_rate_bis"))
    if "US" in bis_rates_by_cc and bis_rates_by_cc["US"].get("rate_value") is not None:
        us["fed_funds_pct"] = _parse_dec_value(bis_rates_by_cc["US"].get("rate_value"))
        us["fed_funds_tag"] = f"LIVE BIS {bis_rates_by_cc['US'].get('effective_date') or bis_as_of}".strip()
    else:
        us["fed_funds_pct"] = _reg_or_indic(exact_ids=("obs_us_policy_rate_bis",), substrings=("_fedfunds_",))
        us["fed_funds_tag"] = f"Snapshot {snap_date}" if snap_date else ""

    # US Treasury Yield Curve: prefer live Treasury.gov -> fallback registry/indicators
    _mark_indics_by_substrings(("_tnx_", "_irx_", "_fvx_", "_tyx_", "_dgs2_", "_t10y2y_", "obs_ust_", "obs_spread_us_"))
    live_us_yc = live_us.get("yield_curve") if isinstance(live_us.get("yield_curve"), dict) else None
    if live_us_yc and any(live_us_yc.get(k) is not None for k in ("y3m", "y2", "y10", "y30")):
        us["yc_3m"] = _parse_dec_value(live_us_yc.get("y3m"))
        us["yc_2y"] = _parse_dec_value(live_us_yc.get("y2"))
        us["yc_10y"] = _parse_dec_value(live_us_yc.get("y10"))
        us["yc_30y"] = _parse_dec_value(live_us_yc.get("y30"))
        us["yc_10y_2y_bps"] = _parse_dec_value(live_us_yc.get("spread_10y_2y_bps"))
        us["yc_10y_3m_bps"] = _parse_dec_value(live_us_yc.get("spread_10y_3m_bps"))
        yc_dt = str(live_us_yc.get("observation_date") or "").strip()
        us["yc_tag"] = f"{'STALE' if live_us_yc.get('is_stale') else 'LIVE'} {yc_dt}".strip()
    else:
        us["yc_3m"] = _reg_or_indic(exact_ids=("obs_ust_3m_yield",), substrings=("_irx_",))
        us["yc_2y"] = _reg_or_indic(exact_ids=("obs_ust_2y_yield",), substrings=("_dgs2_",))
        us["yc_10y"] = _reg_or_indic(exact_ids=("obs_ust_10y_yield",), substrings=("_tnx_",))
        us["yc_30y"] = _reg_or_indic(exact_ids=("obs_ust_30_yr_yield",), substrings=("_tyx_",))
        sp_bps, _ = _find_reg_dec(exact_ids=("obs_spread_us_10y_2y_bps",))
        if sp_bps is None:
            sp_pct = _reg_or_indic(exact_ids=("obs_spread_us_10y_2y",), substrings=("_t10y2y_",))
            if sp_pct is not None:
                sp_bps = (sp_pct * Decimal("100")).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
        us["yc_10y_2y_bps"] = sp_bps
        us["yc_10y_3m_bps"], _ = _find_reg_dec(exact_ids=("obs_spread_us_10y_3m_bps",))
        us["yc_tag"] = f"Snapshot {snap_date}" if snap_date else ""

    # Pro Institutional Vitals (US HY OAS — strictly NEVER HYG ETF, plus S&P 500 ERP & Fwd EY)
    hy_oas_dec, _ = _find_reg_dec(
        exact_ids=("obs_hy_spread",),
        substrings=("bamlh0a0hym2", "hy_oas"),
        exclude_substrings=("hyg", "etf", "ratio"),
        exclude_units=("usd", "$", "ratio", "shares"),
    )
    us["hy_oas_pct"] = hy_oas_dec
    us["baa_spread_pct"], _ = _find_reg_dec(substrings=("_baa10y_",))
    us["sp500_erp_pct"] = _reg_or_indic(exact_ids=("obs_erp_gspc",))
    us["sp500_fwd_ey_pct"] = _reg_or_indic(exact_ids=("obs_ey_gspc",))
    us["sp500"] = _reg_or_indic(substrings=("_gspc_",), exclude_substrings=("obs_erp_", "obs_ey_"))
    us["ndx"] = _reg_or_indic(substrings=("_ndx_",))
    us["rut"] = _reg_or_indic(substrings=("_rut_",))
    us["vix"] = _reg_or_indic(substrings=("_vix_",))
    us["nfci"] = _reg_or_indic(substrings=("_nfci_",))
    us["qqq_spy"] = _reg_or_indic(exact_ids=("obs_pair_qqq_spy",))
    us["hyg_lqd"] = _reg_or_indic(exact_ids=("obs_ratio_hyg_lqd",))

    # OFR Financial Stress Index: prefer live -> fallback registry/indicator
    _mark_indics_by_substrings(("obs_ofr_financial_stress",))
    live_fsi = live_us.get("financial_stress") if isinstance(live_us.get("financial_stress"), dict) else None
    if live_fsi and live_fsi.get("fsi_value") is not None:
        us["ofr_fsi"] = _parse_dec_value(live_fsi.get("fsi_value"))
        us["ofr_regime"] = str(live_fsi.get("regime") or "").strip()
        fsi_dt = str(live_fsi.get("as_of_date") or "").strip()
        us["ofr_tag"] = f"{'STALE' if live_fsi.get('is_stale') else 'LIVE'} {fsi_dt}".strip()
    else:
        us["ofr_fsi"] = _reg_or_indic(exact_ids=("obs_ofr_financial_stress",))
        us["ofr_regime"] = ""
        us["ofr_tag"] = f"Snapshot {snap_date}" if snap_date else ""

    # US National Debt: prefer live -> fallback registry
    live_us_debt = live_us.get("national_debt") if isinstance(live_us.get("national_debt"), dict) else None
    if live_us_debt and live_us_debt.get("total_public_debt_usd") is not None:
        debt_usd = _parse_dec_value(live_us_debt.get("total_public_debt_usd"))
        if debt_usd is not None:
            us["national_debt_trillion"] = (debt_usd / Decimal("1000000000000")).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
            us["national_debt_tag"] = f"{'STALE' if live_us_debt.get('is_stale') else 'LIVE'} {live_us_debt.get('record_date') or ''}".strip()
    else:
        us["national_debt_trillion"], _ = _find_reg_dec(exact_ids=("obs_us_national_debt_trillion",))
        us["national_debt_tag"] = f"Snapshot {snap_date}" if snap_date else ""

    # US Treasury Auctions (10Y Note & 13W Bill): prefer live -> fallback registry
    live_a10 = live_us.get("auction_10y_note") if isinstance(live_us.get("auction_10y_note"), dict) else None
    # A stale live auction (source lagging its auction cadence) must not be shown as
    # current; the registry fallback only returns valid observables.
    if live_a10 and live_a10.get("bid_to_cover") is not None and not live_a10.get("is_stale"):
        us["auction_10y_btc"] = _parse_dec_value(live_a10.get("bid_to_cover"))
        us["auction_10y_yield"] = _parse_dec_value(live_a10.get("high_yield"))
        us["auction_10y_date"] = str(live_a10.get("latest_auction_date") or "").strip()
    else:
        us["auction_10y_btc"], _ = _find_reg_dec(exact_ids=("obs_treasury_auction_bid_to_cover_10y",))

    live_a13 = live_us.get("auction_13w_bill") if isinstance(live_us.get("auction_13w_bill"), dict) else None
    if live_a13 and live_a13.get("bid_to_cover") is not None and not live_a13.get("is_stale"):
        us["auction_13w_btc"] = _parse_dec_value(live_a13.get("bid_to_cover"))
        us["auction_13w_rate"] = _parse_dec_value(live_a13.get("high_investment_rate"))
        us["auction_13w_date"] = str(live_a13.get("latest_auction_date") or "").strip()
    else:
        us["auction_13w_btc"], _ = _find_reg_dec(exact_ids=("obs_treasury_auction_bid_to_cover_13w",))

    # US Live Sector Rotation
    live_sr = live_us.get("sector_rotation") if isinstance(live_us.get("sector_rotation"), dict) else None
    if live_sr and isinstance(live_sr.get("quadrants"), dict) and any(live_sr["quadrants"].values()):
        us["sector_rotation"] = live_sr

    # =========================================================================
    # 2. THAILAND (TH)
    # =========================================================================
    th: Dict[str, Any] = {}
    th_stance = dash_d.get("thailand_market_stance") if isinstance(dash_d.get("thailand_market_stance"), dict) else {}
    th_val_snap = th_stance.get("valuation") if isinstance(th_stance.get("valuation"), dict) else {}
    th_flow_snap = th_stance.get("investor_flow") if isinstance(th_stance.get("investor_flow"), dict) else {}
    th_breadth_snap = th_stance.get("market_breadth") if isinstance(th_stance.get("market_breadth"), dict) else {}
    th_gold_snap = th_stance.get("physical_gold") if isinstance(th_stance.get("physical_gold"), dict) else {}

    # Thailand Hard Data (live ThaiHardDataService -> fallback registry)
    live_th_hd = live_th.get("hard_data") if isinstance(live_th.get("hard_data"), dict) else None
    hd_by_id: Dict[str, Dict[str, Any]] = {}
    if live_th_hd and isinstance(live_th_hd.get("records"), list):
        for rec in live_th_hd["records"]:
            if isinstance(rec, dict) and rec.get("series_id"):
                hd_by_id[str(rec["series_id"]).upper()] = rec

    def _th_hd_pick(series_id: str, reg_id: str, *, include_stale: bool = False) -> Tuple[Optional[Decimal], str, bool]:
        rec = hd_by_id.get(series_id)
        if rec and rec.get("value") is not None:
            is_stale_rec = str(rec.get("status") or "").lower() != "verified"
            if not is_stale_rec or include_stale:
                per = str(rec.get("period") or rec.get("observed_at") or "").strip()
                return _parse_dec_value(rec.get("value")), per, is_stale_rec
        val, item = _find_reg_dec(exact_ids=(reg_id,), allow_invalid=include_stale)
        if val is not None and item is not None:
            is_stale_item = item.get("is_valid") is False
            per = str(item.get("observed_at") or "").strip()[:10]
            return val, per, is_stale_item
        return None, "", False

    th["real_gdp_yoy"], th["real_gdp_period"], th["real_gdp_stale"] = _th_hd_pick("TH_REAL_GDP", "obs_th_gdp_nesdc")
    th["cpi_yoy"], th["cpi_period"], th["cpi_stale"] = _th_hd_pick("TH_CPI_YOY", "obs_th_cpi_moc")
    th["core_cpi_yoy"], th["core_cpi_period"], th["core_cpi_stale"] = _th_hd_pick(
        "TH_CORE_CPI_YOY", "obs_th_core_cpi_moc", include_stale=True
    )
    th["mpi_yoy"], th["mpi_period"], th["mpi_stale"] = _th_hd_pick(
        "TH_MPI_YOY", "obs_th_mpi_oie", include_stale=True
    )

    # BOT Policy Rate: live BIS TH -> live Thai Hard Data -> registry
    if "TH" in bis_rates_by_cc and bis_rates_by_cc["TH"].get("rate_value") is not None:
        th["bot_rate_pct"] = _parse_dec_value(bis_rates_by_cc["TH"].get("rate_value"))
        th["bot_rate_tag"] = f"LIVE BIS {bis_rates_by_cc['TH'].get('effective_date') or bis_as_of}".strip()
    else:
        bot_v, bot_p, _ = _th_hd_pick("TH_POLICY_RATE", "obs_thai_policy_rate_bis")
        if bot_v is None:
            bot_v, _ = _find_reg_dec(exact_ids=("obs_thai_policy_rate_bot",))
        th["bot_rate_pct"] = bot_v
        th["bot_rate_tag"] = bot_p or (f"Snapshot {snap_date}" if snap_date else "")

    # ThaiBMA Yield Curve: live -> registry -> AI stance spread
    live_th_yc = live_th.get("yield_curve") if isinstance(live_th.get("yield_curve"), dict) else None
    if live_th_yc and any(live_th_yc.get(k) is not None for k in ("y2", "y10", "spread_10y_2y_bps")):
        th["yc_2y"] = _parse_dec_value(live_th_yc.get("y2"))
        th["yc_10y"] = _parse_dec_value(live_th_yc.get("y10"))
        th["yc_10y_2y_bps"] = _parse_dec_value(live_th_yc.get("spread_10y_2y_bps"))
        th_yc_dt = str(live_th_yc.get("observation_date") or "").strip()
        th["yc_tag"] = f"{'STALE' if live_th_yc.get('is_stale') else 'LIVE'} {th_yc_dt}".strip()
    else:
        th["yc_2y"], _ = _find_reg_dec(exact_ids=("obs_th_gov_yield_2y",))
        th["yc_10y"], _ = _find_reg_dec(exact_ids=("obs_th_gov_yield_10y",))
        sp_th, _ = _find_reg_dec(exact_ids=("obs_th_gov_10y_2y_spread",))
        th["yc_10y_2y_bps"] = sp_th if sp_th is not None else _parse_dec_value(th_stance.get("yield_curve_spread_10y_2y_bps"))
        th["yc_tag"] = f"Snapshot {snap_date}" if snap_date else ""

    # MOF Thailand Public Debt (explicitly tag STALE/VAULT if stale!)
    live_th_debt = live_th.get("public_debt") if isinstance(live_th.get("public_debt"), dict) else None
    if live_th_debt and live_th_debt.get("debt_to_gdp_pct") is not None:
        th["debt_to_gdp_pct"] = _parse_dec_value(live_th_debt.get("debt_to_gdp_pct"))
        th["total_debt_thb"] = _parse_dec_value(live_th_debt.get("total_debt_thb"))
        th["debt_period"] = str(live_th_debt.get("reporting_month") or "").strip()
        th["debt_is_stale"] = bool(live_th_debt.get("is_stale"))
        th["debt_tag"] = (
            f"STALE/VAULT {th['debt_period']}" if th["debt_is_stale"] else f"LIVE {th['debt_period']}"
        ).strip()
    else:
        d_gdp, d_per, d_stale = _th_hd_pick("TH_DEBT_TO_GDP_PCT", "obs_th_debt_to_gdp_mof", include_stale=True)
        if d_gdp is not None:
            th["debt_to_gdp_pct"] = d_gdp
            th["debt_period"] = d_per
            th["debt_is_stale"] = d_stale
            th["debt_tag"] = (f"STALE/VAULT {d_per}" if d_stale else f"Snapshot {d_per or snap_date}").strip()
        tot_d_mil, _ = _find_reg_dec(exact_ids=("obs_th_public_debt_mof",), allow_invalid=True)
        if tot_d_mil is not None:
            th["total_debt_thb"] = tot_d_mil * Decimal("1000000")

    # SET Index, Valuation, Breadth & Investor Flows (live Settrade -> AI snapshot explicitly tagged)
    _mark_indics_by_substrings(
        ("obs_set_", "obs_gta_gold", "_set_bk_")
    )
    th["set_index"] = _reg_or_indic(substrings=("_set_bk_",))
    has_live_set = bool(live_th.get("set_valuation") or live_th.get("set_flow") or live_th.get("set_breadth"))

    live_set_val = live_th.get("set_valuation") if isinstance(live_th.get("set_valuation"), dict) else None
    if live_set_val and live_set_val.get("pe_ratio") is not None:
        th["pe_ratio"] = _parse_dec_value(live_set_val.get("pe_ratio"))
        th["pbv_ratio"] = _parse_dec_value(live_set_val.get("pbv_ratio"))
        th["dividend_yield_pct"] = _parse_dec_value(live_set_val.get("dividend_yield"))
        th["set_source_tag"] = f"{'STALE' if live_set_val.get('is_stale') else 'LIVE'} {live_set_val.get('as_of') or ''}".strip()
    else:
        th["pe_ratio"] = _parse_dec_value(th_val_snap.get("pe_ratio"))
        if th["pe_ratio"] is None:
            th["pe_ratio"] = _reg_or_indic(exact_ids=("obs_set_valuation_pe",))
        th["pbv_ratio"] = _parse_dec_value(th_val_snap.get("pbv_ratio"))
        if th["pbv_ratio"] is None:
            th["pbv_ratio"] = _reg_or_indic(exact_ids=("obs_set_valuation_pbv",))
        th["dividend_yield_pct"] = _parse_dec_value(th_val_snap.get("dividend_yield"))
        if th["dividend_yield_pct"] is None:
            th["dividend_yield_pct"] = _reg_or_indic(exact_ids=("obs_set_valuation_dividend_yield",))
        if live_d and not has_live_set:
            th["set_source_tag"] = f"Snapshot {snap_date} — Settrade live unavailable".strip()
        else:
            th["set_source_tag"] = f"Snapshot {snap_date}".strip() if snap_date else ""

    live_set_b = live_th.get("set_breadth") if isinstance(live_th.get("set_breadth"), dict) else None
    if live_set_b and live_set_b.get("gainers") is not None and live_set_b.get("losers") is not None:
        g_i = int(live_set_b["gainers"])
        l_i = int(live_set_b["losers"])
        th["breadth_gainers"] = g_i
        th["breadth_losers"] = l_i
        if l_i > 0:
            th["ad_ratio"] = (Decimal(g_i) / Decimal(l_i)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        th["breadth_sentiment"] = f"{g_i}↑/{l_i}↓"
    else:
        th["ad_ratio"] = _parse_dec_value(th_breadth_snap.get("advance_decline_ratio"))
        if th["ad_ratio"] is None:
            th["ad_ratio"] = _reg_or_indic(exact_ids=("obs_set_advance_decline_ratio",))
        th["breadth_sentiment"] = str(th_breadth_snap.get("sentiment") or "").strip()

    live_set_flow = live_th.get("set_flow") if isinstance(live_th.get("set_flow"), dict) else None
    if live_set_flow and isinstance(live_set_flow.get("investors"), list) and live_set_flow["investors"]:
        for inv in live_set_flow["investors"]:
            if not isinstance(inv, dict) or inv.get("net_value") is None:
                continue
            n_en = str(inv.get("name_en") or "").lower()
            n_th = str(inv.get("investor_type") or "")
            net_d = _parse_dec_value(inv.get("net_value"))
            if net_d is None:
                continue
            net_mb = (net_d / Decimal("1000000")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            if "foreign" in n_en or "ต่างชาติ" in n_th:
                th["foreign_net_mb"] = net_mb
            elif "institution" in n_en or "สถาบัน" in n_th:
                th["institution_net_mb"] = net_mb
            elif "prop" in n_en or "บล." in n_th:
                th["prop_net_mb"] = net_mb
            elif "retail" in n_en or "individual" in n_en or "ในประเทศ" in n_th or "รายย่อย" in n_th:
                th["retail_net_mb"] = net_mb
    else:
        th["foreign_net_mb"] = _parse_dec_value(th_flow_snap.get("foreign_net_mb"))
        if th["foreign_net_mb"] is None:
            th["foreign_net_mb"] = _reg_or_indic(exact_ids=("obs_set_flow_foreign",))
        th["institution_net_mb"] = _parse_dec_value(th_flow_snap.get("institution_net_mb"))
        if th["institution_net_mb"] is None:
            th["institution_net_mb"] = _reg_or_indic(exact_ids=("obs_set_flow_institution",))
        th["prop_net_mb"] = _parse_dec_value(th_flow_snap.get("prop_net_mb"))
        if th["prop_net_mb"] is None:
            th["prop_net_mb"] = _reg_or_indic(exact_ids=("obs_set_flow_prop",))
        th["retail_net_mb"] = _parse_dec_value(th_flow_snap.get("retail_net_mb"))
        if th["retail_net_mb"] is None:
            th["retail_net_mb"] = _reg_or_indic(exact_ids=("obs_set_flow_retail",))

    # GTA Retail Gold (96.5% THB/Baht-weight): prefer live -> AI stance -> registry
    live_gold = live_th.get("retail_gold") if isinstance(live_th.get("retail_gold"), dict) else None
    if live_gold and live_gold.get("bar_sell") is not None:
        th["gold_bar_sell_thb"] = _parse_dec_value(live_gold.get("bar_sell"))
        th["gold_bar_buy_thb"] = _parse_dec_value(live_gold.get("bar_buy"))
        th["gold_tag"] = f"{'STALE' if live_gold.get('is_stale') else 'LIVE'} {live_gold.get('announced_at') or ''}".strip()
        th["gold_unit"] = "THB/Baht"
    else:
        th["gold_bar_sell_thb"] = _parse_dec_value(th_gold_snap.get("bar_sell_thb"))
        if th["gold_bar_sell_thb"] is None:
            th["gold_bar_sell_thb"] = _reg_or_indic(exact_ids=("obs_gta_gold_bar_sell",))
        th["gold_unit"] = str(th_gold_snap.get("unit") or "THB").strip()
        th["gold_tag"] = f"Snapshot {snap_date}" if snap_date else ""

    # Policy Spread (US Fed vs TH BOT): keep AI snapshot value for legacy tests when no live BIS override
    _mark_indics_by_substrings(("obs_diff_us_th_policy_rate",))
    if us.get("fed_funds_pct") is not None and th.get("bot_rate_pct") is not None and ("US" in bis_rates_by_cc and "TH" in bis_rates_by_cc):
        us_th_bps = ((us["fed_funds_pct"] - th["bot_rate_pct"]) * Decimal("100")).quantize(
            Decimal("0.1"), rounding=ROUND_HALF_UP
        )
        th["policy_spread_bps_live"] = us_th_bps
        th["policy_spread_bps_effective"] = us_th_bps
    else:
        snap_sp = th_stance.get("policy_spread_bps")
        if snap_sp is not None:
            th["policy_spread_bps_effective"] = _parse_dec_value(snap_sp)
            th["policy_spread_bps_raw"] = snap_sp
        else:
            th["policy_spread_bps_effective"] = _reg_or_indic(
                exact_ids=("obs_diff_us_th_policy_rate_bis", "obs_diff_us_th_policy_rate")
            )

    # =========================================================================
    # 3. EURO AREA (EU / XM)
    # =========================================================================
    eu: Dict[str, Any] = {}
    eu["real_gdp_yoy"] = _reg_or_indic(substrings=("_clvmnacscab1gqea19_",))
    eu["cpi_yoy"] = _reg_or_indic(substrings=("_cp0000ez19m086nest_",))
    if "XM" in bis_rates_by_cc and bis_rates_by_cc["XM"].get("rate_value") is not None:
        eu["ecb_rate_pct"] = _parse_dec_value(bis_rates_by_cc["XM"].get("rate_value"))
        eu["ecb_tag"] = f"LIVE BIS {bis_rates_by_cc['XM'].get('effective_date') or bis_as_of}".strip()
    else:
        eu["ecb_rate_pct"] = _reg_or_indic(exact_ids=("obs_xm_policy_rate_bis",), substrings=("_ecbdfr_",))
        eu["ecb_tag"] = f"Snapshot {snap_date}" if snap_date else ""
    eu["eur_usd"] = _reg_or_indic(substrings=("_eurusd_x_",))
    eu["vgk"] = _reg_or_indic(substrings=("_vgk_",))
    eu["spy_vgk"] = _reg_or_indic(exact_ids=("obs_pair_spy_vgk",))

    # =========================================================================
    # 4. JAPAN (JP), CHINA (CN), INDIA (IN) & OTHER COUNTRIES (UK/AU/KR/ASEAN/BR)
    # =========================================================================
    jp: Dict[str, Any] = {}
    jp["real_gdp_yoy"] = _reg_or_indic(substrings=("_jpnrgdpexp_",))
    jp["cpi_yoy"] = _reg_or_indic(substrings=("_jpncpiallminmei_",))
    if "JP" in bis_rates_by_cc and bis_rates_by_cc["JP"].get("rate_value") is not None:
        jp["boj_rate_pct"] = _parse_dec_value(bis_rates_by_cc["JP"].get("rate_value"))
        jp["boj_tag"] = f"LIVE BIS {bis_rates_by_cc['JP'].get('effective_date') or bis_as_of}".strip()
    else:
        jp["boj_rate_pct"] = _reg_or_indic(exact_ids=("obs_jp_policy_rate_bis",), substrings=("_intdsrjpm193n_",))
        jp["boj_tag"] = f"Snapshot {snap_date}" if snap_date else ""
    jp["usd_jpy"] = _reg_or_indic(substrings=("_usdjpy_x_",))
    jp["ewj"] = _reg_or_indic(substrings=("_ewj_",))

    cn: Dict[str, Any] = {}
    cn["real_gdp_yoy"] = _reg_or_indic(substrings=("_ngdprxdccna_",))
    cn["cpi_yoy"] = _reg_or_indic(substrings=("_chncpiallminmei_",))
    if "CN" in bis_rates_by_cc and bis_rates_by_cc["CN"].get("rate_value") is not None:
        cn["pboc_rate_pct"] = _parse_dec_value(bis_rates_by_cc["CN"].get("rate_value"))
        cn["pboc_tag"] = f"LIVE BIS {bis_rates_by_cc['CN'].get('effective_date') or bis_as_of}".strip()
    else:
        cn["pboc_rate_pct"] = _reg_or_indic(exact_ids=("obs_cn_policy_rate_bis",), substrings=("_intdsrcnm193n_",))
        cn["pboc_tag"] = f"Snapshot {snap_date}" if snap_date else ""
    cn["usd_cny"] = _reg_or_indic(substrings=("_usdcny_x_",))
    cn["mchi"] = _reg_or_indic(substrings=("_mchi_",))

    ind: Dict[str, Any] = {}
    ind["real_gdp_yoy"] = _reg_or_indic(substrings=("_ngdprnsaxdcinq_",))
    ind["cpi_yoy"] = _reg_or_indic(substrings=("_indcpiallminmei_",))
    if "IN" in bis_rates_by_cc and bis_rates_by_cc["IN"].get("rate_value") is not None:
        ind["rbi_rate_pct"] = _parse_dec_value(bis_rates_by_cc["IN"].get("rate_value"))
        ind["rbi_tag"] = f"LIVE BIS {bis_rates_by_cc['IN'].get('effective_date') or bis_as_of}".strip()
    else:
        ind["rbi_rate_pct"] = _reg_or_indic(exact_ids=("obs_in_policy_rate_bis",), substrings=("_intdsrinm193n_",))
        ind["rbi_tag"] = f"Snapshot {snap_date}" if snap_date else ""
    ind["inda"] = _reg_or_indic(substrings=("_inda_",))

    other_countries: Dict[str, Dict[str, Any]] = {}
    for cc, cb_short, reg_oid in (
        ("GB", "UK BoE", "obs_gb_policy_rate_bis"),
        ("AU", "AU RBA", "obs_au_policy_rate_bis"),
        ("KR", "KR BoK", "obs_kr_policy_rate_bis"),
        ("ID", "ID BI", "obs_id_policy_rate_bis"),
        ("MY", "MY BNM", "obs_my_policy_rate_bis"),
        ("PH", "PH BSP", "obs_ph_policy_rate_bis"),
    ):
        rate_v: Optional[Decimal] = None
        if cc in bis_rates_by_cc and bis_rates_by_cc[cc].get("rate_value") is not None:
            rate_v = _parse_dec_value(bis_rates_by_cc[cc].get("rate_value"))
        else:
            rate_v, _ = _find_reg_dec(exact_ids=(reg_oid,))
        if rate_v is not None:
            other_countries[cc] = {"label": cb_short, "policy_rate_pct": rate_v}

    br_gdp = _reg_or_indic(substrings=("_ngdprsaxdcbrq_",))
    br_rate = _reg_or_indic(substrings=("_intdsrbrm193n_",))
    if br_gdp is not None or br_rate is not None:
        other_countries["BR"] = {"label": "BR Brazil", "real_gdp_yoy": br_gdp, "policy_rate_pct": br_rate}

    # =========================================================================
    # 5. GLOBAL & CROSS-BORDER (FX, Commodities, Gold COT, Vol, Crypto Liquidity)
    # =========================================================================
    gxb: Dict[str, Any] = {}
    gxb["usd_thb"] = _reg_or_indic(substrings=("_thb_x_",))
    if us.get("fed_funds_pct") is not None and th.get("bot_rate_pct") is not None:
        gxb["us_th_policy_spread_bps"] = ((us["fed_funds_pct"] - th["bot_rate_pct"]) * Decimal("100")).quantize(
            Decimal("0.1"), rounding=ROUND_HALF_UP
        )
    elif th.get("policy_spread_bps_effective") is not None and th.get("policy_spread_bps_raw") is None:
        gxb["us_th_policy_spread_bps"] = th["policy_spread_bps_effective"]

    gxb["dxy"] = _reg_or_indic(substrings=("_dx_y_nyb_",))
    gxb["broad_usd"] = _reg_or_indic(substrings=("_dtwexbgs_",))
    gxb["gold_futures_usd"] = _reg_or_indic(substrings=("_gc_f_",))
    gxb["wti_oil_usd"] = _reg_or_indic(substrings=("_cl_f_",))
    gxb["copper_usd"] = _reg_or_indic(substrings=("_hg_f_",))
    gxb["natgas_usd"] = _reg_or_indic(substrings=("_ng_f_",))

    # Gold COT
    live_cot = live_global.get("gold_cot") if isinstance(live_global.get("gold_cot"), dict) else None
    if live_cot and live_cot.get("net_managed_money") is not None:
        gxb["gold_cot_net_mm"] = _parse_dec_value(live_cot.get("net_managed_money"))
        gxb["gold_cot_pct_52w"] = _parse_dec_value(live_cot.get("percentile_52w"))
        gxb["gold_cot_date"] = str(live_cot.get("as_of_date") or "").strip()
        gxb["gold_cot_tag"] = f"{'STALE' if live_cot.get('is_stale') else 'LIVE'} {gxb['gold_cot_date']}".strip()
    else:
        gxb["gold_cot_net_mm"], _ = _find_reg_dec(exact_ids=("obs_cftc_gold_net_managed_money",))
        gxb["gold_cot_tag"] = f"Snapshot {snap_date}" if snap_date else ""

    # Commodity Vol (GVZ, VXSLV, OVX)
    live_cvol = live_global.get("commodity_vol") if isinstance(live_global.get("commodity_vol"), list) else None
    cvol_map: Dict[str, Dict[str, Any]] = {}
    cvol_dates: List[str] = []
    if live_cvol:
        for row in live_cvol:
            if isinstance(row, dict) and row.get("symbol") and row.get("iv") is not None:
                sym = str(row["symbol"]).strip().upper()
                cd = str(row.get("close_date") or "").strip()
                if cd:
                    cvol_dates.append(cd)
                cvol_map[sym] = {
                    "iv": _parse_dec_value(row.get("iv")),
                    "pct_52w": _parse_dec_value(row.get("percentile_52w")),
                    "regime": str(row.get("regime") or "").strip(),
                    "close_date": cd,
                }
        if cvol_map:
            gxb["cvol_tag"] = f"LIVE {max(cvol_dates)}" if cvol_dates else "LIVE"
    else:
        for sym, oid in (
            ("GVZ", "obs_cboe_gold_volatility_gvz"),
            ("VXSLV", "obs_cboe_silver_volatility_vxslv"),
            ("OVX", "obs_cboe_oil_volatility_ovx"),
        ):
            v, _ = _find_reg_dec(exact_ids=(oid,))
            if v is not None:
                cvol_map[sym] = {"iv": v}
        if cvol_map and snap_date:
            gxb["cvol_tag"] = f"Snapshot {snap_date}"
    if cvol_map:
        gxb["commodity_vol"] = cvol_map

    # Crypto Macro Liquidity
    live_cry = live_global.get("crypto_liquidity") if isinstance(live_global.get("crypto_liquidity"), dict) else None
    if live_cry and any(live_cry.get(k) is not None for k in ("btc_price_usd", "stablecoin_total_usd")):
        gxb["btc_usd"] = _parse_dec_value(live_cry.get("btc_price_usd"))
        gxb["btc_gold_ratio"] = _parse_dec_value(live_cry.get("btc_gold_ratio"))
        gxb["stablecoin_total_usd"] = _parse_dec_value(live_cry.get("stablecoin_total_usd"))
        gxb["stablecoin_30d_pct"] = _parse_dec_value(live_cry.get("stablecoin_change_30d_pct"))
        gxb["etf_daily_inflow_usd"] = _parse_dec_value(live_cry.get("etf_daily_net_inflow_usd"))
        gxb["etf_report_date"] = str(live_cry.get("etf_report_date") or "").strip()
        gxb["etf_source"] = str(live_cry.get("etf_source") or "").strip()
        gxb["etf_is_partial"] = bool(live_cry.get("etf_is_partial"))
        gxb["etf_completeness_notes"] = str(live_cry.get("etf_completeness_notes") or "").strip()
        gxb["crypto_regime"] = str(live_cry.get("liquidity_regime") or "").strip()
        gxb["crypto_tag"] = f"{'STALE' if live_cry.get('is_stale') else 'LIVE'} {live_cry.get('as_of_date') or ''}".strip()
    else:
        gxb["btc_usd"] = _reg_or_indic(substrings=("_btc_usd_",))
        gxb["btc_gold_ratio"], _ = _find_reg_dec(exact_ids=("obs_crypto_btc_gold_ratio",))
        st_b, _ = _find_reg_dec(exact_ids=("obs_crypto_stablecoin_supply_usd_b",))
        if st_b is not None:
            gxb["stablecoin_total_usd"] = st_b * Decimal("1000000000")
        gxb["stablecoin_30d_pct"], _ = _find_reg_dec(exact_ids=("obs_crypto_stablecoin_supply_growth_30d",))
        etf_m, etf_entry = _find_reg_dec(exact_ids=("obs_crypto_etf_daily_net_inflow_m",))
        if etf_m is not None:
            gxb["etf_daily_inflow_usd"] = etf_m * Decimal("1000000")
            if isinstance(etf_entry, dict):
                etf_meta = etf_entry.get("metadata") if isinstance(etf_entry.get("metadata"), dict) else {}
                gxb["etf_report_date"] = str(etf_entry.get("observed_at") or "").strip()
                gxb["etf_source"] = str(etf_meta.get("etf_source") or "").strip()
                gxb["etf_is_partial"] = bool(etf_meta.get("is_partial"))
                gxb["etf_completeness_notes"] = str(etf_meta.get("completeness_notes") or "").strip()
        if any(gxb.get(k) is not None for k in ("btc_usd", "stablecoin_total_usd", "etf_daily_inflow_usd")) and snap_date:
            gxb["crypto_tag"] = f"Snapshot {snap_date}"

    gxb["gld_spy"] = _reg_or_indic(exact_ids=("obs_pair_gld_spy",))
    gxb["corr_spy_gld"] = _reg_or_indic(exact_ids=("obs_corr_spy_gld_60d",))
    gxb["corr_spy_tlt"] = _reg_or_indic(exact_ids=("obs_corr_spy_tlt_60d",))
    gxb["corr_spy_uup"] = _reg_or_indic(exact_ids=("obs_corr_spy_uup_60d",))
    gxb["eem"] = _reg_or_indic(substrings=("_eem_",))
    gxb["epp"] = _reg_or_indic(substrings=("_epp_",))
    gxb["ilf"] = _reg_or_indic(substrings=("_ilf_",))

    return {
        "us": us,
        "th": th,
        "eu": eu,
        "jp": jp,
        "cn": cn,
        "in": ind,
        "other_countries": other_countries,
        "global_xb": gxb,
        "consumed_indicator_indices": consumed_indic_idx,
        "has_live_observables": bool(live_d),
        "bis_as_of": bis_as_of,
        "snapshot_date": snap_date,
    }


def _format_country_separated_macro_lines(data: Dict[str, Any], *, detailed: bool = True) -> List[str]:
    """Render strictly country-separated macro lines so Gurus never mix metrics across countries."""
    us = data.get("us") or {}
    th = data.get("th") or {}
    eu = data.get("eu") or {}
    jp = data.get("jp") or {}
    cn = data.get("cn") or {}
    ind = data.get("in") or {}
    others = data.get("other_countries") or {}
    gxb = data.get("global_xb") or {}

    def _p(label: str, val: Optional[Decimal], suffix: str = "", places: str = "0.01") -> Optional[str]:
        if val is None:
            return None
        return f"{label}={_fmt_num(val, suffix, places=places)}"

    body: List[str] = []

    # 1. US
    us_parts: List[str] = []
    for item in (
        _p("Real GDP YoY", us.get("real_gdp_yoy"), "%"),
        _p("IndProd YoY", us.get("indpro_yoy"), "%") if detailed else None,
        _p("Retail Sales YoY", us.get("retail_sales_yoy"), "%") if detailed else None,
        _p("Unemp", us.get("unemployment_pct"), "%"),
        _p("Core PCE YoY", us.get("core_pce_yoy"), "%"),
        _p("Headline PCE YoY", us.get("pce_yoy"), "%"),
        _p("US CPI YoY", us.get("cpi_yoy"), "%"),
        _p("10Y Breakeven", us.get("breakeven_10y"), "%") if detailed else None,
    ):
        if item:
            us_parts.append(item)
    if us.get("fed_funds_pct") is not None:
        ff_tag = f" ({us['fed_funds_tag']})" if (detailed and us.get("fed_funds_tag")) else ""
        us_parts.append(f"Fed Funds={_fmt_num(us['fed_funds_pct'], '%', places='0.001') if us['fed_funds_pct'] % Decimal('0.01') != 0 else _fmt_num(us['fed_funds_pct'], '%')}{ff_tag}")

    yc_bits = [
        b for b in (
            _p("3M", us.get("yc_3m"), "%"),
            _p("2Y", us.get("yc_2y"), "%"),
            _p("10Y", us.get("yc_10y"), "%"),
            _p("30Y", us.get("yc_30y"), "%") if detailed else None,
            f"10Y-2Y={_fmt_signed_bps(us['yc_10y_2y_bps'])}" if us.get("yc_10y_2y_bps") is not None else None,
            f"10Y-3M={_fmt_signed_bps(us['yc_10y_3m_bps'])}" if (detailed and us.get("yc_10y_3m_bps") is not None) else None,
        ) if b
    ]
    if yc_bits:
        yc_t = f" [{us['yc_tag']}]" if us.get("yc_tag") else ""
        us_parts.append(f"US Treasury{yc_t}: {', '.join(yc_bits)}")

    for item in (
        _p("10Y TIPS Real Yield", us.get("tips_10y"), "%"),
        _p("US HY OAS (BAMLH0A0HYM2)", us.get("hy_oas_pct"), "%"),
        _p("BAA Spread", us.get("baa_spread_pct"), "%") if detailed else None,
        _p("S&P 500 ERP", us.get("sp500_erp_pct"), "%"),
        _p("S&P 500 Fwd EY", us.get("sp500_fwd_ey_pct"), "%"),
        _p("S&P 500", us.get("sp500")) if detailed else None,
        _p("Nasdaq 100", us.get("ndx")) if detailed else None,
        _p("VIX", us.get("vix")),
        _p("NFCI", us.get("nfci")),
    ):
        if item:
            us_parts.append(item)

    if us.get("ofr_fsi") is not None:
        reg_s = f" {us['ofr_regime']}" if us.get("ofr_regime") else ""
        t_s = f" [{us['ofr_tag']}]" if us.get("ofr_tag") else ""
        us_parts.append(f"OFR FSI={_fmt_num(us['ofr_fsi'], '', places='0.001')}{reg_s}{t_s}")

    if us.get("national_debt_trillion") is not None:
        dt_s = f" [{us['national_debt_tag']}]" if (detailed and us.get("national_debt_tag")) else ""
        us_parts.append(f"US National Debt=${_fmt_num(us['national_debt_trillion'])}T{dt_s}")

    auc_bits: List[str] = []
    if us.get("auction_10y_btc") is not None:
        y10_s = f" @ {_fmt_num(us['auction_10y_yield'], '%')}" if us.get("auction_10y_yield") is not None else ""
        auc_bits.append(f"10Y Note BTC={_fmt_num(us['auction_10y_btc'])}x{y10_s}")
    if detailed and us.get("auction_13w_btc") is not None:
        r13_s = f" @ {_fmt_num(us['auction_13w_rate'], '%')}" if us.get("auction_13w_rate") is not None else ""
        auc_bits.append(f"13W Bill BTC={_fmt_num(us['auction_13w_btc'])}x{r13_s}")
    if auc_bits:
        us_parts.append("US Auctions: " + ", ".join(auc_bits))

    if detailed:
        for item in (_p("QQQ/SPY", us.get("qqq_spy"), places="0.0001"), _p("HYG/LQD", us.get("hyg_lqd"))):
            if item:
                us_parts.append(item)

    sr = us.get("sector_rotation")
    if isinstance(sr, dict) and isinstance(sr.get("quadrants"), dict):
        q = sr["quadrants"]
        q_bits = [
            f"{qn}={','.join(q[qn])}"
            for qn in ("Leading", "Improving", "Weakening", "Lagging")
            if q.get(qn)
        ]
        if q_bits:
            sr_asof = str(sr.get("as_of_date") or "").strip()
            sr_fr = str(sr.get("freshness") or "").upper()
            sr_hdr = f"US Sector Rotation [{sr_fr} {sr_asof}]".strip() if sr_asof else "US Sector Rotation"
            top_s = ""
            if detailed and sr.get("top_3m"):
                top_str = ", ".join(
                    f"{r['ticker']}({r['excess_return_pp']:+.1f}pp)"
                    for r in sr["top_3m"]
                    if r.get("ticker") and r.get("excess_return_pp") is not None
                )
                if top_str:
                    top_s = f" | Top3M: {top_str}"
            us_parts.append(f"{sr_hdr}: {'; '.join(q_bits)}{top_s}")

    if us_parts:
        body.append("  * [US | United States]: " + " | ".join(us_parts))

    # 2. THAILAND
    th_parts: List[str] = []
    if th.get("real_gdp_yoy") is not None:
        p_s = f" ({th['real_gdp_period']})" if th.get("real_gdp_period") else ""
        th_parts.append(f"TH Real GDP YoY={_fmt_num(th['real_gdp_yoy'], '%')}{p_s}")
    if th.get("cpi_yoy") is not None:
        p_s = f" ({th['cpi_period']})" if th.get("cpi_period") else ""
        th_parts.append(f"TH Headline CPI YoY={_fmt_num(th['cpi_yoy'], '%')}{p_s}")
    if detailed and th.get("core_cpi_yoy") is not None:
        st_s = " [STALE]" if th.get("core_cpi_stale") else ""
        p_s = f" ({th['core_cpi_period']})" if th.get("core_cpi_period") else ""
        th_parts.append(f"TH Core CPI YoY={_fmt_num(th['core_cpi_yoy'], '%')}{p_s}{st_s}")
    if detailed and th.get("mpi_yoy") is not None:
        st_s = " [STALE]" if th.get("mpi_stale") else ""
        p_s = f" ({th['mpi_period']})" if th.get("mpi_period") else ""
        th_parts.append(f"TH MPI YoY={_fmt_num(th['mpi_yoy'], '%')}{p_s}{st_s}")
    if th.get("bot_rate_pct") is not None:
        bt = f" ({th['bot_rate_tag']})" if (detailed and th.get("bot_rate_tag")) else ""
        th_parts.append(f"BOT Policy Rate={_fmt_num(th['bot_rate_pct'], '%')}{bt}")

    th_yc_bits = [
        b for b in (
            _p("2Y", th.get("yc_2y"), "%"),
            _p("10Y", th.get("yc_10y"), "%"),
            f"10Y-2Y={_fmt_signed_bps(th['yc_10y_2y_bps'])}" if th.get("yc_10y_2y_bps") is not None else None,
        ) if b
    ]
    if th_yc_bits:
        yt = f" [{th['yc_tag']}]" if th.get("yc_tag") else ""
        th_parts.append(f"ThaiBMA Gov Yield{yt}: {', '.join(th_yc_bits)}")

    if th.get("debt_to_gdp_pct") is not None:
        tot_s = f" / {_fmt_compact_money(th['total_debt_thb'], suffix=' THB')}" if th.get("total_debt_thb") is not None else ""
        dt_t = f" [{th['debt_tag']}]" if th.get("debt_tag") else ""
        th_parts.append(f"MOF Public Debt={_fmt_num(th['debt_to_gdp_pct'], '%')} GDP{tot_s}{dt_t}")

    set_bits = [
        b for b in (
            _p("SET", th.get("set_index")),
            _p("PE", th.get("pe_ratio")),
            _p("PBV", th.get("pbv_ratio")),
            _p("DivYield", th.get("dividend_yield_pct"), "%"),
            _p("A/D", th.get("ad_ratio")),
        ) if b
    ]
    if set_bits:
        st_tag = f" [{th['set_source_tag']}]" if th.get("set_source_tag") else ""
        th_parts.append(f"SET Equity{st_tag}: {', '.join(set_bits)}")

    flow_bits = [
        b for b in (
            _p("Foreign", th.get("foreign_net_mb"), "M"),
            _p("Inst", th.get("institution_net_mb"), "M"),
            _p("Prop", th.get("prop_net_mb"), "M") if detailed else None,
            _p("Retail", th.get("retail_net_mb"), "M"),
        ) if b
    ]
    if flow_bits:
        th_parts.append(f"SET Net Flows(THB): {', '.join(flow_bits)}")

    if th.get("gold_bar_sell_thb") is not None:
        buy_s = f" / Buy={_fmt_num(th['gold_bar_buy_thb'], '', places='1')}" if th.get("gold_bar_buy_thb") is not None else ""
        gt = f" [{th['gold_tag']}]" if th.get("gold_tag") else ""
        th_parts.append(
            f"GTA Gold 96.5%{gt}: Sell={_fmt_num(th['gold_bar_sell_thb'], '', places='1')}{buy_s} {th.get('gold_unit') or 'THB'}"
        )

    if th_parts:
        body.append("  * [TH | Thailand]: " + " | ".join(th_parts))

    # 3. EURO AREA
    ecb_tag = f" ({eu['ecb_tag']})" if (detailed and eu.get("ecb_tag")) else ""
    eu_parts = [
        b for b in (
            _p("EU Real GDP YoY", eu.get("real_gdp_yoy"), "%"),
            _p("EU Headline CPI YoY", eu.get("cpi_yoy"), "%"),
            f"ECB Policy Rate={_fmt_num(eu['ecb_rate_pct'], '%')}{ecb_tag}" if eu.get("ecb_rate_pct") is not None else None,
            _p("EUR/USD", eu.get("eur_usd"), places="0.0001"),
            _p("VGK ETF", eu.get("vgk")) if detailed else None,
            _p("SPY/VGK", eu.get("spy_vgk"), places="0.0001") if detailed else None,
        ) if b
    ]
    if eu_parts:
        body.append("  * [EU | Euro Area]: " + " | ".join(eu_parts))

    # 4. JAPAN, CHINA, INDIA
    boj_tag = f" ({jp['boj_tag']})" if (detailed and jp.get("boj_tag")) else ""
    jp_parts = [
        b for b in (
            _p("JP Real GDP YoY", jp.get("real_gdp_yoy"), "%"),
            _p("JP CPI YoY", jp.get("cpi_yoy"), "%"),
            f"BOJ Policy Rate={_fmt_num(jp['boj_rate_pct'], '%')}{boj_tag}" if jp.get("boj_rate_pct") is not None else None,
            _p("USD/JPY", jp.get("usd_jpy")),
            _p("EWJ ETF", jp.get("ewj")) if detailed else None,
        ) if b
    ]
    if jp_parts:
        body.append("  * [JP | Japan]: " + " | ".join(jp_parts))

    pboc_tag = f" ({cn['pboc_tag']})" if (detailed and cn.get("pboc_tag")) else ""
    cn_parts = [
        b for b in (
            _p("CN Real GDP YoY", cn.get("real_gdp_yoy"), "%"),
            _p("CN CPI YoY", cn.get("cpi_yoy"), "%"),
            f"PBOC 1Y LPR={_fmt_num(cn['pboc_rate_pct'], '%')}{pboc_tag}" if cn.get("pboc_rate_pct") is not None else None,
            _p("USD/CNY", cn.get("usd_cny"), places="0.0001"),
            _p("MCHI ETF", cn.get("mchi")) if detailed else None,
        ) if b
    ]
    if cn_parts:
        body.append("  * [CN | China]: " + " | ".join(cn_parts))

    rbi_tag = f" ({ind['rbi_tag']})" if (detailed and ind.get("rbi_tag")) else ""
    in_parts = [
        b for b in (
            _p("IN Real GDP YoY", ind.get("real_gdp_yoy"), "%"),
            _p("IN CPI YoY", ind.get("cpi_yoy"), "%"),
            f"RBI Repo={_fmt_num(ind['rbi_rate_pct'], '%')}{rbi_tag}" if ind.get("rbi_rate_pct") is not None else None,
            _p("INDA ETF", ind.get("inda")) if detailed else None,
        ) if b
    ]
    if in_parts:
        body.append("  * [IN | India]: " + " | ".join(in_parts))

    # 5. OTHER COUNTRIES (explicit ISO country tags)
    other_bits: List[str] = []
    for cc in ("GB", "AU", "KR", "ID", "MY", "PH", "BR"):
        entry = others.get(cc)
        if not isinstance(entry, dict):
            continue
        lbl = entry.get("label") or cc
        if cc == "BR":
            br_sub = [
                x for x in (
                    _p("GDP YoY", entry.get("real_gdp_yoy"), "%"),
                    _p("Policy Rate", entry.get("policy_rate_pct"), "%"),
                ) if x
            ]
            if br_sub:
                other_bits.append(f"{lbl}({', '.join(br_sub)})")
        elif entry.get("policy_rate_pct") is not None:
            other_bits.append(f"{lbl}={_fmt_num(entry['policy_rate_pct'], '%')}")
    if other_bits:
        bis_as_of = str(data.get("bis_as_of") or "").strip()
        bis_hdr_t = f" [LIVE BIS {bis_as_of}]" if bis_as_of else ""
        body.append(f"  * [OTHER COUNTRIES | BIS Policy Rates & Macro]:{bis_hdr_t} " + " | ".join(other_bits))

    # 6. GLOBAL & CROSS-BORDER
    gxb_parts: List[str] = []
    for item in (
        _p("USD/THB", gxb.get("usd_thb")),
        f"Fed-BOT Spread(US-TH)={_fmt_signed_bps(gxb['us_th_policy_spread_bps'])}"
        if gxb.get("us_th_policy_spread_bps") is not None
        else None,
        _p("DXY", gxb.get("dxy")),
        _p("Gold Futures", gxb.get("gold_futures_usd"), " USD/oz"),
        _p("WTI Oil", gxb.get("wti_oil_usd"), " USD/bbl"),
        _p("Copper", gxb.get("copper_usd"), " USD/lb") if detailed else None,
    ):
        if item:
            gxb_parts.append(item)

    if gxb.get("gold_cot_net_mm") is not None:
        pct_s = f" (52w P{_fmt_num(gxb['gold_cot_pct_52w'], '', places='1')})" if gxb.get("gold_cot_pct_52w") is not None else ""
        dt_s = f" [{gxb['gold_cot_tag']}]" if gxb.get("gold_cot_tag") else ""
        gxb_parts.append(f"Gold CFTC NetMM={_fmt_num(gxb['gold_cot_net_mm'], '', places='1')}{pct_s}{dt_s}")

    cvol = gxb.get("commodity_vol")
    if isinstance(cvol, dict) and cvol:
        cv_bits: List[str] = []
        for sym in ("GVZ", "VXSLV", "OVX"):
            row = cvol.get(sym)
            if isinstance(row, dict) and row.get("iv") is not None:
                p52 = f"/P{_fmt_num(row['pct_52w'], '', places='1')}" if (detailed and row.get("pct_52w") is not None) else ""
                cv_bits.append(f"{sym}={_fmt_num(row['iv'])}{p52}")
        if cv_bits:
            cvt = f" [{gxb['cvol_tag']}]" if gxb.get("cvol_tag") else ""
            gxb_parts.append(f"Commodity Vol{cvt}: " + ", ".join(cv_bits))

    cry_bits: List[str] = []
    if gxb.get("btc_usd") is not None:
        cry_bits.append(f"BTC=${_fmt_num(gxb['btc_usd'], '', places='1')}")
    if gxb.get("stablecoin_total_usd") is not None:
        chg_s = f" (30d {_fmt_num(gxb['stablecoin_30d_pct'], '%')})" if gxb.get("stablecoin_30d_pct") is not None else ""
        cry_bits.append(f"Stablecoins={_fmt_compact_money(gxb['stablecoin_total_usd'], prefix='$')}{chg_s}")
    if gxb.get("etf_daily_inflow_usd") is not None:
        etf_qualifiers: List[str] = []
        etf_src = str(gxb.get("etf_source") or "").strip()
        etf_dt = str(gxb.get("etf_report_date") or "").strip()
        if etf_src or etf_dt:
            etf_qualifiers.append(" ".join(x for x in (etf_src, etf_dt) if x))
        if gxb.get("etf_is_partial"):
            notes = str(gxb.get("etf_completeness_notes") or "").strip()
            m_pend = re.search(r"pending issuers not yet reported:\s*([^.(]+)", notes, flags=re.IGNORECASE)
            if m_pend:
                etf_qualifiers.append(f"PARTIAL - pending {m_pend.group(1).strip()}")
            else:
                etf_qualifiers.append("PARTIAL - pending major issuers")
        etf_suffix = f" ({', '.join(etf_qualifiers)})" if etf_qualifiers else ""
        cry_bits.append(f"BTC ETF Daily={_fmt_compact_money(gxb['etf_daily_inflow_usd'], prefix='$')}{etf_suffix}")
    if gxb.get("crypto_regime"):
        cry_bits.append(f"Regime={gxb['crypto_regime']}")
    if cry_bits:
        ct = f" [{gxb['crypto_tag']}]" if gxb.get("crypto_tag") else ""
        gxb_parts.append(f"Crypto Liquidity{ct}: {', '.join(cry_bits)}")

    if detailed:
        corr_bits = [
            x for x in (
                _p("GLD/SPY", gxb.get("gld_spy"), places="0.0001"),
                _p("SPY-GLD 60d", gxb.get("corr_spy_gld")),
                _p("SPY-TLT 60d", gxb.get("corr_spy_tlt")),
                _p("SPY-UUP 60d", gxb.get("corr_spy_uup")),
            ) if x
        ]
        if corr_bits:
            gxb_parts.append("Cross-Asset: " + ", ".join(corr_bits))

    if gxb_parts:
        body.append("  * [GLOBAL & CROSS-BORDER | FX, Commodities, Gold & Liquidity]: " + " | ".join(gxb_parts))

    if not body:
        return []
    snap_dt = str(data.get("snapshot_date") or "").strip()
    if snap_dt:
        hdr = f"- [COUNTRY-SEPARATED MACRO DATA — DO NOT MIX COUNTRIES | Baseline Snapshot={snap_dt}; [LIVE ...] supersedes older AI Snapshot prose]:"
    else:
        hdr = "- [COUNTRY-SEPARATED MACRO DATA — DO NOT MIX COUNTRIES | [LIVE ...] is authoritative]:"
    return [hdr] + body


def _extract_macro_numeric_facts(
    dash: Optional[Dict[str, Any]],
    live_observables: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Extract deterministic country-prefixed Macro facts when @Macro is attached."""
    if not (isinstance(dash, dict) and dash) and not (isinstance(live_observables, dict) and live_observables):
        return []
    dash_d = dash if isinstance(dash, dict) else {}
    facts: List[str] = []
    seen_keys: Set[str] = set()

    def _add(k: str, v: Any) -> None:
        if k in seen_keys or v is None:
            return
        if isinstance(v, Decimal):
            if not v.is_finite():
                return
            s = format(v.normalize(), "f")
            # Keep clean representation without scientific notation
            val_str = s
        else:
            val_str = str(v).strip()
            if not val_str:
                return
        seen_keys.add(k)
        facts.append(f"{k}={val_str}")

    regime = dash_d.get("overall_regime") or dash_d.get("regime")
    if regime:
        _add("macro_regime", regime)
    if dash_d.get("conviction_level"):
        _add("macro_conviction_level", dash_d.get("conviction_level"))

    structured = _extract_macro_structured_country_data(dash_d, live_observables)
    us = structured["us"]
    th = structured["th"]
    eu = structured["eu"]
    jp = structured["jp"]
    cn = structured["cn"]
    ind = structured["in"]
    others = structured["other_countries"]
    gxb = structured["global_xb"]

    # Legacy + Live Thailand facts (preserve exact legacy keys & values when no live override)
    th_snap = dash_d.get("thailand_market_stance") if isinstance(dash_d.get("thailand_market_stance"), dict) else {}
    th_val_snap = th_snap.get("valuation") if isinstance(th_snap.get("valuation"), dict) else {}
    th_flow_snap = th_snap.get("investor_flow") if isinstance(th_snap.get("investor_flow"), dict) else {}
    th_pg_snap = th_snap.get("physical_gold") if isinstance(th_snap.get("physical_gold"), dict) else {}
    live_th = live_observables.get("th") if isinstance(live_observables, dict) and isinstance(live_observables.get("th"), dict) else {}

    def _live_or_raw(live_present: bool, structured_val: Optional[Decimal], raw_snap: Any) -> Any:
        if live_present and structured_val is not None:
            return structured_val
        if raw_snap is not None:
            return raw_snap
        return structured_val

    _add("macro_th_pe_ratio", _live_or_raw(bool(live_th.get("set_valuation")), th.get("pe_ratio"), th_val_snap.get("pe_ratio")))
    _add("macro_th_pbv_ratio", _live_or_raw(bool(live_th.get("set_valuation")), th.get("pbv_ratio"), th_val_snap.get("pbv_ratio")))
    _add(
        "macro_th_dividend_yield_pct",
        _live_or_raw(bool(live_th.get("set_valuation")), th.get("dividend_yield_pct"), th_val_snap.get("dividend_yield")),
    )
    _add(
        "macro_th_policy_spread_bps",
        th.get("policy_spread_bps_live")
        if th.get("policy_spread_bps_live") is not None
        else (th_snap.get("policy_spread_bps") if th_snap.get("policy_spread_bps") is not None else th.get("policy_spread_bps_effective")),
    )
    _add(
        "macro_th_yield_curve_10y_2y_bps",
        _live_or_raw(bool(live_th.get("yield_curve")), th.get("yc_10y_2y_bps"), th_snap.get("yield_curve_spread_10y_2y_bps")),
    )
    _add(
        "macro_th_foreign_net_mb",
        _live_or_raw(bool(live_th.get("set_flow")), th.get("foreign_net_mb"), th_flow_snap.get("foreign_net_mb")),
    )
    _add(
        "macro_th_institution_net_mb",
        _live_or_raw(bool(live_th.get("set_flow")), th.get("institution_net_mb"), th_flow_snap.get("institution_net_mb")),
    )
    _add(
        "macro_th_retail_net_mb",
        _live_or_raw(bool(live_th.get("set_flow")), th.get("retail_net_mb"), th_flow_snap.get("retail_net_mb")),
    )
    _add(
        "macro_th_gold_bar_sell_thb",
        _live_or_raw(bool(live_th.get("retail_gold")), th.get("gold_bar_sell_thb"), th_pg_snap.get("bar_sell_thb")),
    )
    # Additional Thailand country-prefixed facts
    for fk, fv in (
        ("macro_th_real_gdp_yoy_pct", th.get("real_gdp_yoy")),
        ("macro_th_cpi_yoy_pct", th.get("cpi_yoy")),
        ("macro_th_bot_policy_rate_pct", th.get("bot_rate_pct")),
        ("macro_th_gov_yield_2y_pct", th.get("yc_2y")),
        ("macro_th_gov_yield_10y_pct", th.get("yc_10y")),
        ("macro_th_debt_to_gdp_pct", th.get("debt_to_gdp_pct")),
        ("macro_th_advance_decline_ratio", th.get("ad_ratio")),
    ):
        _add(fk, fv)

    # US country-prefixed facts
    for fk, fv in (
        ("macro_us_real_gdp_yoy_pct", us.get("real_gdp_yoy")),
        ("macro_us_core_pce_yoy_pct", us.get("core_pce_yoy")),
        ("macro_us_pce_yoy_pct", us.get("pce_yoy")),
        ("macro_us_cpi_yoy_pct", us.get("cpi_yoy")),
        ("macro_us_unemployment_pct", us.get("unemployment_pct")),
        ("macro_us_fed_funds_pct", us.get("fed_funds_pct")),
        ("macro_us_treasury_3m_pct", us.get("yc_3m")),
        ("macro_us_treasury_2y_pct", us.get("yc_2y")),
        ("macro_us_treasury_10y_pct", us.get("yc_10y")),
        ("macro_us_treasury_30y_pct", us.get("yc_30y")),
        ("macro_us_yield_curve_10y_2y_bps", us.get("yc_10y_2y_bps")),
        ("macro_us_yield_curve_10y_3m_bps", us.get("yc_10y_3m_bps")),
        ("macro_us_tips_10y_real_yield_pct", us.get("tips_10y")),
        ("macro_us_hy_oas_pct", us.get("hy_oas_pct")),
        ("macro_us_sp500_erp_pct", us.get("sp500_erp_pct")),
        ("macro_us_sp500_fwd_ey_pct", us.get("sp500_fwd_ey_pct")),
        ("macro_us_vix", us.get("vix")),
        ("macro_us_nfci", us.get("nfci")),
        ("macro_us_ofr_fsi", us.get("ofr_fsi")),
        ("macro_us_national_debt_trillion_usd", us.get("national_debt_trillion")),
        ("macro_us_auction_10y_btc", us.get("auction_10y_btc")),
    ):
        _add(fk, fv)

    # Euro Area, Japan, China, India & Other BIS countries
    for fk, fv in (
        ("macro_eu_real_gdp_yoy_pct", eu.get("real_gdp_yoy")),
        ("macro_eu_cpi_yoy_pct", eu.get("cpi_yoy")),
        ("macro_eu_ecb_policy_rate_pct", eu.get("ecb_rate_pct")),
        ("macro_eu_eur_usd", eu.get("eur_usd")),
        ("macro_jp_real_gdp_yoy_pct", jp.get("real_gdp_yoy")),
        ("macro_jp_boj_policy_rate_pct", jp.get("boj_rate_pct")),
        ("macro_jp_usd_jpy", jp.get("usd_jpy")),
        ("macro_cn_pboc_policy_rate_pct", cn.get("pboc_rate_pct")),
        ("macro_cn_usd_cny", cn.get("usd_cny")),
        ("macro_in_real_gdp_yoy_pct", ind.get("real_gdp_yoy")),
        ("macro_in_rbi_policy_rate_pct", ind.get("rbi_rate_pct")),
        ("macro_uk_boe_policy_rate_pct", (others.get("GB") or {}).get("policy_rate_pct")),
        ("macro_au_rba_policy_rate_pct", (others.get("AU") or {}).get("policy_rate_pct")),
    ):
        _add(fk, fv)

    # Global & Cross-Border facts
    cvol = gxb.get("commodity_vol") if isinstance(gxb.get("commodity_vol"), dict) else {}
    stable_b = (
        (gxb["stablecoin_total_usd"] / Decimal("1000000000")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if gxb.get("stablecoin_total_usd") is not None
        else None
    )
    for fk, fv in (
        ("macro_xb_usd_thb", gxb.get("usd_thb")),
        ("macro_xb_us_th_policy_spread_bps", gxb.get("us_th_policy_spread_bps")),
        ("macro_global_dxy", gxb.get("dxy")),
        ("macro_global_gold_usd_oz", gxb.get("gold_futures_usd")),
        ("macro_global_wti_oil_usd_bbl", gxb.get("wti_oil_usd")),
        ("macro_global_gold_cot_net_mm", gxb.get("gold_cot_net_mm")),
        ("macro_global_gvz_iv", (cvol.get("GVZ") or {}).get("iv")),
        ("macro_global_btc_usd", gxb.get("btc_usd")),
        ("macro_global_stablecoin_supply_b_usd", stable_b),
    ):
        _add(fk, fv)

    return facts


def _format_macro_brief(
    dash: Optional[Dict[str, Any]],
    *,
    live_observables: Optional[Dict[str, Any]] = None,
    detailed: bool = True,
) -> str:
    """Curate MacroStrategyDirection + live country-separated observables without leaking registry noise."""
    has_dash = isinstance(dash, dict) and bool(dash)
    has_live = isinstance(live_observables, dict) and bool(live_observables)
    if not has_dash and not has_live:
        return ""
    dash_d = dash if has_dash else {}

    structured = _extract_macro_structured_country_data(dash_d, live_observables)
    country_lines = _format_country_separated_macro_lines(structured, detailed=detailed)

    if not has_dash:
        return "\n".join(
            ["- Macro Regime: Live Observables Only (No AI Macro Strategy Report persisted yet)"] + country_lines
        )

    # Handle minimal unit-test mock payloads cleanly when no live observables are attached
    known_rich = {
        "overall_regime",
        "conviction_rationale",
        "regime_probabilities",
        "regime_evidence",
        "asset_allocation",
        "dashboard_indicators",
        "thailand_market_stance",
        "sector_analysis",
        "risk_scenarios",
        "pair_trades",
        "key_assumptions",
    }
    if (
        not has_live
        and (
            not known_rich.intersection(dash_d.keys())
            or (len(dash_d) <= 3 and "regime_probabilities" not in dash_d and "asset_allocation" not in dash_d)
        )
    ):
        return json.dumps({k: v for k, v in dash_d.items() if k != "observable_registry"}, ensure_ascii=False, indent=2, default=str)

    # Top Executive Signal FIRST so Fundamental gurus with tighter budgets always see Allocation, Sector Rotation, Risk & Thai Stance
    lines: List[str] = [
        f"- Macro Regime: {dash_d.get('overall_regime', dash_d.get('regime', 'N/A'))} (As Of: {str(dash_d.get('evaluated_at', 'N/A'))[:19]}, Horizon: {dash_d.get('time_horizon', 'N/A')})",
        f"- Conviction: {dash_d.get('conviction_level', 'N/A')} | Rationale: {_clip(dash_d.get('conviction_rationale') or dash_d.get('divergence_note') or 'N/A', 600 if detailed else 220)}",
    ]
    probs = dash_d.get("regime_probabilities")
    if isinstance(probs, dict) and probs:
        lines.append("- Regime Probabilities: " + ", ".join(f"{k}: {_fmt_num(v, '%')}" for k, v in probs.items()))

    raw_warns = list(dash_d.get("stale_data_warnings") or []) + list(dash_d.get("validation_warnings") or [])
    filtered_warns = _filter_macro_warnings(raw_warns, dash_d.get("observable_registry"))
    if filtered_warns:
        w_lim = 8 if detailed else 3
        w_clip = 220 if detailed else 95
        lines.append(f"- Macro Data Warnings: {'; '.join(_clip(w, w_clip) for w in filtered_warns[:w_lim])}")

    alloc = dash_d.get("asset_allocation")
    if isinstance(alloc, list) and alloc:
        lines.append("- Asset Allocation Stance:")
        a_lim = 16 if detailed else 6
        r_clip = 380 if detailed else 110
        for item in alloc[:a_lim]:
            if isinstance(item, dict):
                extra_tags: List[str] = []
                if detailed:
                    if item.get("confidence"):
                        extra_tags.append(f"Conf={item.get('confidence')}")
                    if item.get("allocation_delta"):
                        extra_tags.append(f"Δ={item.get('allocation_delta')}")
                    if item.get("benchmark_ref"):
                        extra_tags.append(f"Bench={_clip(item.get('benchmark_ref'), 60)}")
                    if item.get("time_horizon"):
                        extra_tags.append(f"Horizon={item.get('time_horizon')}")
                tag_str = f" [{', '.join(extra_tags)}]" if extra_tags else ""
                sd_part = ""
                raw_sd = [str(x).strip() for x in (item.get("supporting_data") or []) if str(x).strip()]
                if raw_sd:
                    sd_lim = 4 if detailed else 1
                    sd_clip = 150 if detailed else 75
                    sd_part = f" | Data: {'; '.join(_clip(sd, sd_clip) for sd in raw_sd[:sd_lim])}"
                inv_part = ""
                if detailed and item.get("invalidation_conditions"):
                    invs = "; ".join(_clip(ic, 110) for ic in (item.get("invalidation_conditions") or [])[:3])
                    if invs:
                        inv_part = f" | Invalidation: {invs}"
                verified_spread_bps = structured["global_xb"].get("us_th_policy_spread_bps")
                if verified_spread_bps is None:
                    verified_spread_bps = resolve_verified_us_th_policy_spread_bps(dash_d)
                clean_rat, clean_wnh = sanitize_policy_spread_copy(
                    str(item.get("rationale") or ""),
                    str(item.get("why_not_high") or ""),
                    verified_spread_bps,
                )
                wnh = clean_wnh.strip()
                wnh_part = (
                    f" | WhyNotHigh: {_clip(wnh, 140)}"
                    if (detailed and wnh and wnh != "-" and str(item.get("confidence") or "").lower() != "high")
                    else ""
                )
                rat_s = re.sub(r"\s{2,}", " ", re.sub(r"\s*\(\s*\)", "", clean_rat)).strip()
                lines.append(
                    f"  * {item.get('asset_class', '')} ({item.get('region', item.get('asset_bucket', ''))}): "
                    f"{item.get('stance', 'Neutral')}{tag_str} — {_clip(rat_s, r_clip)}{sd_part}{inv_part}{wnh_part}"
                )
    elif isinstance(alloc, dict) and alloc:
        lines.append("- Asset Allocation Stance: " + ", ".join(f"{k}={v}" for k, v in alloc.items()))

    sec = dash_d.get("sector_analysis")
    if isinstance(sec, dict) and sec:
        lines.append(
            f"- Sector Rotation ({sec.get('as_of_date', '')}): "
            f"{_clip(sec.get('summary_th') or sec.get('unavailable_reason') or '', 650 if detailed else 210)}"
        )
        if sec.get("watch_conditions"):
            wc_strs: List[str] = []
            wc_lim = 6 if detailed else 2
            wc_reason_clip = 220 if detailed else 75
            wc_item_clip = 220 if detailed else 95
            for w in (sec.get("watch_conditions") or [])[:wc_lim]:
                if isinstance(w, dict):
                    mref = str(w.get("metric_ref") or w.get("metric") or "").strip()
                    op = str(w.get("operator") or "").strip()
                    thresh = w.get("future_threshold")
                    unit = f" ({w.get('unit')})" if w.get("unit") else ""
                    reason = _clip(w.get("reason") or "", wc_reason_clip)
                    head = f"{mref} {op} {thresh}{unit}".strip()
                    wc_strs.append(f"{head}: {reason}" if reason else head)
                else:
                    wc_strs.append(_clip(w, wc_item_clip))
            if wc_strs:
                lines.append(f"  * Watch Conditions: {'; '.join(wc_strs)}")

    risks = dash_d.get("risk_scenarios")
    if isinstance(risks, list) and risks:
        lines.append("- Macro Risk Scenarios:")
        for rs in risks[:(8 if detailed else 3)]:
            if isinstance(rs, dict):
                mit_part = ""
                conf_part = f", Conf={rs.get('confidence')}" if rs.get("confidence") else ""
                if detailed:
                    if rs.get("hedge_size"):
                        mit_part += f" | Size={_clip(rs.get('hedge_size'), 90)}"
                    if rs.get("cost_or_tradeoff"):
                        mit_part += f" | Cost={_clip(rs.get('cost_or_tradeoff'), 120)}"
                    if rs.get("volume_threshold"):
                        mit_part += f" | VolThresh={_clip(rs.get('volume_threshold'), 110)}"
                    if rs.get("unwind_or_cover_condition"):
                        mit_part += f" | Unwind={_clip(rs.get('unwind_or_cover_condition'), 120)}"
                    mit_s = _clip(rs.get("mitigation_strategy") or "", 160)
                    ewi = [str(x) for x in (rs.get("early_warning_indicators") or [])[:3] if x]
                    rs_sd = [str(x).strip() for x in (rs.get("supporting_data") or [])[:3] if str(x).strip()]
                    if mit_s:
                        mit_part += f" | Mitigation={mit_s}"
                    if ewi:
                        mit_part += f" | EarlyWarn={', '.join(ewi)}"
                    if rs_sd:
                        mit_part += f" | Data={'; '.join(_clip(sd, 120) for sd in rs_sd)}"
                lines.append(
                    f"  * {rs.get('tail_risk', '')} (Prob={rs.get('probability')}, Impact={rs.get('impact')}{conf_part}) | "
                    f"Trigger={rs.get('trigger_to_activate', 'N/A')} | Hedge={', '.join(rs.get('hedge_instruments') or [])}{mit_part}"
                )

    th = dash_d.get("thailand_market_stance")
    th_s = structured["th"]
    if (isinstance(th, dict) and th) or any(th_s.get(k) is not None for k in ("pe_ratio", "yc_10y_2y_bps", "gold_bar_sell_thb")):
        th_dict = th if isinstance(th, dict) else {}
        gold_part = ""
        if th_s.get("gold_bar_sell_thb") is not None:
            pg_unit = f" {th_s.get('gold_unit') or 'THB'}"
            gold_t = f" [{th_s['gold_tag']}]" if (has_live and th_s.get("gold_tag")) else ""
            gold_part = f" | GoldBar={_fmt_num(th_s.get('gold_bar_sell_thb'))}{pg_unit}{gold_t}"
        sp_val = th_s.get("policy_spread_bps_effective")
        sp_lbl = "Spread(US-TH Policy)" if th_s.get("policy_spread_bps_live") is not None else "Spread(Policy)"
        yc_t = f" [{th_s['yc_tag']}]" if (has_live and th_s.get("yc_tag")) else ""
        set_t = f" [{th_s['set_source_tag']}]" if (has_live and th_s.get("set_source_tag")) else ""
        lines.append(
            f"- Thailand Stance:{set_t} PE={_fmt_num(th_s.get('pe_ratio'))}, PBV={_fmt_num(th_s.get('pbv_ratio'))}, DivYield={_fmt_num(th_s.get('dividend_yield_pct'), '%')} | "
            f"{sp_lbl}={_fmt_num(sp_val, 'bps')}, 10Y-2Y={_fmt_num(th_s.get('yc_10y_2y_bps'), 'bps')}{yc_t} | "
            f"Flows(M THB): Inst={_fmt_num(th_s.get('institution_net_mb'))}, Foreign={_fmt_num(th_s.get('foreign_net_mb'))}, Retail={_fmt_num(th_s.get('retail_net_mb'))} | Breadth: {th_s.get('breadth_sentiment') or 'N/A'}{gold_part}"
        )
        if th_dict.get("rationale"):
            verified_spread_bps = structured["global_xb"].get("us_th_policy_spread_bps")
            if verified_spread_bps is None:
                verified_spread_bps = resolve_verified_us_th_policy_spread_bps(dash_d)
            clean_th_rat, _ = sanitize_policy_spread_copy(
                str(th_dict.get("rationale") or ""),
                "",
                verified_spread_bps,
            )
            clean_th_rat = re.sub(r"\s{2,}", " ", re.sub(r"\s*\(\s*\)", "", clean_th_rat)).strip()
            lines.append(f"  * Thai Rationale: {_clip(clean_th_rat, 750 if detailed else 180)}")

    qna = dash_d.get("quant_narrative_alignment")
    div_note = dash_d.get("divergence_note")
    if qna is not None or (div_note and dash_d.get("conviction_rationale")):
        qna_parts: List[str] = []
        if qna is not None:
            qna_parts.append(f"Alignment={qna}")
        if div_note and (dash_d.get("conviction_rationale") or qna is not None):
            qna_parts.append(_clip(div_note, 500 if detailed else 180))
        if qna_parts:
            lines.append("- Quant-Narrative Alignment: " + " | ".join(qna_parts))

    # Strict Country-Separated Hard Data & Live Observables (US / TH / EU / JP / CN / IN / Other BIS / Global-XB)
    if country_lines:
        lines.extend(country_lines)

    # Supporting Key Assumptions, Regional, Themes, Pair Trades, Evidence, Remaining Key Indicators & Macro News References
    assumptions = dash_d.get("key_assumptions")
    if isinstance(assumptions, list) and assumptions:
        lines.append(
            "- Key Macro Assumptions: "
            + " | ".join(_clip(a, 280 if detailed else 110) for a in assumptions[:(8 if detailed else 3)])
        )

    reg = dash_d.get("regional_assessments")
    if isinstance(reg, dict) and reg:
        priority_regions = ["United States", "Thailand", "Euro Area", "China", "Japan", "India"]
        ordered_regs = [r for r in priority_regions if r in reg] + [r for r in reg if r not in priority_regions]
        active_regs: List[Tuple[str, Dict[str, Any]]] = []
        empty_regs: List[str] = []
        for rname in ordered_regs:
            rv = reg.get(rname)
            if not isinstance(rv, dict):
                continue
            st_s = str(rv.get("economic_state") or "").strip().lower()
            has_score = any(rv.get(k) is not None for k in ("growth_score", "inflation_score", "monetary_score"))
            if (st_s and st_s not in ("unknown", "n/a")) or has_score:
                active_regs.append((rname, rv))
            else:
                empty_regs.append(rname)
        target_active = active_regs if detailed else active_regs[:6]
        if target_active or empty_regs:
            lines.append("- Regional Macro States: [Region|State|Growth|Infl|Mon|Conf]")
            for rname, rv in target_active:
                lines.append(
                    f"  {rname}|{rv.get('economic_state', 'N/A')}|{_fmt_num(rv.get('growth_score'))}|"
                    f"{_fmt_num(rv.get('inflation_score'))}|{_fmt_num(rv.get('monetary_score'))}|{_fmt_num(rv.get('confidence'))}"
                )
            if empty_regs:
                lines.append(f"  (No verified regime-score snapshot yet: {', '.join(empty_regs)})")

    themes = dash_d.get("focus_themes")
    if isinstance(themes, list) and themes:
        lines.append(
            "- Focus Themes: "
            + " | ".join(_clip(t, 280 if detailed else 95) for t in themes[:(8 if detailed else 3)])
        )

    pairs = dash_d.get("pair_trades")
    if isinstance(pairs, list) and pairs:
        lines.append("- Tactical Pair Trades:")
        for pt in pairs[:(8 if detailed else 2)]:
            if isinstance(pt, dict):
                pt_meta_parts: List[str] = []
                if pt.get("time_horizon"):
                    pt_meta_parts.append(str(pt.get("time_horizon")))
                if pt.get("confidence"):
                    pt_meta_parts.append(f"Conf={pt.get('confidence')}")
                if detailed and pt.get("sizing_guidance"):
                    pt_meta_parts.append(f"Size={pt.get('sizing_guidance')}")
                pt_meta = f" ({', '.join(pt_meta_parts)})" if pt_meta_parts else ""
                pt_extra = ""
                if detailed:
                    for lbl, pkey, clip_n in (
                        ("Proxy", "instrument_proxy", 90),
                        ("HedgeRatio", "hedge_ratio", 80),
                        ("FX", "fx_handling", 80),
                        ("Entry", "entry_trigger", 110),
                        ("SL", "stop_loss_trigger", 90),
                        ("Target", "target_gain_or_rebalance", 90),
                        ("MaxDD", "max_drawdown_limit", 80),
                        ("Review", "review_frequency", 60),
                    ):
                        val_s = _clip(pt.get(pkey) or "", clip_n)
                        if val_s:
                            pt_extra += f" | {lbl}={val_s}"
                    cat_s = _clip(pt.get("catalyst") or "", 140)
                    rsk_s = _clip(pt.get("risk") or "", 140)
                    if cat_s:
                        pt_extra += f" | Catalyst: {cat_s}"
                    if rsk_s:
                        pt_extra += f" | Risk: {rsk_s}"
                    pt_sd = [str(x).strip() for x in (pt.get("supporting_data") or [])[:3] if str(x).strip()]
                    if pt_sd:
                        pt_extra += f" | Data: {'; '.join(_clip(sd, 120) for sd in pt_sd)}"
                lines.append(
                    f"  * Long {pt.get('long_leg')} vs Short {pt.get('short_leg')}{pt_meta}: "
                    f"{_clip(pt.get('thesis', ''), 280 if detailed else 120)}{pt_extra}"
                )

    ev_list = dash_d.get("regime_evidence")
    if isinstance(ev_list, list) and ev_list:
        lines.append("- Regime Evidence:")
        for ev in ev_list[:(10 if detailed else 4)]:
            if isinstance(ev, dict):
                ev_conf = f" [Conf={ev.get('confidence')}]" if ev.get("confidence") else ""
                conflict = f" [Conflict: {_clip(ev.get('conflict'), 200 if detailed else 80)}]" if ev.get("conflict") else ""
                ev_txt = _clip(ev.get("evidence") or "", 300 if detailed else 130)
                lines.append(f"  * {ev.get('dimension', '')}: {ev.get('signal', '')}{ev_conf} ({ev_txt}){conflict}")

    indics = dash_d.get("dashboard_indicators")
    consumed_idx = structured.get("consumed_indicator_indices") or set()
    if isinstance(indics, list) and indics:
        key_indics = []
        ind_lim = 60 if detailed else 24
        lbl_clip = 90 if detailed else 44
        for idx, ind in enumerate(indics[:ind_lim]):
            if idx in consumed_idx:
                continue
            if isinstance(ind, dict):
                lbl = _clip(ind.get("label") or ind.get("series_key") or ind.get("indicator_id"), lbl_clip)
                disp = ind.get("display_value") or ind.get("value")
                stale = " [STALE]" if ind.get("stale_reason") else ""
                key_indics.append(f"{lbl}={disp}{stale}")
        if key_indics:
            lines.append("- Key Macro Indicators: " + " | ".join(key_indics))

    if detailed:
        refs = [r for r in (dash_d.get("report_references") or []) if isinstance(r, dict)]
        if refs:
            _generic_stubs = {"ข่าวเศรษฐกิจมหภาคที่ใช้ประกอบการประเมินรอบนี้"}
            stub_count = sum(1 for r in refs[:8] if str(r.get("summary") or "").strip() in _generic_stubs)
            lines.append("- Macro News & Media References:")
            for r in refs[:8]:
                kind = str(r.get("kind") or "ref").upper()
                title = _clip(r.get("title") or r.get("thai_headline") or "", 180)
                pub = str(r.get("publisher") or r.get("source") or "").strip()
                age_txt = f"{r.get('age_hours')}h ago" if r.get("age_hours") is not None else ""
                stale_tag = " [STALE]" if r.get("is_stale") else ""
                pub_meta = ", ".join(x for x in (pub, age_txt) if x)
                pub_tag = f" ({pub_meta})" if pub_meta else ""
                raw_sum = str(r.get("summary") or "").strip()
                r_sum = "" if (stub_count > 1 and raw_sum in _generic_stubs) else _clip(raw_sum, 160)
                sum_part = f": {r_sum}" if r_sum else ""
                if title:
                    lines.append(f"  * [{kind}]{stale_tag} {title}{pub_tag}{sum_part}")

    if isinstance(sec, dict):
        if sec.get("analysis_status"):
            lines.append(f"- Sector Analysis Status: {sec.get('analysis_status')}")
        f_claims = [str(x) for x in (sec.get("fact_claims") or []) if x]
        if f_claims:
            lines.append("- Sector Fact Claims: " + " | ".join(_clip(fc, 150 if detailed else 110) for fc in f_claims[:(10 if detailed else 4)]))
        res_m = sec.get("resolved_metrics")
        if isinstance(res_m, list) and res_m:
            rm_strs = []
            for rm in res_m[:(10 if detailed else 4)]:
                if isinstance(rm, dict):
                    rm_strs.append(
                        f"{rm.get('metric_name') or rm.get('key') or 'metric'}={rm.get('value')}{rm.get('unit', '')}"
                    )
                else:
                    rm_strs.append(_clip(rm, 90))
            if rm_strs:
                lines.append("- Sector Resolved Metrics: " + " | ".join(rm_strs))
        elif isinstance(res_m, dict) and res_m:
            lines.append("- Sector Resolved Metrics: " + " | ".join(f"{k}={v}" for k, v in list(res_m.items())[:(10 if detailed else 5)]))
        sec_warns = [str(x) for x in (sec.get("validation_warnings") or []) if x]
        if sec_warns:
            lines.append("- Sector Validation Warnings: " + ", ".join(_clip(w, 120) for w in sec_warns[:(6 if detailed else 3)]))

    s_ev = dash_d.get("strategy_report_evidence")
    if isinstance(s_ev, list) and s_ev:
        ev_parts: List[str] = []
        for item in s_ev[:(8 if detailed else 3)]:
            if isinstance(item, dict):
                cl = _clip(item.get("claim") or item.get("summary") or "", 190 if detailed else 110)
                src = str(item.get("source") or "").strip()
                if cl:
                    ev_parts.append(f"{cl} [{src}]" if src else cl)
            elif item:
                ev_parts.append(_clip(item, 190 if detailed else 110))
        if ev_parts:
            lines.append("- Strategy Vault Evidence: " + " | ".join(ev_parts))
    elif isinstance(s_ev, dict) and s_ev:
        c_hash = str(s_ev.get("content_hash") or "")[:12]
        lines.append(
            f"- Strategy Vault Evidence: Note={s_ev.get('note_id', 'N/A')} | "
            f"Path={s_ev.get('relative_path', 'N/A')}" + (f" | Hash={c_hash}" if c_hash else "")
        )
    ts_notes = [str(n) for n in (dash_d.get("data_timestamp_notes") or []) if n]
    if ts_notes:
        lines.append("- Data Timestamp Notes: " + "; ".join(_clip(n, 160 if detailed else 95) for n in ts_notes[:(5 if detailed else 2)]))

    return "\n".join(lines)
