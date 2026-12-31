"""The economy country by country, from the saved snapshot and the live sources; countries are never mixed."""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Tuple

from application.roundtable.macro_figures import MacroFigures, _parse_dec_value


def _us_economy(live_us: Dict[str, Any], figures: MacroFigures) -> Dict[str, Any]:
    """Growth, prices, the policy rate and the yield curve."""
    us: Dict[str, Any] = {}
    us["real_gdp_yoy"] = figures.pick(substrings=("_gdpc1_",))
    us["indpro_yoy"] = figures.pick(substrings=("_indpro_",))
    us["retail_sales_yoy"] = figures.pick(substrings=("_rsafs_",))
    us["unemployment_pct"] = figures.pick(substrings=("_unrate_",))
    us["consumer_sentiment"] = figures.pick(substrings=("_umcsent_",))
    us["core_pce_yoy"] = figures.pick(substrings=("_pcepilfe_",))
    us["pce_yoy"] = figures.pick(substrings=("_pcepi_",), exclude_substrings=("pcepilfe",))
    us["cpi_yoy"] = figures.pick(substrings=("_cpiaucsl_",))  # US CPI ONLY, respects is_valid
    us["ppi_yoy"] = figures.pick(substrings=("_ppiaco_",))
    us["breakeven_10y"] = figures.pick(substrings=("_t10yie_",))
    us["tips_10y"] = figures.pick(substrings=("_dfii10_",))

    # Fed Funds: prefer live BIS US -> fallback obs_us_policy_rate_bis -> FEDFUNDS
    figures.mark_used(("_fedfunds_", "obs_us_policy_rate_bis"))
    if "US" in figures.bis_rates and figures.bis_rates["US"].get("rate_value") is not None:
        us["fed_funds_pct"] = _parse_dec_value(figures.bis_rates["US"].get("rate_value"))
        us["fed_funds_tag"] = f"LIVE BIS {figures.bis_rates['US'].get('effective_date') or figures.bis_as_of}".strip()
    else:
        us["fed_funds_pct"] = figures.pick(exact_ids=("obs_us_policy_rate_bis",), substrings=("_fedfunds_",))
        us["fed_funds_tag"] = f"Snapshot {figures.snap_date}" if figures.snap_date else ""

    # US Treasury Yield Curve: prefer live Treasury.gov -> fallback registry/indicators
    figures.mark_used(("_tnx_", "_irx_", "_fvx_", "_tyx_", "_dgs2_", "_t10y2y_", "obs_ust_", "obs_spread_us_"))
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
        us["yc_3m"] = figures.pick(exact_ids=("obs_ust_3m_yield",), substrings=("_irx_",))
        us["yc_2y"] = figures.pick(exact_ids=("obs_ust_2y_yield",), substrings=("_dgs2_",))
        us["yc_10y"] = figures.pick(exact_ids=("obs_ust_10y_yield",), substrings=("_tnx_",))
        us["yc_30y"] = figures.pick(exact_ids=("obs_ust_30_yr_yield",), substrings=("_tyx_",))
        sp_bps, _ = figures.registry(exact_ids=("obs_spread_us_10y_2y_bps",))
        if sp_bps is None:
            sp_pct = figures.pick(exact_ids=("obs_spread_us_10y_2y",), substrings=("_t10y2y_",))
            if sp_pct is not None:
                sp_bps = (sp_pct * Decimal("100")).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
        us["yc_10y_2y_bps"] = sp_bps
        us["yc_10y_3m_bps"], _ = figures.registry(exact_ids=("obs_spread_us_10y_3m_bps",))
        us["yc_tag"] = f"Snapshot {figures.snap_date}" if figures.snap_date else ""
    return us


def _add_us_markets(live_us: Dict[str, Any], figures: MacroFigures, us: Dict[str, Any]) -> None:
    # Pro Institutional Vitals (US HY OAS — strictly NEVER HYG ETF, plus S&P 500 ERP & Fwd EY)
    hy_oas_dec, _ = figures.registry(
        exact_ids=("obs_hy_spread",),
        substrings=("bamlh0a0hym2", "hy_oas"),
        exclude_substrings=("hyg", "etf", "ratio"),
        exclude_units=("usd", "$", "ratio", "shares"),
    )
    us["hy_oas_pct"] = hy_oas_dec
    us["baa_spread_pct"], _ = figures.registry(substrings=("_baa10y_",))
    us["sp500_erp_pct"] = figures.pick(exact_ids=("obs_erp_gspc",))
    us["sp500_fwd_ey_pct"] = figures.pick(exact_ids=("obs_ey_gspc",))
    us["sp500"] = figures.pick(substrings=("_gspc_",), exclude_substrings=("obs_erp_", "obs_ey_"))
    us["ndx"] = figures.pick(substrings=("_ndx_",))
    us["rut"] = figures.pick(substrings=("_rut_",))
    us["vix"] = figures.pick(substrings=("_vix_",))
    us["nfci"] = figures.pick(substrings=("_nfci_",))
    us["qqq_spy"] = figures.pick(exact_ids=("obs_pair_qqq_spy",))
    us["hyg_lqd"] = figures.pick(exact_ids=("obs_ratio_hyg_lqd",))

    # OFR Financial Stress Index: prefer live -> fallback registry/indicator
    figures.mark_used(("obs_ofr_financial_stress",))
    live_fsi = live_us.get("financial_stress") if isinstance(live_us.get("financial_stress"), dict) else None
    if live_fsi and live_fsi.get("fsi_value") is not None:
        us["ofr_fsi"] = _parse_dec_value(live_fsi.get("fsi_value"))
        us["ofr_regime"] = str(live_fsi.get("regime") or "").strip()
        fsi_dt = str(live_fsi.get("as_of_date") or "").strip()
        us["ofr_tag"] = f"{'STALE' if live_fsi.get('is_stale') else 'LIVE'} {fsi_dt}".strip()
    else:
        us["ofr_fsi"] = figures.pick(exact_ids=("obs_ofr_financial_stress",))
        us["ofr_regime"] = ""
        us["ofr_tag"] = f"Snapshot {figures.snap_date}" if figures.snap_date else ""


def _add_us_debt(live_us: Dict[str, Any], figures: MacroFigures, us: Dict[str, Any]) -> None:
    """The national debt, the last auctions and the sector rotation."""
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
        us["national_debt_trillion"], _ = figures.registry(exact_ids=("obs_us_national_debt_trillion",))
        us["national_debt_tag"] = f"Snapshot {figures.snap_date}" if figures.snap_date else ""

    # US Treasury Auctions (10Y Note & 13W Bill): prefer live -> fallback registry
    live_a10 = live_us.get("auction_10y_note") if isinstance(live_us.get("auction_10y_note"), dict) else None
    # A stale live auction (source lagging its auction cadence) must not be shown as
    # current; the registry fallback only returns valid observables.
    if live_a10 and live_a10.get("bid_to_cover") is not None and not live_a10.get("is_stale"):
        us["auction_10y_btc"] = _parse_dec_value(live_a10.get("bid_to_cover"))
        us["auction_10y_yield"] = _parse_dec_value(live_a10.get("high_yield"))
        us["auction_10y_date"] = str(live_a10.get("latest_auction_date") or "").strip()
    else:
        us["auction_10y_btc"], _ = figures.registry(exact_ids=("obs_treasury_auction_bid_to_cover_10y",))

    live_a13 = live_us.get("auction_13w_bill") if isinstance(live_us.get("auction_13w_bill"), dict) else None
    if live_a13 and live_a13.get("bid_to_cover") is not None and not live_a13.get("is_stale"):
        us["auction_13w_btc"] = _parse_dec_value(live_a13.get("bid_to_cover"))
        us["auction_13w_rate"] = _parse_dec_value(live_a13.get("high_investment_rate"))
        us["auction_13w_date"] = str(live_a13.get("latest_auction_date") or "").strip()
    else:
        us["auction_13w_btc"], _ = figures.registry(exact_ids=("obs_treasury_auction_bid_to_cover_13w",))

    # US Live Sector Rotation
    live_sr = live_us.get("sector_rotation") if isinstance(live_us.get("sector_rotation"), dict) else None
    if live_sr and isinstance(live_sr.get("quadrants"), dict) and any(live_sr["quadrants"].values()):
        us["sector_rotation"] = live_sr


def _thai_economy(
    live_th: Dict[str, Any], figures: MacroFigures, th: Dict[str, Any], th_stance: Dict[str, Any],
) -> None:
    """Growth, prices, the policy rate, the yield curve and public debt."""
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
        val, item = figures.registry(exact_ids=(reg_id,), allow_invalid=include_stale)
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
    if "TH" in figures.bis_rates and figures.bis_rates["TH"].get("rate_value") is not None:
        th["bot_rate_pct"] = _parse_dec_value(figures.bis_rates["TH"].get("rate_value"))
        th["bot_rate_tag"] = f"LIVE BIS {figures.bis_rates['TH'].get('effective_date') or figures.bis_as_of}".strip()
    else:
        bot_v, bot_p, _ = _th_hd_pick("TH_POLICY_RATE", "obs_thai_policy_rate_bis")
        if bot_v is None:
            bot_v, _ = figures.registry(exact_ids=("obs_thai_policy_rate_bot",))
        th["bot_rate_pct"] = bot_v
        th["bot_rate_tag"] = bot_p or (f"Snapshot {figures.snap_date}" if figures.snap_date else "")

    # ThaiBMA Yield Curve: live -> registry -> AI stance spread
    live_th_yc = live_th.get("yield_curve") if isinstance(live_th.get("yield_curve"), dict) else None
    if live_th_yc and any(live_th_yc.get(k) is not None for k in ("y2", "y10", "spread_10y_2y_bps")):
        th["yc_2y"] = _parse_dec_value(live_th_yc.get("y2"))
        th["yc_10y"] = _parse_dec_value(live_th_yc.get("y10"))
        th["yc_10y_2y_bps"] = _parse_dec_value(live_th_yc.get("spread_10y_2y_bps"))
        th_yc_dt = str(live_th_yc.get("observation_date") or "").strip()
        th["yc_tag"] = f"{'STALE' if live_th_yc.get('is_stale') else 'LIVE'} {th_yc_dt}".strip()
    else:
        th["yc_2y"], _ = figures.registry(exact_ids=("obs_th_gov_yield_2y",))
        th["yc_10y"], _ = figures.registry(exact_ids=("obs_th_gov_yield_10y",))
        sp_th, _ = figures.registry(exact_ids=("obs_th_gov_10y_2y_spread",))
        th["yc_10y_2y_bps"] = sp_th if sp_th is not None else _parse_dec_value(th_stance.get("yield_curve_spread_10y_2y_bps"))
        th["yc_tag"] = f"Snapshot {figures.snap_date}" if figures.snap_date else ""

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
            th["debt_tag"] = (f"STALE/VAULT {d_per}" if d_stale else f"Snapshot {d_per or figures.snap_date}").strip()
        tot_d_mil, _ = figures.registry(exact_ids=("obs_th_public_debt_mof",), allow_invalid=True)
        if tot_d_mil is not None:
            th["total_debt_thb"] = tot_d_mil * Decimal("1000000")


def _add_thai_market(
    live_d: Dict[str, Any], live_th: Dict[str, Any], figures: MacroFigures, th: Dict[str, Any],
    th_val_snap: Dict[str, Any], th_flow_snap: Dict[str, Any], th_breadth_snap: Dict[str, Any],
    th_gold_snap: Dict[str, Any],
) -> None:
    # SET Index, Valuation, Breadth & Investor Flows (live Settrade -> AI snapshot explicitly tagged)
    figures.mark_used(
        ("obs_set_", "obs_gta_gold", "_set_bk_")
    )
    th["set_index"] = figures.pick(substrings=("_set_bk_",))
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
            th["pe_ratio"] = figures.pick(exact_ids=("obs_set_valuation_pe",))
        th["pbv_ratio"] = _parse_dec_value(th_val_snap.get("pbv_ratio"))
        if th["pbv_ratio"] is None:
            th["pbv_ratio"] = figures.pick(exact_ids=("obs_set_valuation_pbv",))
        th["dividend_yield_pct"] = _parse_dec_value(th_val_snap.get("dividend_yield"))
        if th["dividend_yield_pct"] is None:
            th["dividend_yield_pct"] = figures.pick(exact_ids=("obs_set_valuation_dividend_yield",))
        if live_d and not has_live_set:
            th["set_source_tag"] = f"Snapshot {figures.snap_date} — Settrade live unavailable".strip()
        else:
            th["set_source_tag"] = f"Snapshot {figures.snap_date}".strip() if figures.snap_date else ""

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
            th["ad_ratio"] = figures.pick(exact_ids=("obs_set_advance_decline_ratio",))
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
            th["foreign_net_mb"] = figures.pick(exact_ids=("obs_set_flow_foreign",))
        th["institution_net_mb"] = _parse_dec_value(th_flow_snap.get("institution_net_mb"))
        if th["institution_net_mb"] is None:
            th["institution_net_mb"] = figures.pick(exact_ids=("obs_set_flow_institution",))
        th["prop_net_mb"] = _parse_dec_value(th_flow_snap.get("prop_net_mb"))
        if th["prop_net_mb"] is None:
            th["prop_net_mb"] = figures.pick(exact_ids=("obs_set_flow_prop",))
        th["retail_net_mb"] = _parse_dec_value(th_flow_snap.get("retail_net_mb"))
        if th["retail_net_mb"] is None:
            th["retail_net_mb"] = figures.pick(exact_ids=("obs_set_flow_retail",))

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
            th["gold_bar_sell_thb"] = figures.pick(exact_ids=("obs_gta_gold_bar_sell",))
        th["gold_unit"] = str(th_gold_snap.get("unit") or "THB").strip()
        th["gold_tag"] = f"Snapshot {figures.snap_date}" if figures.snap_date else ""


def _add_policy_rate_gap(
    figures: MacroFigures, us: Dict[str, Any], th: Dict[str, Any], th_stance: Dict[str, Any],
) -> None:
    # Policy Spread (US Fed vs TH BOT): keep AI snapshot value for legacy tests when no live BIS override
    figures.mark_used(("obs_diff_us_th_policy_rate",))
    if us.get("fed_funds_pct") is not None and th.get("bot_rate_pct") is not None and ("US" in figures.bis_rates and "TH" in figures.bis_rates):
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
            th["policy_spread_bps_effective"] = figures.pick(
                exact_ids=("obs_diff_us_th_policy_rate_bis", "obs_diff_us_th_policy_rate")
            )


def _euro_area(figures: MacroFigures) -> Dict[str, Any]:
    eu: Dict[str, Any] = {}
    eu["real_gdp_yoy"] = figures.pick(substrings=("_clvmnacscab1gqea19_",))
    eu["cpi_yoy"] = figures.pick(substrings=("_cp0000ez19m086nest_",))
    if "XM" in figures.bis_rates and figures.bis_rates["XM"].get("rate_value") is not None:
        eu["ecb_rate_pct"] = _parse_dec_value(figures.bis_rates["XM"].get("rate_value"))
        eu["ecb_tag"] = f"LIVE BIS {figures.bis_rates['XM'].get('effective_date') or figures.bis_as_of}".strip()
    else:
        eu["ecb_rate_pct"] = figures.pick(exact_ids=("obs_xm_policy_rate_bis",), substrings=("_ecbdfr_",))
        eu["ecb_tag"] = f"Snapshot {figures.snap_date}" if figures.snap_date else ""
    eu["eur_usd"] = figures.pick(substrings=("_eurusd_x_",))
    eu["vgk"] = figures.pick(substrings=("_vgk_",))
    eu["spy_vgk"] = figures.pick(exact_ids=("obs_pair_spy_vgk",))
    return eu


def _japan(figures: MacroFigures) -> Dict[str, Any]:
    jp: Dict[str, Any] = {}
    jp["real_gdp_yoy"] = figures.pick(substrings=("_jpnrgdpexp_",))
    jp["cpi_yoy"] = figures.pick(substrings=("_jpncpiallminmei_",))
    if "JP" in figures.bis_rates and figures.bis_rates["JP"].get("rate_value") is not None:
        jp["boj_rate_pct"] = _parse_dec_value(figures.bis_rates["JP"].get("rate_value"))
        jp["boj_tag"] = f"LIVE BIS {figures.bis_rates['JP'].get('effective_date') or figures.bis_as_of}".strip()
    else:
        jp["boj_rate_pct"] = figures.pick(exact_ids=("obs_jp_policy_rate_bis",), substrings=("_intdsrjpm193n_",))
        jp["boj_tag"] = f"Snapshot {figures.snap_date}" if figures.snap_date else ""
    jp["usd_jpy"] = figures.pick(substrings=("_usdjpy_x_",))
    jp["ewj"] = figures.pick(substrings=("_ewj_",))
    return jp


def _china(figures: MacroFigures) -> Dict[str, Any]:
    cn: Dict[str, Any] = {}
    cn["real_gdp_yoy"] = figures.pick(substrings=("_ngdprxdccna_",))
    cn["cpi_yoy"] = figures.pick(substrings=("_chncpiallminmei_",))
    if "CN" in figures.bis_rates and figures.bis_rates["CN"].get("rate_value") is not None:
        cn["pboc_rate_pct"] = _parse_dec_value(figures.bis_rates["CN"].get("rate_value"))
        cn["pboc_tag"] = f"LIVE BIS {figures.bis_rates['CN'].get('effective_date') or figures.bis_as_of}".strip()
    else:
        cn["pboc_rate_pct"] = figures.pick(exact_ids=("obs_cn_policy_rate_bis",), substrings=("_intdsrcnm193n_",))
        cn["pboc_tag"] = f"Snapshot {figures.snap_date}" if figures.snap_date else ""
    cn["usd_cny"] = figures.pick(substrings=("_usdcny_x_",))
    cn["mchi"] = figures.pick(substrings=("_mchi_",))
    return cn


def _india(figures: MacroFigures) -> Dict[str, Any]:
    ind: Dict[str, Any] = {}
    ind["real_gdp_yoy"] = figures.pick(substrings=("_ngdprnsaxdcinq_",))
    ind["cpi_yoy"] = figures.pick(substrings=("_indcpiallminmei_",))
    if "IN" in figures.bis_rates and figures.bis_rates["IN"].get("rate_value") is not None:
        ind["rbi_rate_pct"] = _parse_dec_value(figures.bis_rates["IN"].get("rate_value"))
        ind["rbi_tag"] = f"LIVE BIS {figures.bis_rates['IN'].get('effective_date') or figures.bis_as_of}".strip()
    else:
        ind["rbi_rate_pct"] = figures.pick(exact_ids=("obs_in_policy_rate_bis",), substrings=("_intdsrinm193n_",))
        ind["rbi_tag"] = f"Snapshot {figures.snap_date}" if figures.snap_date else ""
    ind["inda"] = figures.pick(substrings=("_inda_",))
    return ind


def _other_countries(figures: MacroFigures) -> Dict[str, Dict[str, Any]]:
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
        if cc in figures.bis_rates and figures.bis_rates[cc].get("rate_value") is not None:
            rate_v = _parse_dec_value(figures.bis_rates[cc].get("rate_value"))
        else:
            rate_v, _ = figures.registry(exact_ids=(reg_oid,))
        if rate_v is not None:
            other_countries[cc] = {"label": cb_short, "policy_rate_pct": rate_v}

    br_gdp = figures.pick(substrings=("_ngdprsaxdcbrq_",))
    br_rate = figures.pick(substrings=("_intdsrbrm193n_",))
    if br_gdp is not None or br_rate is not None:
        other_countries["BR"] = {"label": "BR Brazil", "real_gdp_yoy": br_gdp, "policy_rate_pct": br_rate}
    return other_countries


def _global_markets(
    live_global: Dict[str, Any], figures: MacroFigures, us: Dict[str, Any], th: Dict[str, Any],
) -> Dict[str, Any]:
    """Currencies, commodities, crypto and the pairs across assets."""
    gxb: Dict[str, Any] = {}
    gxb["usd_thb"] = figures.pick(substrings=("_thb_x_",))
    if us.get("fed_funds_pct") is not None and th.get("bot_rate_pct") is not None:
        gxb["us_th_policy_spread_bps"] = ((us["fed_funds_pct"] - th["bot_rate_pct"]) * Decimal("100")).quantize(
            Decimal("0.1"), rounding=ROUND_HALF_UP
        )
    elif th.get("policy_spread_bps_effective") is not None and th.get("policy_spread_bps_raw") is None:
        gxb["us_th_policy_spread_bps"] = th["policy_spread_bps_effective"]

    gxb["dxy"] = figures.pick(substrings=("_dx_y_nyb_",))
    gxb["broad_usd"] = figures.pick(substrings=("_dtwexbgs_",))
    gxb["gold_futures_usd"] = figures.pick(substrings=("_gc_f_",))
    gxb["wti_oil_usd"] = figures.pick(substrings=("_cl_f_",))
    gxb["copper_usd"] = figures.pick(substrings=("_hg_f_",))
    gxb["natgas_usd"] = figures.pick(substrings=("_ng_f_",))

    # Gold COT
    live_cot = live_global.get("gold_cot") if isinstance(live_global.get("gold_cot"), dict) else None
    if live_cot and live_cot.get("net_managed_money") is not None:
        gxb["gold_cot_net_mm"] = _parse_dec_value(live_cot.get("net_managed_money"))
        gxb["gold_cot_pct_52w"] = _parse_dec_value(live_cot.get("percentile_52w"))
        gxb["gold_cot_date"] = str(live_cot.get("as_of_date") or "").strip()
        gxb["gold_cot_tag"] = f"{'STALE' if live_cot.get('is_stale') else 'LIVE'} {gxb['gold_cot_date']}".strip()
    else:
        gxb["gold_cot_net_mm"], _ = figures.registry(exact_ids=("obs_cftc_gold_net_managed_money",))
        gxb["gold_cot_tag"] = f"Snapshot {figures.snap_date}" if figures.snap_date else ""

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
            v, _ = figures.registry(exact_ids=(oid,))
            if v is not None:
                cvol_map[sym] = {"iv": v}
        if cvol_map and figures.snap_date:
            gxb["cvol_tag"] = f"Snapshot {figures.snap_date}"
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
        gxb["btc_usd"] = figures.pick(substrings=("_btc_usd_",))
        gxb["btc_gold_ratio"], _ = figures.registry(exact_ids=("obs_crypto_btc_gold_ratio",))
        st_b, _ = figures.registry(exact_ids=("obs_crypto_stablecoin_supply_usd_b",))
        if st_b is not None:
            gxb["stablecoin_total_usd"] = st_b * Decimal("1000000000")
        gxb["stablecoin_30d_pct"], _ = figures.registry(exact_ids=("obs_crypto_stablecoin_supply_growth_30d",))
        etf_m, etf_entry = figures.registry(exact_ids=("obs_crypto_etf_daily_net_inflow_m",))
        if etf_m is not None:
            gxb["etf_daily_inflow_usd"] = etf_m * Decimal("1000000")
            if isinstance(etf_entry, dict):
                etf_meta = etf_entry.get("metadata") if isinstance(etf_entry.get("metadata"), dict) else {}
                gxb["etf_report_date"] = str(etf_entry.get("observed_at") or "").strip()
                gxb["etf_source"] = str(etf_meta.get("etf_source") or "").strip()
                gxb["etf_is_partial"] = bool(etf_meta.get("is_partial"))
                gxb["etf_completeness_notes"] = str(etf_meta.get("completeness_notes") or "").strip()
        if any(gxb.get(k) is not None for k in ("btc_usd", "stablecoin_total_usd", "etf_daily_inflow_usd")) and figures.snap_date:
            gxb["crypto_tag"] = f"Snapshot {figures.snap_date}"

    gxb["gld_spy"] = figures.pick(exact_ids=("obs_pair_gld_spy",))
    gxb["corr_spy_gld"] = figures.pick(exact_ids=("obs_corr_spy_gld_60d",))
    gxb["corr_spy_tlt"] = figures.pick(exact_ids=("obs_corr_spy_tlt_60d",))
    gxb["corr_spy_uup"] = figures.pick(exact_ids=("obs_corr_spy_uup_60d",))
    gxb["eem"] = figures.pick(substrings=("_eem_",))
    gxb["epp"] = figures.pick(substrings=("_epp_",))
    gxb["ilf"] = figures.pick(substrings=("_ilf_",))
    return gxb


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
    figures = MacroFigures(dash_d, live_cb)

    # =========================================================================
    # 1. UNITED STATES (US)
    # =========================================================================
    us = _us_economy(live_us, figures)
    _add_us_markets(live_us, figures, us)
    _add_us_debt(live_us, figures, us)

    # =========================================================================
    # 2. THAILAND (TH)
    # =========================================================================
    th: Dict[str, Any] = {}
    th_stance = dash_d.get("thailand_market_stance") if isinstance(dash_d.get("thailand_market_stance"), dict) else {}
    th_val_snap = th_stance.get("valuation") if isinstance(th_stance.get("valuation"), dict) else {}
    th_flow_snap = th_stance.get("investor_flow") if isinstance(th_stance.get("investor_flow"), dict) else {}
    th_breadth_snap = th_stance.get("market_breadth") if isinstance(th_stance.get("market_breadth"), dict) else {}
    th_gold_snap = th_stance.get("physical_gold") if isinstance(th_stance.get("physical_gold"), dict) else {}

    _thai_economy(live_th, figures, th, th_stance)
    _add_thai_market(live_d, live_th, figures, th, th_val_snap, th_flow_snap, th_breadth_snap, th_gold_snap)
    _add_policy_rate_gap(figures, us, th, th_stance)

    # =========================================================================
    # 3. EURO AREA (EU / XM)
    # =========================================================================
    eu = _euro_area(figures)

    # =========================================================================
    # 4. JAPAN (JP), CHINA (CN), INDIA (IN) & OTHER COUNTRIES (UK/AU/KR/ASEAN/BR)
    # =========================================================================
    jp = _japan(figures)
    cn = _china(figures)
    ind = _india(figures)
    other_countries = _other_countries(figures)

    # =========================================================================
    # 5. GLOBAL & CROSS-BORDER (FX, Commodities, Gold COT, Vol, Crypto Liquidity)
    # =========================================================================
    gxb = _global_markets(live_global, figures, us, th)

    return {
        "us": us,
        "th": th,
        "eu": eu,
        "jp": jp,
        "cn": cn,
        "in": ind,
        "other_countries": other_countries,
        "global_xb": gxb,
        "consumed_indicator_indices": figures.used_indicators,
        "has_live_observables": bool(live_d),
        "bis_as_of": figures.bis_as_of,
        "snapshot_date": figures.snap_date,
    }
