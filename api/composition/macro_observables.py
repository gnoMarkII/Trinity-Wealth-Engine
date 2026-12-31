"""The economy as it is now, for the roundtable, and the same feeds fetched ahead for NotebookLM."""
from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Tuple

from api.composition.entrance import wiring


# What the reader of the economy gets of each place, in this order.
_PLACES = {
    "us": ("yield_curve", "financial_stress", "sector_rotation", "auction_10y_note", "auction_13w_bill", "national_debt"),
    "th": ("hard_data", "yield_curve", "public_debt", "retail_gold", "set_flow", "set_breadth", "set_valuation"),
    "global": ("crypto_liquidity", "gold_cot", "commodity_vol"),
}


def _read_live_macro_observables() -> Optional[Dict[str, Any]]:
    """Fail-open parallel loader for live country-separated Macro observables.

    Aggregates live US, Thailand, EU/Global BIS central-bank, and Cross-Border
    market observables from Terminal V2, Thai Hard Data, and Sector Rotation
    services so @Macro Roundtable briefings stay synchronized with Macro Cockpit.
    Never raises and enforces a bounded wall-clock wait so slow upstreams cannot
    stall debate assembly.
    """
    v2, v1 = _market_services()
    tasks: Dict[str, Callable[[], Any]] = {
        "us.sector_rotation": _us_sector_rotation,
        "th.hard_data": _th_hard_data,
    }
    if v2 is not None:
        tasks.update({
            "us.yield_curve": lambda: _us_yield_curve(v2),
            "us.financial_stress": lambda: _us_financial_stress(v2),
            "us.auction_10y_note": lambda: _us_auction(v2, "Note", "10-Year"),
            "us.auction_13w_bill": lambda: _us_auction(v2, "Bill", "13-Week"),
            "us.national_debt": lambda: _us_national_debt(v2),
            "global.crypto_liquidity": lambda: _global_crypto_liquidity(v2),
            "global.gold_cot": lambda: _global_gold_cot(v2),
            "global.commodity_vol": lambda: _global_commodity_vol(v2),
            "th.yield_curve": lambda: _th_yield_curve(v2),
            "th.public_debt": lambda: _th_public_debt(v2),
            "central_banks": lambda: _central_banks(v2),
        })
    if v1 is not None:
        tasks.update({
            "th.retail_gold": lambda: _th_retail_gold(v1),
            "th.set_flow": lambda: _th_set_flow(v1),
            "th.set_breadth": lambda: _th_set_breadth(v1),
            "th.set_valuation": lambda: _th_set_valuation(v1),
        })
    results = _run_together(tasks)
    payload: Dict[str, Any] = {}
    for place, about in _PLACES.items():
        found = {name: results[f"{place}.{name}"] for name in about if f"{place}.{name}" in results}
        if found:
            payload[place] = found
    if "central_banks" in results:
        payload["central_banks"] = results["central_banks"]
    return payload or None


def _market_services() -> Tuple[Any, Any]:
    try:
        v2 = wiring().get_terminal_data_service()
    except Exception:
        v2 = None
    try:
        v1 = wiring().get_terminal_service()
    except Exception:
        v1 = None
    return v2, v1


def _run_together(tasks: Dict[str, Callable[[], Any]]) -> Dict[str, Any]:
    """What came back within ten seconds; what failed or was late is left out."""
    from concurrent.futures import ThreadPoolExecutor, wait as cf_wait

    results: Dict[str, Any] = {}
    pool = ThreadPoolExecutor(max_workers=14, thread_name_prefix="roundtable-macro-live")
    try:
        future_map = {pool.submit(fn): key for key, fn in tasks.items()}
        done, _ = cf_wait(future_map.keys(), timeout=10.0)
        for fut in done:
            try:
                val = fut.result(timeout=0)
            except Exception:
                continue
            if val is not None:
                results[future_map[fut]] = val
    except Exception:
        return {}
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return results


def _us_yield_curve(v2: Any) -> Optional[Dict[str, Any]]:
    yc = v2.get_treasury_yield_curve()
    by_mat = {y.maturity: y.yield_percent for y in (yc.yields or ())}
    return {
        "observation_date": yc.observation_date,
        "y3m": by_mat.get("3 Mo"),
        "y2": by_mat.get("2 Yr"),
        "y10": by_mat.get("10 Yr"),
        "y30": by_mat.get("30 Yr"),
        "spread_10y_2y_bps": yc.spread_10y_2y_bps,
        "spread_10y_3m_bps": yc.spread_10y_3m_bps,
        "source": yc.source,
        "is_stale": bool(yc.is_stale),
        "stale_reason": yc.stale_reason,
    }


def _us_financial_stress(v2: Any) -> Optional[Dict[str, Any]]:
    from tools.market.terminal_v2.domain.calculations import classify_fsi_regime

    snap = v2.get_financial_stress()
    return {
        "as_of_date": snap.as_of_date,
        "fsi_value": snap.fsi_value,
        "regime": classify_fsi_regime(snap.fsi_value),
        "data_lag_days": snap.data_lag_days,
        "source": snap.source,
        "is_stale": bool(snap.is_stale),
    }


def _us_sector_rotation() -> Optional[Dict[str, Any]]:
    res = wiring().get_sector_rotation_service().latest(timeframe="weekly", tail=1)
    if not isinstance(res, dict):
        return None
    summary = res.get("summary")
    snap = res.get("snapshot")
    if not isinstance(summary, dict):
        return None
    ranked = summary.get("ranked_by_excess_3m") or []
    breadth = summary.get("sector_breadth_3m") or {}
    return {
        "as_of_date": (
            (snap.get("as_of_date") if isinstance(snap, dict) else None)
            or summary.get("rotation_as_of")
            or res.get("expected_session")
        ),
        "freshness": res.get("freshness"),
        "quadrants": summary.get("quadrant_members") or {},
        "top_3m": [
            {"ticker": r.get("ticker"), "excess_return_pp": r.get("excess_return_pp")}
            for r in ranked[:3]
            if isinstance(r, dict)
        ],
        "bottom_3m": [
            {"ticker": r.get("ticker"), "excess_return_pp": r.get("excess_return_pp")}
            for r in ranked[-3:]
            if isinstance(r, dict)
        ],
        "breadth_outperforming": breadth.get("outperforming"),
        "breadth_valid": breadth.get("valid_sectors"),
    }


def _us_auction(v2: Any, sec_type: str, sec_term: str) -> Optional[Dict[str, Any]]:
    snap = v2.get_auction_demand_summary(security_type=sec_type, security_term=sec_term)
    return {
        "security_type": snap.security_type,
        "security_term": snap.security_term,
        "latest_auction_date": snap.latest_auction_date,
        "bid_to_cover": snap.latest_bid_to_cover_ratio,
        "prior_mean_btc": snap.prior_mean_bid_to_cover,
        "demand_delta": snap.demand_delta,
        "high_yield": snap.latest_high_yield,
        "high_investment_rate": snap.latest_high_investment_rate,
        "is_stale": bool(snap.is_stale),
    }


def _us_national_debt(v2: Any) -> Optional[Dict[str, Any]]:
    rows = v2.get_treasury_debt(limit=1)
    if not rows:
        return None
    latest = rows[0]
    return {
        "record_date": latest.record_date,
        "total_public_debt_usd": latest.total_public_debt_usd,
        "is_stale": bool(latest.is_stale),
    }


def _global_crypto_liquidity(v2: Any) -> Optional[Dict[str, Any]]:
    snap = v2.get_crypto_macro_liquidity()
    return {
        "as_of_date": snap.as_of_date,
        "btc_price_usd": snap.btc_price_usd,
        "btc_change_7d_pct": snap.btc_change_7d_pct,
        "btc_gold_ratio": snap.btc_gold_ratio,
        "stablecoin_total_usd": snap.stablecoin_total_usd,
        "stablecoin_change_30d_pct": snap.stablecoin_change_30d_pct,
        "etf_daily_net_inflow_usd": snap.etf_daily_net_inflow_usd,
        "etf_report_date": getattr(snap, "etf_report_date", "") or "",
        "etf_source": getattr(snap, "etf_source", "") or "",
        "etf_is_partial": bool(getattr(snap, "etf_is_partial", False)),
        "etf_completeness_notes": getattr(snap, "etf_completeness_notes", "") or "",
        "liquidity_regime": snap.liquidity_regime,
        "is_stale": bool(snap.is_stale),
    }


def _global_gold_cot(v2: Any) -> Optional[Dict[str, Any]]:
    snap = v2.get_metals_cot(commodity="gold")
    return {
        "as_of_date": snap.as_of_date,
        "net_managed_money": snap.net_managed_money,
        "percentile_52w": snap.percentile_52w,
        "open_interest": snap.open_interest,
        "is_stale": bool(snap.is_stale),
    }


def _global_commodity_vol(v2: Any) -> Optional[List[Dict[str, Any]]]:
    snaps = v2.get_all_commodity_volatilities()
    if not snaps:
        return None
    return [
        {
            "symbol": s.index_symbol,
            "underlying": s.underlying_instrument,
            "close_date": s.close_date,
            "iv": s.implied_volatility,
            "percentile_52w": s.percentile_52w,
            "regime": s.regime_label,
            "is_stale": bool(s.is_stale),
        }
        for s in snaps
    ]


def _th_hard_data() -> Optional[Dict[str, Any]]:
    snap = wiring().get_thai_hard_data_service().get_snapshot()
    if not isinstance(snap, dict):
        return None
    records = []
    for rec in (snap.get("records") or []):
        if not isinstance(rec, dict) or rec.get("value") is None:
            continue
        records.append(
            {
                "series_id": rec.get("series_id"),
                "value": rec.get("value"),
                "prev": rec.get("prev"),
                "unit": rec.get("unit"),
                "period": rec.get("period"),
                "observed_at": rec.get("observed_at"),
                "status": rec.get("status"),
                "is_verified": bool(rec.get("is_verified")),
                "source_authority": rec.get("source_authority"),
            }
        )
    return {
        "as_of_date": snap.get("as_of_date"),
        "verified_count": snap.get("verified_count"),
        "total_count": snap.get("total_count"),
        "records": records,
    }


def _th_yield_curve(v2: Any) -> Optional[Dict[str, Any]]:
    curve = v2.get_thai_yield_curve()
    by_tenor = {y.tenor: y.yield_percent for y in (curve.yields or ())}
    return {
        "observation_date": curve.observation_date,
        "y1": by_tenor.get("1Y"),
        "y2": by_tenor.get("2Y"),
        "y5": by_tenor.get("5Y"),
        "y10": by_tenor.get("10Y"),
        "y30": by_tenor.get("30Y"),
        "spread_10y_2y_bps": curve.spread_10y_2y_bps,
        "spread_10y_1y_bps": curve.spread_10y_1y_bps,
        "source": curve.source,
        "is_stale": bool(curve.is_stale),
        "stale_reason": curve.stale_reason,
    }


def _th_public_debt(v2: Any) -> Optional[Dict[str, Any]]:
    debt = v2.get_thai_public_debt()
    return {
        "reporting_month": debt.reporting_month,
        "debt_to_gdp_pct": debt.debt_to_gdp_pct,
        "total_debt_thb": debt.total_debt_thb,
        "fx_rate_usd_thb": debt.fx_rate_usd_thb,
        "source": debt.source,
        "is_stale": bool(debt.is_stale),
        "stale_reason": debt.stale_reason,
    }


def _th_retail_gold(v1: Any) -> Optional[Dict[str, Any]]:
    gold = v1.get_retail_gold()
    return {
        "announced_at": gold.announced_at,
        "revision": gold.revision,
        "bar_buy": gold.bar.buy,
        "bar_sell": gold.bar.sell,
        "ornament_buy": gold.ornament.buy,
        "ornament_sell": gold.ornament.sell,
        "source": gold.source,
        "is_stale": bool(gold.is_stale),
        "stale_reason": gold.stale_reason,
    }


def _th_set_flow(v1: Any) -> Optional[Dict[str, Any]]:
    flow = v1.get_investor_flow(market="SET")
    return {
        "as_of": flow.as_of,
        "total_value": flow.total_value,
        "investors": [
            {
                "investor_type": row.investor_type,
                "name_en": row.name_en,
                "net_value": row.net_value,
            }
            for row in (flow.investors or ())
        ],
        "is_stale": bool(flow.is_stale),
        "stale_reason": flow.stale_reason,
    }


def _th_set_breadth(v1: Any) -> Optional[Dict[str, Any]]:
    b = v1.get_market_breadth(market="SET")
    return {
        "as_of": b.as_of,
        "gainers": b.gainers,
        "losers": b.losers,
        "unchanged": b.unchanged,
        "is_stale": bool(b.is_stale),
        "stale_reason": b.stale_reason,
    }


def _th_set_valuation(v1: Any) -> Optional[Dict[str, Any]]:
    val = v1.get_market_valuation(market="SET")
    return {
        "as_of": val.as_of,
        "pe_ratio": val.pe_ratio,
        "pbv_ratio": val.pbv_ratio,
        "dividend_yield": val.dividend_yield,
        "is_stale": bool(val.is_stale),
        "stale_reason": val.stale_reason,
    }


def _central_banks(v2: Any) -> Optional[Dict[str, Any]]:
    snap = v2.get_global_policy_rates()
    return {
        "as_of_date": snap.as_of_date,
        "is_stale": bool(snap.is_stale),
        "spreads_vs_bot_repo": dict(snap.spreads_vs_bot_repo or {}),
        "rates": [
            {
                "country": r.country,
                "central_bank": r.central_bank,
                "currency": r.currency,
                "rate_value": r.rate_value,
                "previous_rate": r.previous_rate,
                "effective_date": r.effective_date,
                "last_change_date": r.last_change_date,
            }
            for r in (snap.rates or ())
        ],
    }


def _warm_macro_observables_cache(*, force: bool = False) -> None:
    """Populate Terminal V2/V1 shared market cache with live macro feeds before NotebookLM export.

    Runs all independent keyless institutional feeds concurrently with a bounded wall-clock
    budget so NotebookLM bundles contain live US, Thailand, EU/Global BIS, Commodity, and
    Crypto Liquidity observables instead of empty `status: missing` placeholders.
    Skips automatically under pytest unless `force=True` so offline unit tests never hit the network.
    """
    if not force and os.getenv("PYTEST_CURRENT_TEST"):
        return

    from concurrent.futures import ThreadPoolExecutor, wait as cf_wait
    from tools.market.terminal_v2.bootstrap import get_shared_market_cache

    v2, v1 = _market_services()
    cache = get_shared_market_cache()

    def _warm_crypto_liquidity() -> None:
        if v2 is None:
            return
        snap = v2.get_crypto_macro_liquidity()
        if snap is not None:
            cache.set("macro:crypto_liquidity", snap, ttl_seconds=900.0)

    tasks: List[Callable[[], Any]] = []
    if v2 is not None:
        tasks.extend([
            v2.get_treasury_yield_curve,
            v2.get_financial_stress,
            lambda: v2.get_metals_cot(commodity="gold"),
            lambda: v2.get_metals_cot(commodity="silver"),
            v2.get_reference_rates,
            v2.get_global_policy_rates,
            v2.get_all_commodity_volatilities,
            lambda: v2.get_auction_demand_summary(security_type="Note", security_term="10-Year"),
            lambda: v2.get_auction_demand_summary(security_type="Bill", security_term="13-Week"),
            lambda: v2.get_treasury_auctions(limit=10),
            lambda: v2.get_treasury_debt(limit=5),
            v2.get_thai_yield_curve,
            v2.get_thai_public_debt,
            v2.get_thai_fund_asset_allocation,
            v2.get_thai_bond_market_stats,
            v2.get_thai_corporate_bond_issuance,
            _warm_crypto_liquidity,
            lambda: v2.get_spot_etf_flows(asset="ETH"),
            lambda: v2.get_prediction_markets(limit=30),
        ])
    if v1 is not None:
        tasks.extend([
            v1.get_retail_gold,
            lambda: v1.get_investor_flow(market="SET"),
            lambda: v1.get_market_valuation(market="SET"),
            lambda: v1.get_market_breadth(market="SET"),
        ])
    if not tasks:
        return

    pool = ThreadPoolExecutor(max_workers=14, thread_name_prefix="nlm-macro-warm")
    try:
        futures = [pool.submit(fn) for fn in tasks]
        done, _ = cf_wait(futures, timeout=12.0)
        for fut in done:
            try:
                fut.result(timeout=0)
            except Exception:
                continue
    except Exception:
        pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
