"""Regression tests for the 2026-12-18 macro clean-up round.

Covers: derived-observable provider labels, empty non-core regions, Debt-to-GDP
never read as growth, A/D ratio with zero decliners, OFR/CFTC missing fields,
vintage group consistency, Transition on neutral inflation, the 12-month Thai CPI
MA, Thai sync never regressing to older data, and stale dashboard indicators.
"""
import json
from decimal import Decimal
from types import SimpleNamespace

import pytest

from application.roundtable.context_assembler import _extract_macro_structured_country_data
from core.macro.vintage_engine import MacroVintageObservation, select_macro_as_of_vintage
from schemas.macro_schemas import EconomicState, MarketObservable
from tools.macro.adapters import thai_hard_data_adapter as thai
from tools.macro.adapters.bis_th_cpi_adapter import parse_bis_th_cpi_csv
from tools.macro.derived_ratios import build_derived_pair_observables
from tools.macro.risk_analytics import build_risk_correlation_observables
from tools.macro.scoring import _calculate_matrix_scores_from_observables, _determine_economic_state
from tools.macro.terminal_observables import build_rates_observables, build_thai_market_observables


def _obs(obs_id, indicator, value, region, metadata=None):
    return MarketObservable(
        observable_id=obs_id, asset_bucket="cash", region=region, indicator=indicator,
        value=value, unit="%", observed_at="2026-12-11", source_file="t.md",
        is_valid=True, metadata=metadata or {},
    )


def _raise(*args, **kwargs):
    raise RuntimeError("not under test")


# ── Provider labels ────────────────────────────────────────────────────────

def test_derived_pair_and_correlation_observables_are_not_labelled_fred():
    pairs = build_derived_pair_observables(
        price_getter=lambda s: 100.0, today_str="2026-12-18",
        historical_ratio_calculator=lambda a, b: {"mean": 1.0, "std": 0.1, "z_score": 0.0},
    )
    corrs = build_risk_correlation_observables(
        correlation_calculator=lambda a, b, window=60: {"correlation": 0.1, "overlapping_days": 60},
        today_str="2026-12-18",
    )
    assert pairs and corrs
    assert {o.provider for o in pairs + corrs} == {"Derived (Yahoo Finance)"}


# ── Matrix regions and GDP lookup ──────────────────────────────────────────

def test_policy_rate_only_regions_are_dropped_but_core_regions_stay():
    observables = [_obs("obs_gb_policy_rate_bis", "Bank of England Policy Rate (BIS)", "4.00", "GB")]
    scores = _calculate_matrix_scores_from_observables(observables)
    assert "GB" not in scores
    assert {"United States", "Thailand", "Euro Area"} <= set(scores)


def test_debt_to_gdp_is_never_read_as_thai_growth():
    observables = [
        _obs("obs_th_debt_to_gdp_mof", "Thailand Debt to GDP Ratio", "67.94", "Thailand",
             {"val": 67.94, "prev": 66.0, "ma": 65.0}),
        _obs("obs_th_cpi_moc", "Thailand CPI Inflation YoY", "3.90", "Thailand",
             {"val": 3.9, "prev": 2.82, "ma": 3.07}),
    ]
    thailand = _calculate_matrix_scores_from_observables(observables)["Thailand"]
    assert thailand["growth"] is None
    assert thailand["state"] == EconomicState.UNKNOWN.value


# ── Transition on neutral inflation ────────────────────────────────────────

def test_zero_inflation_score_is_transition():
    assert _determine_economic_state(0.5, 0.0) == EconomicState.TRANSITION.value
    assert _determine_economic_state(-0.5, 0.0) == EconomicState.TRANSITION.value
    assert _determine_economic_state(0.5, 0.5) == EconomicState.GOLDILOCKS.value
    assert _determine_economic_state(-0.5, 0.5) == EconomicState.RECESSION.value


# ── Terminal observables fail closed ───────────────────────────────────────

def test_advance_decline_ratio_with_zero_decliners_is_not_neutral():
    breadth = SimpleNamespace(as_of="2026-12-17", is_stale=False, gainers=120, losers=0, unchanged=30)
    service = SimpleNamespace(
        get_investor_flow=_raise, get_market_valuation=_raise, get_retail_gold=_raise,
        get_market_breadth=lambda market: breadth,
    )
    ad = next(o for o in build_thai_market_observables(service, "2026-12-17")
              if o.observable_id == "obs_set_advance_decline_ratio")
    assert ad.value == "N/A"
    assert ad.is_valid is False
    assert ad.status == "unverified"


def test_ofr_and_cftc_without_readings_emit_no_observable():
    service = SimpleNamespace(
        get_treasury_yield_curve=_raise, get_global_policy_rates=_raise, get_treasury_debt=_raise,
        get_auction_demand_summary=_raise, get_commodity_volatility=_raise,
        get_financial_stress=lambda: SimpleNamespace(as_of_date="2026-12-17", is_stale=False,
                                                    published_at="2026-12-17", categories=[]),
        get_metals_cot=lambda commodity: SimpleNamespace(as_of_date="2026-12-16", is_stale=False),
    )
    ids = {o.observable_id for o in build_rates_observables(service, "2026-12-17")}
    assert "obs_ofr_financial_stress" not in ids
    assert "obs_cftc_gold_net_managed_money" not in ids


# ── Vintage engine consistency ─────────────────────────────────────────────

def _vintage(vintage_date, value, sa="SA", unit="thousands"):
    return MacroVintageObservation(series_id="PAYEMS", observation_date="2026-04-01",
                                   vintage_date=vintage_date, value=Decimal(value),
                                   unit=unit, seasonal_adjustment=sa)


def test_vintage_group_rejects_mixed_seasonal_adjustment():
    with pytest.raises(ValueError, match="seasonal adjustment"):
        select_macro_as_of_vintage([_vintage("2026-05-08", "150"), _vintage("2026-06-05", "160", sa="NSA")],
                                   cutoff_date="2026-06-30")


def test_vintage_group_rejects_conflicting_values_for_same_vintage():
    with pytest.raises(ValueError, match="Conflicting values"):
        select_macro_as_of_vintage([_vintage("2026-05-08", "150"), _vintage("2026-05-08", "155")],
                                   cutoff_date="2026-06-30")


def test_vintage_group_accepts_duplicate_identical_rows():
    row = select_macro_as_of_vintage([_vintage("2026-05-08", "150"), _vintage("2026-05-08", "150")],
                                     cutoff_date="2026-06-30")
    assert row.asof_value == Decimal("150")


# ── Thai CPI MA horizon ────────────────────────────────────────────────────

def test_bis_thai_cpi_ma_uses_twelve_months():
    rows = ["TIME_PERIOD,OBS_VALUE,REF_AREA"] + [f"2025-{m:02d},{m},TH" for m in range(1, 13)] + ["2026-01,13,TH"]
    snap = parse_bis_th_cpi_csv("\n".join(rows))
    assert snap.value == 13.0
    assert snap.ma == pytest.approx(7.5)  # mean of 2..13, not the 3-month 12.0


# ── Thai sync never regresses ──────────────────────────────────────────────

def test_thai_sync_keeps_newer_stored_record_when_feed_lags(tmp_path, monkeypatch):
    from tools.market.terminal_v2.adapters import bis_adapter, mof_th_adapter, thaibma_adapter
    from tools.macro.adapters import bis_th_cpi_adapter, nesdc_qgdp_adapter, oie_mpi_adapter, tpso_cpi_adapter

    store = tmp_path / "official_hard_data.json"
    store.write_text(json.dumps({"records": {
        "TH_PUBLIC_DEBT_TOTAL": {
            "series_id": "TH_PUBLIC_DEBT_TOTAL", "indicator_name": "Thailand Public Debt Total",
            "source_authority": "MOF", "frequency": "Monthly", "unit": "Million THB",
            "value": 13191837.86, "period": "2026-08", "observed_at": "2026-08-31",
            "is_verified": True, "status": "verified", "gap_reason": "",
        },
    }}), encoding="utf-8")

    lagging = SimpleNamespace(reporting_month="2026-02", total_debt_thb=12595731.58e6, debt_to_gdp_pct=66.09)
    monkeypatch.setattr(mof_th_adapter, "MofThailandAdapter", lambda: SimpleNamespace(get_public_debt=lambda: lagging))
    monkeypatch.setattr(bis_adapter, "BisPolicyRatesHttpAdapter", _raise)
    monkeypatch.setattr(thaibma_adapter, "ThaiBmaPublicAdapter", _raise)
    monkeypatch.setattr(bis_th_cpi_adapter, "BisThailandCpiHttpAdapter", _raise)
    monkeypatch.setattr(tpso_cpi_adapter, "TpsoCpiHttpAdapter", _raise)
    monkeypatch.setattr(oie_mpi_adapter, "OieMpiHttpAdapter", _raise)
    monkeypatch.setattr(nesdc_qgdp_adapter, "NesdcQgdpHttpAdapter", _raise)

    records = thai.sync_thai_macro_data(store_path=store)

    assert records["TH_PUBLIC_DEBT_TOTAL"].observed_at == "2026-08-31"
    assert records["TH_PUBLIC_DEBT_TOTAL"].value == 13191837.86
    # A record the store did not have is still added from the feed.
    assert records["TH_DEBT_TO_GDP_PCT"].value == 66.09
    persisted = json.loads(store.read_text(encoding="utf-8"))["records"]
    assert persisted["TH_PUBLIC_DEBT_TOTAL"]["observed_at"] == "2026-08-31"


# ── Context assembler ──────────────────────────────────────────────────────

def test_stale_dashboard_indicator_is_not_used_as_current_value():
    dash = {
        "evaluated_at": "2026-12-13",
        "observable_registry": {},
        "dashboard_indicators": [
            {"indicator_id": "obs_country_macro_snapshot_chncpiallminmei_20261213",
             "label": "China CPI (YoY %)", "value": -0.07, "is_valid": False,
             "stale_reason": "Exceeded stale cutoff"},
            {"indicator_id": "obs_country_macro_snapshot_jpnrgdpexp_20261213",
             "label": "Japan Real GDP (YoY %)", "value": 1.16, "is_valid": True},
        ],
    }
    data = _extract_macro_structured_country_data(dash)
    assert data["cn"]["cpi_yoy"] is None
    assert data["jp"]["real_gdp_yoy"] == Decimal("1.16")
    # The stale entry is still consumed so it is not re-listed as an unmapped indicator.
    assert 0 in data["consumed_indicator_indices"]
