"""Regression tests for the 2026-12-18 macro review fixes.

Covers: ERP fail-closed on the static DGS10 fallback, harmonic-mean proxy P/E,
recession risk fail-closed, US-TH policy spread unit (bps), VIX validity, and
the Transition regime for exactly-neutral growth.
"""
import json
from datetime import datetime

import pytest

from schemas.macro_schemas import EconomicState, MarketObservable, QuantScore
from tools.macro.evaluation import evaluate_macro_matrix
from tools.macro.scoring import (
    _calculate_matrix_scores_from_observables,
    _determine_economic_state,
    _get_global_risk_sentiment,
)
from tools.macro.terminal_observables import build_thai_market_stance
from tools.macro.valuation import build_valuation_observables


def _obs(obs_id, indicator, value, *, region="United States", unit="%", status="verified",
         is_valid=True, metadata=None):
    return MarketObservable(
        observable_id=obs_id,
        asset_bucket="cash",
        region=region,
        indicator=indicator,
        value=value,
        unit=unit,
        observed_at="2026-12-11",
        source_file="test.md",
        is_valid=is_valid,
        status=status,
        metadata=metadata or {},
    )


def _by_id(observables):
    return {o.observable_id: o for o in observables}


# ── ERP ────────────────────────────────────────────────────────────────────

def test_erp_fails_closed_when_dgs10_is_static_fallback(monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    result = _by_id(build_valuation_observables(
        existing_observables=[], ticker_info_getter=lambda sym: {"forwardPE": 20}))

    dgs10 = next(o for oid, o in result.items() if oid.startswith("obs_fred_dgs10"))
    assert dgs10.is_valid is False
    erp = result["obs_erp_gspc"]
    assert erp.is_valid is False
    assert erp.status == "unverified"
    assert erp.confidence == "low"
    assert erp.metadata["dgs10_source"] == "Static Fallback"
    # Earnings yield needs no 10Y yield and stays usable.
    assert result["obs_ey_gspc"].is_valid is True


def test_erp_from_live_index_forward_pe_is_high_confidence():
    result = _by_id(build_valuation_observables(
        existing_observables=[], ticker_info_getter=lambda sym: {"forwardPE": 20} if sym == "^GSPC" else {},
        dgs10_value=4.0))
    erp = result["obs_erp_gspc"]
    assert erp.is_valid is True
    assert erp.confidence == "high"
    assert erp.metadata["is_proxy"] is False
    assert erp.value == "1.00"  # 1/20 = 5.00% − 4.00%


def test_proxy_forward_pe_uses_harmonic_mean_and_low_confidence():
    proxy_pes = {"AAPL": 10, "MSFT": 20, "NVDA": 40}
    result = _by_id(build_valuation_observables(
        existing_observables=[], ticker_info_getter=lambda sym: {"forwardPE": proxy_pes[sym]} if sym in proxy_pes else {},
        dgs10_value=4.0))
    ey = result["obs_ey_gspc"]
    # mean(1/PE) = (0.1 + 0.05 + 0.025) / 3 = 5.8333% — arithmetic mean P/E (23.33) would give 4.29%.
    assert ey.value == "5.83"
    assert ey.metadata["forward_pe"] == pytest.approx(17.14, abs=0.01)
    assert ey.metadata["is_proxy"] is True
    assert ey.confidence == "low"
    erp = result["obs_erp_gspc"]
    assert erp.is_valid is True
    assert erp.confidence == "low"
    assert erp.value == "1.83"


# ── VIX ────────────────────────────────────────────────────────────────────

def test_stale_vix_does_not_drive_risk_sentiment():
    stale = _obs("obs_vix", "VIX Fear Index (`^VIX`)", "35.0", region="Global", unit="pts",
                 status="stale", is_valid=False)
    md = "| ดัชนี | ค่าล่าสุด |\n|---|---|\n| **VIX** | 35.0 |"
    assert _get_global_risk_sentiment(global_md=md, observables=[stale]) == 0.0


def test_verified_vix_drives_risk_sentiment():
    live = _obs("obs_vix", "VIX Fear Index (`^VIX`)", "23.25", region="Global", unit="pts")
    assert _get_global_risk_sentiment(observables=[live]) == -1.0


# ── Transition regime ──────────────────────────────────────────────────────

def test_zero_growth_is_transition_not_contraction():
    assert _determine_economic_state(0.0, -1.0) == EconomicState.TRANSITION.value
    assert _determine_economic_state(0.0, 0.5) == EconomicState.TRANSITION.value
    assert _determine_economic_state(-0.25, -1.0) == EconomicState.STAGFLATION.value
    assert _determine_economic_state(-0.25, 0.5) == EconomicState.RECESSION.value


def test_thailand_mixed_gdp_signal_maps_to_transition():
    """Real 2026-12-13 case: GDP above MA but below prev scored 0 and was labelled Stagflation."""
    observables = [
        _obs("obs_th_gdp_nesdc", "Thailand Real GDP YoY", "2.30", region="Thailand",
             metadata={"val": 2.3, "prev": 2.5, "ma": 2.2}),
        _obs("obs_th_cpi_moc", "Thailand CPI Inflation YoY", "3.90", region="Thailand",
             metadata={"val": 3.9, "prev": 2.82, "ma": 3.07}),
        _obs("obs_thai_policy_rate_bot", "Bank of Thailand Policy Rate", "1.00", region="Thailand"),
    ]
    thailand = _calculate_matrix_scores_from_observables(observables)["Thailand"]
    assert thailand["growth"] == 0.0
    assert thailand["state"] == EconomicState.TRANSITION.value


# ── US-TH policy spread unit ───────────────────────────────────────────────

def test_stance_reads_derived_policy_spread_in_bps():
    derived = _obs("obs_diff_us_th_policy_rate", "US-Thailand Policy Rate Differential", "287.50",
                   region="Global", unit="bps")
    assert build_thai_market_stance([derived])["policy_spread_bps"] == 287.5


# ── End-to-end evaluate_macro_matrix ───────────────────────────────────────

def _write_snapshots(tmp_vault, country_md, global_md):
    today_str = datetime.now().strftime("%Y-%m-%d")
    snapshots_dir = tmp_vault / "30_Knowledge_Base" / "Macroeconomics" / "Daily_Snapshots" / today_str
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    (snapshots_dir / f"Country_Macro_Snapshot_{today_str}.md").write_text(country_md, encoding="utf-8")
    (snapshots_dir / f"Global_Macro_Snapshot_{today_str}.md").write_text(global_md, encoding="utf-8")
    (snapshots_dir / f"Regional_Macro_Snapshot_{today_str}.md").write_text("", encoding="utf-8")
    return today_str


def test_recession_risk_is_none_without_us_data(tmp_vault):
    today_str = datetime.now().strftime("%Y-%m-%d")
    country = f"""# Thailand
| ดัชนี | ค่าล่าสุด | ก่อนหน้า | MA ย้อนหลัง | วันที่ |
|-------|----------|----------|----------|----------|
| **Policy Rate** | 2.50% | 2.50% | 2.50% | {today_str} |
"""
    glob = f"""| ดัชนี | ค่าล่าสุด | วันที่ |
|-------|----------|----------|
| **VIX Index** | 15.00 | {today_str} |"""
    _write_snapshots(tmp_vault, country, glob)

    quant = QuantScore.model_validate(json.loads(evaluate_macro_matrix.invoke({})))
    assert quant.us_recession_risk_score is None
    assert quant.recession_probability is None


def test_derived_policy_spread_is_bps_end_to_end(tmp_vault):
    today_str = datetime.now().strftime("%Y-%m-%d")
    country = f"""# United States
| ดัชนี | ค่าล่าสุด | ก่อนหน้า | MA ย้อนหลัง | วันที่ |
|-------|----------|----------|----------|----------|
| **Fed Funds Rate (`FEDFUNDS`)** | 5.25% | 5.25% | 5.25% | {today_str} |

# Thailand
| ดัชนี | ค่าล่าสุด | ก่อนหน้า | MA ย้อนหลัง | วันที่ |
|-------|----------|----------|----------|----------|
| **Thai Policy Rate** | 2.50% | 2.50% | 2.50% | {today_str} |
"""
    glob = f"""| ดัชนี | ค่าล่าสุด | วันที่ |
|-------|----------|----------|
| **VIX Index** | 15.00 | {today_str} |"""
    _write_snapshots(tmp_vault, country, glob)

    quant = QuantScore.model_validate(json.loads(evaluate_macro_matrix.invoke({})))
    diff = next(o for o in quant.market_observables if o.observable_id == "obs_diff_us_th_policy_rate")
    assert diff.unit == "bps"
    assert float(diff.value) == 275.0
    stance = quant.regions["Thailand"].market_stance
    assert stance is not None
    assert stance["policy_spread_bps"] == 275.0
