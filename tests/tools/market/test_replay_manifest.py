import json
import math
from pathlib import Path
import pytest
import pandas as pd

from schemas.micro_quant_schemas import AnalysisEvidenceSnapshot
from tools.market.evidence_manifest_builder import (
    build_analysis_evidence_snapshot,
    replay_analysis_from_manifest,
)
from tools.market.quant_engine import create_atomic_market_snapshot
from tools.market.technical import compute_tactical_setup
from tools.market.dcf_valuation import compute_institutional_reverse_dcf


from datetime import datetime
def test_manifest_building_and_offline_replay(tmp_path):
    # 1. Create a synthetic dataset
    ticker = "FTNT"
    today_str = (pd.Timestamp.now(tz="UTC").normalize() - pd.offsets.BDay(1)).strftime("%Y-%m-%d")
    dates = pd.bdate_range(end=today_str, periods=250)
    prices = [150.0 + i * 0.1 for i in range(250)]
    for k in range(1, 10):
        prices[-k] = 172.78
    df_1y = pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"),
        "Open": prices,
        "High": [p + 2.0 for p in prices],
        "Low": [p - 2.0 for p in prices],
        "Close": prices,
        "Volume": [1000000] * 250,
    })

    market_data_payload = {
        "symbol": "FTNT",
        "currentPrice": 172.78,
        "sharesOutstanding": 733713653,
        "marketCap": 126771044965,
        "totalRevenue": 6799600000,
        "ebit": 2302400000,
        "totalCash": 3000000000,
        "totalDebt": 1000000000,
        "beta": 1.15,
    }

    val_params_payload = {
        "base_revenue": 6799600000,
        "base_ebit_margin_pct": 33.86,
        "total_cash": 3000000000,
        "total_debt": 1000000000,
        "beta": 1.15,
    }

    macro_payload = {
        "risk_free_rate_pct": 4.25,
        "erp_pct": -0.22,
    }

    raw_payloads = {
        "market_data": market_data_payload,
        "technical_ohlcv_1y": df_1y.to_dict(orient="records"),
        "valuation_parameters": val_params_payload,
        "macro_valuation": macro_payload,
    }

    # 2. Build snapshot with CAS storage
    cas_dir = tmp_path / "cas"
    cas_dir.mkdir(parents=True, exist_ok=True)

    # Patch CAS directory for testing
    import tools.market.evidence_store as ev_store
    orig_dir = ev_store._DEFAULT_CAS_DIR
    ev_store._DEFAULT_CAS_DIR = cas_dir

    try:
        snapshot = build_analysis_evidence_snapshot(
            ticker="FTNT",
            market="US",
            as_of_date=today_str,
            raw_payloads=raw_payloads,
            derived_features={
                "analysis_price": 172.78,
                "price_sync_status": "synced",
                "breakout_planned_rr": 2.00,
                "reverse_dcf_is_actionable": False,
            },
        )

        assert snapshot.metadata.coverage_pct == 100.0
        assert snapshot.metadata.snapshot_sha256 is not None

        # 3. Replay offline from CAS storage
        replayed, is_reconciled, diffs = replay_analysis_from_manifest(
            snapshot,
            base_dir=cas_dir,
        )

        assert is_reconciled is True, f"Replay reconciliation failed with diffs: {diffs}"
        assert replayed["analysis_price"] == 172.78
        assert replayed["reverse_dcf_is_actionable"] is False
        assert replayed["breakout_planned_rr"] == 2.00
    finally:
        ev_store._DEFAULT_CAS_DIR = orig_dir


@pytest.mark.parametrize("currency_basis, expect_target", [("converted", True), ("fx_unavailable", False)])
def test_replay_skips_reverse_dcf_when_live_currency_basis_was_unusable(tmp_path, currency_basis, expect_target):
    today_str = (pd.Timestamp.now(tz="UTC").normalize() - pd.offsets.BDay(1)).strftime("%Y-%m-%d")
    dates = pd.bdate_range(end=today_str, periods=250)
    df_1y = pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"), "Open": [100.0] * 250, "High": [102.0] * 250,
        "Low": [98.0] * 250, "Close": [100.0] * 250, "Volume": [1000000] * 250,
    })
    raw_payloads = {
        "market_data": {"symbol": "TSM", "currentPrice": 100.0, "sharesOutstanding": 1_000_000_000,
                        "marketCap": 100_000_000_000},
        "technical_ohlcv_1y": df_1y.to_dict(orient="records"),
        "valuation_parameters": {
            "base_revenue": 20_000_000_000, "base_ebit_margin_pct": 30.0, "total_cash": 1e9,
            "total_debt": 1e9, "beta": 1.1, "currency_basis": currency_basis,
        },
        "macro_valuation": {"risk_free_rate_pct": 4.25, "erp_pct": 4.6},
    }
    import tools.market.evidence_store as ev_store
    cas_dir = tmp_path / "cas"
    cas_dir.mkdir(parents=True, exist_ok=True)
    orig_dir = ev_store._DEFAULT_CAS_DIR
    ev_store._DEFAULT_CAS_DIR = cas_dir
    try:
        snapshot = build_analysis_evidence_snapshot(
            ticker="TSM", market="US", as_of_date=today_str, raw_payloads=raw_payloads, derived_features={},
        )
        replayed, _, _ = replay_analysis_from_manifest(snapshot, base_dir=cas_dir)
        assert (replayed["reverse_dcf_target_12m"] is not None) is expect_target
    finally:
        ev_store._DEFAULT_CAS_DIR = orig_dir


def test_replay_reads_what_an_analysis_really_saves(tmp_path):
    """Times with a changing exchange offset, the market snapshot, and single figures instead of price series."""
    days = pd.bdate_range(end="2026-12-18", periods=250)
    closes = [100.0 + i * 0.1 for i in range(250)]
    bars = [
        {
            "Date": f"{day:%Y-%m-%d} 00:00:00{'-04:00' if 4 <= day.month <= 10 else '-05:00'}",
            "Open": c, "High": c + 2.0, "Low": c - 2.0, "Close": c, "Adj Close": c * 0.9, "Volume": 1_000_000,
        }
        for day, c in zip(days, closes)
    ]
    last = round(closes[-1], 4)
    raw_payloads = {
        "market_data": {
            "analysis_price": last, "analysis_price_as_of": "2026-12-18", "shares_outstanding": 1_000_000.0,
            "market_cap": last * 1_000_000, "price_sync_status": "stale", "retrieved_at": "2026-12-20T00:00:00+00:00",
        },
        "technical_ohlcv": {"ticker": "DEMO", "bars": bars},
        "price_context_5y": {"price_percentile_5y": 91.5, "price_zscore_5y": 1.4, "is_valid": True},
        "mdd_3y": {"mdd_pct": -21.5, "is_valid": True},
        "analyst_targets": {"targetMeanPrice": last * 1.1, "targetHighPrice": last * 1.5},
        "valuation_parameters": {
            "base_revenue": 50_000_000, "base_ebit_margin_pct": 30.0, "total_cash": 1e6, "total_debt": 1e6,
            "beta": 1.1, "currency_basis": "same",
        },
    }
    snapshot = build_analysis_evidence_snapshot(
        ticker="DEMO", market="US", as_of_date="2026-12-18", raw_payloads=raw_payloads,
        derived_features={"atr_14": 4.0, "price_stage": "unknown"},
    )
    replayed, is_reconciled, diffs = replay_analysis_from_manifest(snapshot)

    assert replayed["analysis_price"] == last
    assert replayed["market_cap"] == pytest.approx(last * 1_000_000)
    assert replayed["price_sync_status"] == "stale"  # as it was on the day, not as it is now
    assert (replayed["price_percentile_5y"], replayed["price_zscore_5y"], replayed["mdd_pct"]) == (91.5, 1.4, -21.5)
    assert replayed["analyst_upside_pct"] == 10.0
    # Its tax rate, interest and sector are not saved, so no target is given instead of another one.
    assert replayed["reverse_dcf_target_12m"] is None
    assert replayed["atr_14"] == 4.0
    assert is_reconciled is (diffs == {})
    assert set(diffs) <= {"price_stage"}


def test_replay_tells_when_the_saved_price_is_not_in_the_saved_bars(tmp_path):
    day = "2026-12-18"
    bars = [
        {"Date": f"{d:%Y-%m-%d} 00:00:00-05:00", "Open": 50.0, "High": 51.0, "Low": 49.0, "Close": 50.0, "Volume": 1000}
        for d in pd.bdate_range(end=day, periods=30)
    ]
    snapshot = build_analysis_evidence_snapshot(
        ticker="DEMO", market="US", as_of_date=day,
        raw_payloads={
            "market_data": {"analysis_price": 60.0, "analysis_price_as_of": day, "retrieved_at": "2026-12-20T00:00:00+00:00"},
            "technical_ohlcv": {"bars": bars},
        },
        derived_features={"analysis_price": 60.0},
    )
    replayed, is_reconciled, diffs = replay_analysis_from_manifest(snapshot)
    assert replayed["analysis_price"] == 50.0
    assert not is_reconciled and set(diffs) == {"analysis_price"}
