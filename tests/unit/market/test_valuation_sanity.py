"""Valuation sanity harness: rule-level checks (C1-C8) and offline replay of captured DCF inputs.

The replay fixtures are real captures (2026-12-19). Tests do not pin the valuation numbers,
only that known problems are detected, so a valuation fix does not have to edit this file.
"""
import json
from decimal import Decimal
from pathlib import Path

import pytest

from core.equity_analytics.valuation_sanity import (
    HistoricalYear,
    SanityThresholds,
    ValuationSnapshot,
    evaluate_valuation,
    historical_cash_conversion,
)
from tools.market.valuation_harness import (
    SHARED_MACRO_REF,
    build_snapshot,
    replay_capture,
    share_macro_registry,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "valuation_harness"
D = Decimal


def _snap(**overrides) -> ValuationSnapshot:
    base = dict(
        ticker="TST", reverse_status="available", solver_status="converged", price=D("100"),
        implied_growth_pct=D("8"), intrinsic_today=D("95"), target_12m=D("104"), upside_12m_pct=D("4"),
        projected_fcf_year1=D("10"), actual_ttm_fcf=D("10"), tax_rate=D("0.21"),
        history=(HistoricalYear(D("12"), D("9")), HistoricalYear(D("13"), D("10"))),
        consensus_target=D("110"), analyst_count=20, generic_base_target=D("100"),
        terminal_value_share_pct=D("70"),
    )
    base.update(overrides)
    return ValuationSnapshot(**base)


def _ids(snapshot: ValuationSnapshot):
    return evaluate_valuation(snapshot).check_ids


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

def test_clean_snapshot_has_no_findings():
    assert _ids(_snap()) == ()


@pytest.mark.parametrize("projected, flagged", [("5.9", True), ("6", False), ("15", False), ("15.1", True)])
def test_c1_projected_fcf_against_actual(projected, flagged):
    assert ("C1" in _ids(_snap(projected_fcf_year1=D(projected)))) is flagged


def test_c1_skipped_without_actual_fcf():
    assert "C1" not in _ids(_snap(actual_ttm_fcf=None))


@pytest.mark.parametrize("growth, status, flagged", [
    ("60", "converged", True), ("-20", "converged", True), ("30", "bounded_extreme", True), ("30", "converged", False),
])
def test_c2_solver_bounds(growth, status, flagged):
    assert ("C2" in _ids(_snap(implied_growth_pct=D(growth), solver_status=status))) is flagged


def test_c3_cash_conversion_above_nopat():
    acquirer = (HistoricalYear(D("1745.2"), D("1927.1")), HistoricalYear(D("1996.8"), D("2282.2")),
                HistoricalYear(D("2235.4"), D("2435.6")))
    assert historical_cash_conversion(acquirer, D("0.2065")) == D("1.40")
    assert "C3" in _ids(_snap(history=acquirer, tax_rate=D("0.2065")))


def test_c3_needs_two_years_and_positive_nopat():
    assert historical_cash_conversion((HistoricalYear(D("10"), D("30")),), D("0.21")) is None
    assert historical_cash_conversion((HistoricalYear(D("-10"), D("3")), HistoricalYear(D("-5"), D("3"))), D("0.21")) is None
    assert historical_cash_conversion((HistoricalYear(D("10"), D("3")), HistoricalYear(D("10"), D("3"))), None) is None


def test_c4_consensus_gap_needs_enough_analysts():
    far = dict(target_12m=D("50"), consensus_target=D("110"))
    assert "C4" in _ids(_snap(**far, analyst_count=5))
    assert "C4" not in _ids(_snap(**far, analyst_count=4))
    assert "C4" not in _ids(_snap(**far, analyst_count=None))


def test_c5_dual_model_gap():
    assert "C5" in _ids(_snap(generic_base_target=D("40")))
    assert "C5" not in _ids(_snap(generic_base_target=D("60")))
    assert "C5" not in _ids(_snap(generic_base_target=None))


def test_c6_terminal_value_share():
    assert "C6" in _ids(_snap(terminal_value_share_pct=D("86")))
    assert "C6" not in _ids(_snap(terminal_value_share_pct=D("85")))


def test_c7_extreme_upside_both_directions():
    assert "C7" in _ids(_snap(upside_12m_pct=D("61")))
    assert "C7" in _ids(_snap(upside_12m_pct=D("-61")))
    assert "C7" not in _ids(_snap(upside_12m_pct=D("-60")))


def test_c8_missing_model_only_for_non_lenders():
    assert _ids(_snap(reverse_status="not_applicable", intrinsic_today=None)) == ("C8",)
    assert _ids(_snap(reverse_status="not_applicable", intrinsic_today=None, is_lender=True)) == ()


def test_root_causes_are_deduplicated_in_order():
    report = evaluate_valuation(_snap(projected_fcf_year1=D("1"), upside_12m_pct=D("80"), target_12m=D("10")))
    assert report.root_causes == ("cash_conversion", "review")


def test_thresholds_are_tunable():
    assert "C7" not in evaluate_valuation(_snap(upside_12m_pct=D("61")), SanityThresholds(extreme_upside_pct=D("70"))).check_ids


# ---------------------------------------------------------------------------
# Capture format and offline replay
# ---------------------------------------------------------------------------

def _fixture(ticker: str) -> dict:
    return json.loads((FIXTURES / "inputs" / f"{ticker}.json").read_text(encoding="utf-8"))


def test_universe_covers_every_business_group():
    universe = json.loads((FIXTURES / "universe.json").read_text(encoding="utf-8"))["groups"]
    tickers = [t for group in universe.values() for t in group]
    assert len(tickers) == len(set(tickers)) >= 25
    assert {"acquirer", "lender", "asset_light_financial", "hypergrowth"} <= set(universe)


def test_share_macro_registry_stores_identical_registry_once():
    record = {"reverse_dcf_kwargs": {"macro_registry": {"a": {"v": 1}}}, "generic_dcf_kwargs": {"macro_registry": {"a": {"v": 1}}}}
    shared = share_macro_registry(record)
    assert shared["macro_registry"] == {"a": {"v": 1}}
    assert shared["reverse_dcf_kwargs"]["macro_registry"] == SHARED_MACRO_REF
    assert shared["generic_dcf_kwargs"]["macro_registry"] == SHARED_MACRO_REF


def test_share_macro_registry_keeps_differing_registries_inline():
    record = {"reverse_dcf_kwargs": {"macro_registry": {"a": 1}}, "generic_dcf_kwargs": {"macro_registry": {"a": 2}}}
    shared = share_macro_registry(record)
    assert "macro_registry" not in shared
    assert shared["generic_dcf_kwargs"]["macro_registry"] == {"a": 2}


def test_replay_is_deterministic():
    record = _fixture("PG")
    first, second = replay_capture(record), replay_capture(record)
    assert first["reverse_dcf_result"]["intrinsic_value_today"] == second["reverse_dcf_result"]["intrinsic_value_today"]
    assert first["dcf_result"]["scenarios"]["base"]["target_price"] == second["dcf_result"]["scenarios"]["base"]["target_price"]


def _replayed_ids(ticker: str):
    record = _fixture(ticker)
    return evaluate_valuation(build_snapshot(ticker, replay_capture(record), record)).check_ids


def test_replay_acquirer_cash_gap_closed_by_ebita_basis():
    # Before stage B ROP failed C3 (FCF 1.4x NOPAT); the EBITA add-back closes it.
    record = _fixture("ROP")
    assert record["reverse_dcf_kwargs"]["acquired_amortization_pct"] > 5
    assert "C3" not in _replayed_ids("ROP")


def test_c1_flags_positive_projection_against_negative_cash():
    # GOOGL-like: capex pushes FCF after SBC below zero while the model projects positive FCF.
    finding = next(f for f in evaluate_valuation(
        _snap(actual_ttm_fcf=D("-10"), projected_fcf_year1=D("50"))
    ).findings if f.check_id == "C1")
    assert finding.value is None and finding.severity == "high"
    assert "C1" not in _ids(_snap(actual_ttm_fcf=D("-10"), projected_fcf_year1=D("-5")))


def test_replay_still_detects_cash_conversion_gap_on_real_data():
    # FTNT: deferred-revenue cash well above operating earnings even after SBC.
    assert "C3" in _replayed_ids("FTNT")


def test_c3_uses_model_ttm_nopat_when_available():
    acquirer_history = (HistoricalYear(D("10"), D("20")), HistoricalYear(D("10"), D("20")))
    # Same reported years, but the model's own NOPAT already matches cash: no finding.
    assert "C3" not in _ids(_snap(history=acquirer_history, model_nopat_ttm=D("10"), actual_ttm_fcf=D("10")))
    assert "C3" in _ids(_snap(model_nopat_ttm=D("10"), actual_ttm_fcf=D("14"), projected_fcf_year1=D("14")))
    # Older captures without the model NOPAT fall back to the reported years.
    assert "C3" in _ids(_snap(history=acquirer_history, model_nopat_ttm=None))


def test_actual_fcf_prefers_capture_after_sbc():
    record = _fixture("NVDA")
    snap = build_snapshot("NVDA", replay_capture(record), record)
    assert snap.actual_ttm_fcf == D(str(record["reverse_dcf_kwargs"]["ttm_fcf_after_sbc"]))
    assert snap.model_nopat_ttm is not None and snap.model_nopat_ttm > 0


def test_replay_detects_hypergrowth_solver_bound():
    assert "C2" in _replayed_ids("FTNT")


def test_replay_values_card_network_and_excludes_lender_without_c8():
    assert "C8" not in _replayed_ids("V")
    lender = _fixture("COF")
    snap = build_snapshot("COF", replay_capture(lender), lender)
    assert snap.is_lender is True
    assert evaluate_valuation(snap).check_ids == ()


def test_actual_fcf_falls_back_to_generic_dcf_inputs_for_old_captures():
    record = _fixture("PG")
    record["reverse_dcf_kwargs"].pop("ttm_fcf_after_sbc")
    snap = build_snapshot("PG", replay_capture(record), record)
    assert snap.model_nopat_ttm is None
    gen = record["generic_dcf_kwargs"]
    expected = D(str(gen["fcf_per_share"])) * D(str(gen["market_cap"])) / D(str(gen["current_price"]))
    assert snap.actual_ttm_fcf == expected
