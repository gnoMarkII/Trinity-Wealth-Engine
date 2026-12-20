"""Stage D: the forward DCF view is derived from the reverse DCF engine (2026-12-19)."""
import json
from pathlib import Path

import pytest

from schemas.macro_schemas import MarketObservable
from schemas.micro_quant_schemas import ReverseDCFResult
from tools.market.dcf_valuation import compute_institutional_reverse_dcf, derive_dcf_result
from tools.market.valuation_harness import replay_capture


def _obs(oid, indicator, value, bucket):
    return MarketObservable(
        observable_id=oid, asset_bucket=bucket, region="US", indicator=indicator, value=value,
        unit="%", observed_at="2026-12-18", source_file="test", provider="test", is_valid=True,
    )


MACRO = {
    "obs_dgs10": _obs("obs_dgs10", "DGS10", "4.50", "fixed_income"),
    "obs_capm_erp": _obs("obs_capm_erp", "ERP_GSPC", "5.00", "equities"),
}

COMPANY = dict(
    ticker="TSTX", market="US", current_price=120.0, shares_outstanding=1e9, base_revenue=50e9,
    base_ebit_margin_pct=25.0, beta=1.1, total_debt=10e9, cash_and_equivalents=5e9,
    macro_registry=MACRO, sector="Industrials", forecast_revenue_growth_pct=8.0, base_roic_pct=25.0,
)


@pytest.fixture(scope="module")
def reverse() -> ReverseDCFResult:
    result, _ = compute_institutional_reverse_dcf(**COMPANY)
    assert result.status == "available"
    return result


def test_base_scenario_is_reverse_value_today(reverse):
    forward = derive_dcf_result(reverse)
    base = forward.scenarios["base"]
    assert base.target_price == pytest.approx(reverse.intrinsic_value_today, abs=0.01)
    assert base.upside_pct == pytest.approx((base.target_price / 120.0 - 1) * 100, abs=0.1)


def test_scenarios_ordered_and_macro_carried(reverse):
    forward = derive_dcf_result(reverse)
    s = forward.scenarios
    assert s["bear"].target_price < s["base"].target_price < s["bull"].target_price
    assert forward.wacc_pct == reverse.effective_wacc_pct
    assert forward.cost_of_equity_pct == reverse.fixed_parameters["cost_of_equity_pct"]
    assert forward.risk_free_rate_pct == 4.5
    assert forward.erp_pct == 5.0
    assert set(forward.observable_refs) >= {"obs_dgs10"}
    assert forward.synthetic_credit_rating == reverse.synthetic_credit_rating
    assert forward.sensitivity_matrix == reverse.sensitivity_matrix


@pytest.mark.parametrize("upside, verdict", [(30.0, "undervalued"), (0.0, "fairly_valued"), (-30.0, "overvalued")])
def test_verdict_uses_base_upside_band(reverse, upside, verdict):
    base_today = reverse.fixed_parameters["scenario_intrinsic_today"]["base"]
    shifted = reverse.model_copy(update={"current_stock_price": round(base_today / (1 + upside / 100), 2)})
    assert derive_dcf_result(shifted).valuation_verdict == verdict


def test_unavailable_reverse_gives_no_forward_view(reverse):
    assert derive_dcf_result(None) is None
    assert derive_dcf_result(reverse.model_copy(update={"status": "not_applicable"})) is None


def test_non_actionable_reverse_suppresses_targets(reverse):
    forward = derive_dcf_result(reverse.model_copy(update={"is_actionable": False, "actionability_reason": "macro"}))
    assert forward.scenarios == {}
    assert forward.is_actionable is False and forward.valuation_verdict == "unavailable"


FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "valuation_harness" / "inputs"


@pytest.mark.parametrize("ticker", ["ROP", "NVDA", "PG", "V"])
def test_replay_forward_view_matches_reverse(ticker):
    quant = replay_capture(json.loads((FIXTURES / f"{ticker}.json").read_text(encoding="utf-8")))
    base = quant["dcf_result"]["scenarios"]["base"]["target_price"]
    assert base == pytest.approx(quant["reverse_dcf_result"]["intrinsic_value_today"], abs=0.01)


def test_replay_lender_has_no_forward_view():
    quant = replay_capture(json.loads((FIXTURES / "COF.json").read_text(encoding="utf-8")))
    assert not (quant.get("dcf_result") or {}).get("scenarios")


def test_incomplete_reverse_output_falls_back():
    bare = ReverseDCFResult(status="available", is_eligible=True, market_implied_growth_pct=18.0)
    assert derive_dcf_result(bare) is None
