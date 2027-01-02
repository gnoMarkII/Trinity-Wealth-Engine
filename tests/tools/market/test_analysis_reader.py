"""One way to read an analysis: the choices are made once, and a name that no analysis has is an error."""
import ast
from decimal import Decimal as D
import json
from pathlib import Path
from typing import get_args

from pydantic import BaseModel, ValidationError
import pytest

from schemas.analysis_fields import fields_of_detail
from schemas.micro_quant_schemas import MicroQuantOutput, PortfolioHoldingContext
from tests.analyses import raw_report, raw_signals, report, signals, view
from tools.hermes_bridge.equity_summary import summarize_signals
from tools.market.analysis_reader import read_report
from tools.market.sector_kpi_engine import SectorKPISummary
from tools.portfolio.adapters.advisory_vault_adapter import EquitySidecarAdapter

ROOT = Path(__file__).resolve().parents[3]
AHEAD = {"upside_12m_pct": 12.0, "target_price_12m": 112.0}
LENDER = {"status": "not_applicable", "alternative_valuation_model": "justified_pbv",
          "alternative_upside_12m_pct": -8.0, "alternative_target_price_12m": 92.0}
TODAY = {"scenarios": {"base": {"upside_pct": 5.0, "target_price": 105.0}, "bear": {"target_price": 80.0}}}


@pytest.mark.parametrize(("figures", "target", "target_in_12_months"), [
    ({"reverse_dcf_result": AHEAD, "dcf_result": TODAY}, 112, 112),
    ({"reverse_dcf_result": LENDER, "dcf_result": TODAY}, 92, 92),
    ({"dcf_result": TODAY}, 105, None),  # a value of today is no target for next year
    ({"reverse_dcf_result": {**AHEAD, "is_actionable": False}}, None, None),
    ({"dcf_result": {**TODAY, "is_actionable": False}}, None, None),
    ({"upside_pct": 40.0}, None, None),  # the upside to the analysts' target
])
def test_our_own_valuation_comes_from_one_model(figures, target, target_in_12_months):
    found = view(**figures)
    assert (found.valuation and found.valuation.target_price) == target
    assert found.target_price_12m == target_in_12_months
    assert (found.upside_12m_pct is None) == (target_in_12_months is None)


def test_figures_that_exist_twice_are_chosen_in_one_order():
    gain = view(gaap_operating_margin={"value_pct": 30}, operating_margin_without_one_off_gain={"value_pct": 12})
    assert (gain.operating_margin_pct, view(gaap_operating_margin={"value_pct": 30}).operating_margin_pct) == (12, 30)
    market = {"analysis_price": 9.5}
    assert (view(raw_analysis_price=10.1, atomic_market_snapshot=market).price, view(atomic_market_snapshot=market).price) == (D("10.1"), D("9.5"))
    kpis = {"sector_name": "Financial Services"}
    assert view(peer_sector="Energy", sector_kpis=kpis).sector == "Energy"
    assert (view(sector_kpis=kpis).sector, view(sector_kpis={"sector_name": "General"}).sector) == ("Financial Services", None)


def test_figures_are_exact_and_only_numbers_that_exist():
    found = view(raw_analysis_price=0.1, beta=float("nan"), pe_ratio=0, composite_score=None)
    assert (found.price, found.beta, found.composite_score) == (D("0.1"), None, None)
    assert found.figures["pe_ratio"] == 0 and "beta" not in found.figures and "ticker" not in found.figures
    with pytest.raises(AttributeError):
        found.recommendation


def test_a_report_that_keeps_a_part_in_only_one_place_is_completed():
    found = report(tactical_setup={"buy_zone_max": 95.0}, base_case_summary="text", quant_signals={"thesis_falsifiers": []},
                   thesis_falsifiers=[{"falsifier_id": "X_STOP_LOSS", "metric_name": "Support", "threshold_value": 90.0, "source_ref": "tactical_setup"}])
    assert (found.buy_zone_max, found.base_case_summary, found.analysis_date) == (95, "text", "2026-12-01")
    assert [(s.sign_id, s.threshold) for s in found.warning_signs] == [("X_STOP_LOSS", 90)]
    with pytest.raises(ValidationError):
        read_report({"ticker": "ACME", "quant_signals": {}})


def test_the_store_gives_the_newest_report_under_every_name_and_skips_broken_files(tmp_path):
    def save(folder, name, day, price, ticker="PTT", market="TH"):
        raw = raw_report(ticker, market, analysis_date=day, quant_signals={
            "ticker": ticker, "market": market, "raw_analysis_price": price, "evaluated_at": f"{day}T00:00:00+00:00"})
        target = tmp_path / ".system" / "sidecars" / folder
        target.mkdir(parents=True, exist_ok=True)
        (target / f"{folder} Equity Analysis {name}.json").write_text(json.dumps(raw), encoding="utf-8")

    save("PTT", "2026-12-01", "2026-12-01", 30)
    save("PTT.BK", "2026-12-20", "2026-12-20", 33, ticker="PTT.BK")
    save("ACME", "2026-12-20", "2026-12-20", 50, ticker="ACME", market="US")
    broken = tmp_path / "30_Knowledge_Base" / "Stocks" / "LOST"
    broken.mkdir(parents=True)
    (broken / "latest.json").write_text('{"ticker": "LOST", "quant_signals": "none"}', encoding="utf-8")

    found = EquitySidecarAdapter(tmp_path).get_all_equity_sidecars()
    assert {name: found[name].price for name in found} == {"PTT": 33, "PTT.BK": 33, "ACME": 50}


def test_the_short_list_of_the_assistant_has_our_valuation_and_only_what_is_known():
    lender = summarize_signals(signals(reverse_dcf_result=LENDER, raw_analysis_price=100, pe_ratio=0))
    assert (lender["own_target_price"], lender["own_upside_pct"], lender["own_valuation_method"]) == (
        92, -8, "justified_pbv, 12-month target")
    assert lender["current_price"] == 100 and lender["pe_ratio"] == 0 and None not in lender.values()
    assert not {name for name in summarize_signals(signals(upside_pct=40.0)) if name.startswith("own_")}


# Files that check the whole analysis, store it, or hand it on whole.
READS_THE_WHOLE = {
    "api/composition/hermes_tools.py", "schemas/analysis_fields.py",
    "tools/market/adapters/equity_research.py", "tools/market/adapters/equity_vault_query_adapter.py",
    "tools/market/equity_sidecar.py", "tools/market/valuation_harness.py", "validators/structured_output_retry.py",
}


def test_no_other_file_opens_a_saved_analysis_by_itself():
    found = {
        path.relative_to(ROOT).as_posix()
        for layer in ("agents", "api", "application", "core", "schemas", "tools", "validators") for path in (ROOT / layer).rglob("*.py")
        if '"quant_signals"' in (source := path.read_text(encoding="utf-8")) or "'quant_signals'" in source
    }
    assert found <= READS_THE_WHOLE, "take the AnalysisView from tools/market/analysis_reader.py instead"


def test_a_text_can_ask_only_for_figures_that_an_analysis_has():
    figures = fields_of_detail({"quant_signals": raw_signals(dcf_result=TODAY, sector_kpis={"any name": 1})})
    assert figures["dcf_result"]["scenarios"]["base"]["target_price"] == 105.0
    assert figures.section("dcf_result")["scenarios"]["bear"].get("upside_pct", "N/A") == "N/A"  # known to be missing
    assert figures.get("sector_kpis") == {"any name": 1}
    assert json.loads(json.dumps(figures))["ticker"] == "ACME"

    nothing = fields_of_detail(None)
    assert not nothing and nothing.get("roic_pct", "N/A") == "N/A" and nothing.section("dcf_result").get("wacc_pct") is None
    for asks in (lambda: figures.get("wacc"), lambda: figures["scorecard"], lambda: nothing.section("dcf_result").get("beta"),
                 lambda: figures["dcf_result"]["scenarios"]["base"].get("price"), lambda: nothing.section("reverse_dcf")):
        with pytest.raises(KeyError):
            asks()


def _names(shape, seen) -> set[str]:
    if isinstance(shape, type) and issubclass(shape, BaseModel):
        if shape in seen:
            return set()
        seen.add(shape)
        return set(shape.model_fields).union(*(_names(f.annotation, seen) for f in shape.model_fields.values()))
    return set().union(*(_names(arg, seen) for arg in get_args(shape)))


def test_the_text_checker_asks_only_for_names_the_ai_was_given():
    """It compares the text with what the AI was sent, so it reads that, and not the view."""
    tree = ast.parse((ROOT / "core/equity_analytics/narrative_check.py").read_text(encoding="utf-8"))
    asked = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in ("get", "_section"):
            asked |= {arg.value for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value}
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_Label":
            asked |= {key.value for key in ast.walk(node.args[2]) if isinstance(key, ast.Constant)}
    # The payload names cash less debt by its side, and adds the holding and what a cyclical business needs
    shapes = (MicroQuantOutput, PortfolioHoldingContext, SectorKPISummary)
    given = set().union(*(_names(shape, set()) for shape in shapes)) | {"net_cash", "net_debt", "cyclical_business", "profit_now"}
    assert len(asked) > 20 and asked - given == set()
