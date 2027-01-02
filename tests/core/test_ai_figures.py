"""What an AI is given about a stock: possible figures, of a unit that is told, and nothing twice. All figures are made up."""
import json
import math
import typing
from pathlib import Path

import pytest
from pydantic import BaseModel

from application.equity.refresh_workflow import sanitize_quant_payload_for_llm
from core.equity_analytics.ai_figures import UNITS, impossible_figures, is_needed, unit_of, units_told
from schemas.micro_quant_schemas import QuantSignals
from tools.market.equity_flag_registry import EquityFlagCategory, categorize_equity_flag
from tools.market.equity_report_formatter import build_data_quality_flag_labels

KEPT = sorted((Path(__file__).resolve().parents[1] / "fixtures" / "equity_calculation").glob("*.json"))


def _is_number(kind):
    return kind in (int, float) or any(_is_number(part) for part in typing.get_args(kind))


def _models_in(kind):
    if isinstance(kind, type) and issubclass(kind, BaseModel):
        yield kind
    for part in typing.get_args(kind):
        yield from _models_in(part)


def _number_fields(model, parent="", seen=()):
    """Every figure the schema has, with the name of the part it stands in."""
    for name, field in model.model_fields.items():
        if not is_needed(name):
            continue
        if _is_number(field.annotation):
            yield name, parent
        for inner in _models_in(field.annotation):
            if inner not in seen:
                yield from _number_fields(inner, name, (*seen, model))


def _numbers(data, name="", parent=""):
    if isinstance(data, dict):
        for key, value in data.items():
            yield from _numbers(value, key, name)
    elif isinstance(data, list):
        for value in data:
            yield from _numbers(value, name, parent)
    elif isinstance(data, (int, float)) and not isinstance(data, bool):
        yield name, parent


def test_every_figure_of_the_schema_has_a_unit():
    """A new field without one fails here: name its unit, or list it in UNITS."""
    untold = {name for name, parent in _number_fields(QuantSignals) if unit_of(name, parent) is None}
    assert untold - {"net_cash_debt"} == set()  # sent as net_cash or net_debt


def test_no_figure_has_two_units():
    names = [name for of_one_unit in UNITS.values() for name in of_one_unit]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("kept", KEPT, ids=lambda path: path.stem)
def test_what_is_sent_of_a_whole_company(kept):
    sent = sanitize_quant_payload_for_llm(json.loads(kept.read_text(encoding="utf-8")))
    told = {name.split(".")[-1] for names in sent.pop("units").values() for name in names}
    for name, parent in _numbers(sent):
        assert unit_of(name, parent) is not None, f"{parent}.{name}"
        assert name in told or unit_of(name, parent) == "", f"{parent}.{name}"
    assert impossible_figures(sent) == []
    assert not [name for name, _ in _numbers(sent) if name.endswith("_cents")]


def test_a_common_word_is_told_with_its_part():
    data = {"pillar_contributions": {"value": 12.0}, "kpis": [{"value": 14.5, "unit": "%"}], "scenario": {"base": 90.0}}
    assert [names for names in units_told(data).values()] == [["scenario.base"], ["pillar_contributions.value"]]


@pytest.mark.parametrize("name, value", [
    ("interest_coverage_ratio", 1_800_000_000.0), ("quality_score", 140.0), ("core_conviction_score", 58.0),
    ("price_percentile_5y", -3.0), ("current_price", 0.0), ("upside_12m_pct", -140.0), ("gross_margin_pct", 180.0),
    ("mdd_pct", 12.0), ("wacc_pct", 830.0), ("roic_pct", math.nan), ("fcf", math.inf), ("f_score", 11),
])
def test_a_figure_that_cannot_be_true_is_not_sent(name, value):
    given = {"ticker": "EXMP", "reverse_dcf_result": {name: value, "erp_pct": 4.5}}
    assert impossible_figures(given) == [name]
    assert sanitize_quant_payload_for_llm(given)["reverse_dcf_result"] == {name: None, "erp_pct": 4.5}


@pytest.mark.parametrize("name, value", [
    ("interest_coverage_ratio", 4561.47), ("margin_of_safety_pct", -8186.6), ("net_income_growth_yoy_pct", 895.07),
    ("institutional_ownership_pct", 106.2), ("roe_pct", 149.8), ("intrinsic_value_exit_multiple", 2_400_000.0),
    ("core_conviction_score", 5.8), ("ebit_margin_pct", -420.0), ("is_in_buy_zone", True), ("interest_coverage", None),
])
def test_an_odd_figure_that_can_be_true_is_sent(name, value):
    assert impossible_figures({name: value}) == []
    assert sanitize_quant_payload_for_llm({"part": {name: value}})["part"] == {name: value}


def test_the_reader_is_told_which_figure_was_left_out():
    flag = "impossible_figure:interest_coverage_ratio"
    told = build_data_quality_flag_labels([flag])[flag]
    assert "ไม่ส่งให้ AI" in told["label"] and "interest coverage ratio" in told["subtext"]
    assert categorize_equity_flag(flag) is EquityFlagCategory.ISSUE


def test_the_same_checks_are_sent_once_and_different_ones_both():
    same, other = {"min_target_price": 80.0}, {"min_target_price": 90.0}
    sent = sanitize_quant_payload_for_llm({
        "dcf_result": {"wacc_pct": 9.0, "sensitivity_summary": same, "valuation_sanity_audit": other},
        "reverse_dcf_result": {"sensitivity_summary": same, "valuation_sanity_audit": same},
    })
    assert sent["dcf_result"] == {"wacc_pct": 9.0, "valuation_sanity_audit": other}
    assert sent["reverse_dcf_result"]["sensitivity_summary"] == same
