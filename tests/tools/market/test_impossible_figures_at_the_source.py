"""A figure that cannot be true is gone before anything reads it: the arena, the round table, NotebookLM and the writer.

Each figure of two made-up companies is spoilt in turn, and every reader has to go on without it.
"""
import json
import math
from pathlib import Path

import pytest
from pydantic import BaseModel

from application.equity.notebooklm_export_ports import EquityCorpusSnapshot
from application.equity.refresh_workflow import sanitize_quant_payload_for_llm
from application.roundtable.context_equity import _build_curated_equity_brief
from core.equity_analytics.ai_figures import impossible_figures, is_needed, is_possible
from schemas.micro_quant_schemas import QuantSignals
from tools.arena.adapters.research_adapter import to_research
from tools.market.equity_analysis.possible import take_out_impossible
from tools.market.equity_rules_engine import compute_deterministic_scorecard
from tools.market.notebooklm.analysis import format_latest_analysis
from tools.market.notebooklm.financials import format_financials, format_insider_ownership

KEPT = Path(__file__).resolve().parents[2] / "fixtures" / "equity_calculation"
COMPANIES = ("ordinary", "foreign")
TOO_MUCH = 987654321012.0


def _company(name):
    return QuantSignals.model_validate(json.loads((KEPT / f"{name}.json").read_text(encoding="utf-8")))


def _places(found, path=()):
    """The way to every figure, the first of each list only."""
    if isinstance(found, BaseModel):
        found = {name: getattr(found, name) for name in type(found).model_fields}
    if isinstance(found, dict):
        for key, value in found.items():
            if is_needed(str(key)):
                yield from _places(value, (*path, key))
    elif isinstance(found, list) and found:
        yield from _places(found[0], (*path, 0))
    elif isinstance(found, (int, float)) and not isinstance(found, bool):
        yield path


def _spoil(signals, path):
    *way, last = path
    holder = signals
    for step in way:
        holder = getattr(holder, step) if isinstance(holder, BaseModel) else holder[step]
    name = str(last) if isinstance(last, str) else str(way[-1])
    wrong = next(value for value in (TOO_MUCH, -TOO_MUCH, math.nan) if not is_possible(name, value))
    if isinstance(holder, BaseModel):
        setattr(holder, last, wrong)
    else:
        holder[last] = wrong
    return name


def _read_by_all(signals):
    """What each reader makes of it."""
    compute_deterministic_scorecard(
        ticker="EXMP", market=signals.market, quant_signals=signals, piotroski=signals.piotroski_breakdown,
        dcf=signals.reverse_dcf_result, guidance=signals.earnings_guidance_context, tactical=signals.tactical_setup,
        insider=signals.insider_conviction, macro_context=None, management_credibility=None,
    )
    figures = signals.model_dump(mode="json")
    detail = {"ticker": "EXMP", "market": signals.market, "analysis_date": "2026-12-18", "quant_signals": figures}
    notebook = EquityCorpusSnapshot(ticker="EXMP", snapshot_at="2026-12-18T00:00:00Z", market=signals.market, latest_analysis=detail)
    return {
        "arena": repr(to_research(signals)),
        "round table": _build_curated_equity_brief("EXMP", detail, portfolio_attached=False),
        "notebook": format_latest_analysis(notebook) + format_financials(notebook) + format_insider_ownership(notebook),
        "writer": json.dumps(sanitize_quant_payload_for_llm(signals), ensure_ascii=False),
    }


@pytest.mark.parametrize("company", COMPANIES)
def test_no_reader_sees_it_and_none_falls_over(company):
    problems = []
    for path in _places(_company(company)):
        signals = _company(company)
        name = _spoil(signals, path)
        assert take_out_impossible(signals) == [f"impossible_figure:{name}"], path
        assert impossible_figures(signals) == [], path
        try:
            told = _read_by_all(signals)
        except Exception as exc:  # every place is tried before the test fails
            problems.append(f"{path}: {type(exc).__name__} {exc}")
            continue
        problems += [f"{path}: {reader}" for reader, text in told.items() if "987654" in text or "987,654" in text or "nan" in text.split()]
    assert problems == []


def test_a_company_without_such_a_figure_is_left_as_it_is():
    for kept in KEPT.glob("*.json"):
        signals = _company(kept.stem)
        before = signals.model_dump()
        assert take_out_impossible(signals) == [] and signals.model_dump() == before


def test_a_part_that_needs_the_figure_goes_as_a_whole():
    signals = _company("ordinary")
    signals.reverse_dcf_result.sensitivity_summary.min_upside_pct = -500.0
    signals.reverse_dcf_result.interest_coverage_ratio = 3e9
    assert set(take_out_impossible(signals)) == {"impossible_figure:interest_coverage_ratio", "impossible_figure:min_upside_pct"}
    assert signals.reverse_dcf_result.sensitivity_summary is None and signals.reverse_dcf_result.interest_coverage_ratio is None
    assert signals.reverse_dcf_result.intrinsic_value_today is not None
