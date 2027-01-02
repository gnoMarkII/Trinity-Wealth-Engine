"""The advisor and the writer about the economy get the answer whole: nothing that decides is cut off or made up."""
from datetime import datetime, timedelta, timezone
import json

from agents.pipelines.macro_ai_input import macro_figures_for_ai
from agents.pipelines.macro_helpers import prepare_allocator_quant_payload
from schemas.macro_schemas import MacroStrategyDirection
from tests.analyses import signals
from tools.hermes_bridge import answers
from tools.hermes_bridge.trinity_mcp_server import get_wrapped_trinity_tools, set_equity_report_provider
from tools.macro import baselines
from tools.macro.evaluation import _extract_region, _infer_asset_bucket, _infer_unit

LONG = "ข้อความยาว " * 250


def _row(name, **more):
    return {
        "observable_id": name, "asset_bucket": "cash", "region": "Japan", "indicator": name, "value": "2.5", "unit": "%",
        "observed_at": "2027-01-01", "source_file": "made_up.md", "raw_unit": None, "fetched_at": None, "is_valid": True,
        "metadata": {"val": 2.5, "prev": 2.0, "ma": 1.5, "bid_to_cover": 2.8}, **more,
    }


def test_the_report_of_a_stock_arrives_whole_through_the_tool(monkeypatch):
    stock = signals(raw_analysis_price=100, pe_ratio=12.5, reverse_dcf_result={"intrinsic_value_today": 90})
    detail = {"ticker": "ACME", "base_case_summary": "สรุป", "narrative_analysis": LONG}
    told = answers.stock_answer(detail, stock, {"times_margin_fell_hard": 3, "profit_now": "above_usual"})
    monkeypatch.setattr("tools.hermes_bridge.trinity_mcp_server._equity_report_provider", None)
    set_equity_report_provider(lambda ticker: json.dumps(told, ensure_ascii=False))
    tool = next(t for t in get_wrapped_trinity_tools() if t.name == "get_equity_report_summary")
    read = json.loads(tool.invoke({"ticker": "ACME"}))
    assert "_truncation_metadata" not in read and read["narrative_analysis"] == LONG
    assert read["figures"]["pe_ratio"] == 12.5 and "pe_ratio" not in str(read["units"])
    assert "หุ้นวัฏจักร" in read["cyclical_business"]


def test_an_impossible_figure_is_not_told():
    assert "beta" not in answers.summarize_signals(signals(beta=900.0))


def test_the_economy_starts_with_the_answer_and_leaves_out_stale_figures():
    told = answers.macro_answer({
        "overall_regime": "Reflation", "observable_registry": {"x": LONG * 50},
        "asset_allocation": [{"asset_class": "Gold", "stance": "Overweight", "source_refs": ["a"]}],
        "dashboard_indicators": [
            {"label": "VIX", "display_value": "16.1", "unit": "pts", "observed_at": "2027-01-01", "is_valid": True},
            {"label": "OLD", "display_value": "9", "unit": "%", "observed_at": "2021-01-01", "is_valid": False},
        ],
    })
    assert told["overall_regime"] == "Reflation" and told["asset_allocation"] == [{"asset_class": "Gold", "stance": "Overweight"}]
    assert told["indicators"] == ["VIX: 16.1 pts (2027-01-01)"]
    assert len(json.dumps(told, ensure_ascii=False)) < answers.ANSWER_CHARS


def test_look_through_says_how_many_stocks_are_not_listed():
    rows = [{"ticker": f"S{n}", "total_weight_pct": n} for n in range(25)]
    told = answers.look_through_answer({"portfolio_id": "default", "holdings_exposure": rows})
    assert told["stocks_by_weight"][0]["ticker"] == "S24" and told["smaller_stocks_not_listed"] == 5


def test_made_up_sample_figures_do_not_reach_the_advisor():
    rows = [{"series_id": "SYN", "evidence_label": "SYNTHETIC", "asof_value": 1.5}, {"series_id": "REAL", "evidence_label": "OFFICIAL"}]
    told = answers.morning_answer({"packet_sha256": "x", "macro_delta": {"vintage_walk": rows}, "thesis_coverage": {}})
    assert [row["series_id"] for row in told["macro_delta"]["vintage_walk"]] == ["REAL"] and "packet_sha256" not in told
    assert answers.morning_answer({"macro_delta": {"vintage_walk": rows[:1]}})["macro_delta"] == {}


def test_each_figure_of_the_economy_is_sent_once_with_its_past():
    quant = {"regions": {}, "global_geopolitics_score": -1, "recession_probability": 0.2, "us_recession_risk_score": 0.2,
             "market_observables": [_row("good"), _row("old", is_valid=False, stale_reason="old")]}
    allocator = macro_figures_for_ai(prepare_allocator_quant_payload({"quant_score": quant}, eval_date_override="2027-01-01")[0])
    for sent in (allocator, macro_figures_for_ai(quant)):
        text = json.dumps(sent, ensure_ascii=False)
        assert text.count('"observable_id": "good"') == 1 and "raw_unit" not in text
        assert "geopolitics" not in text and "recession_probability" not in text and "growth_score" in text
    assert allocator["valid_observables"][0]["previous"] == 2.0 and allocator["valid_observables"][0]["moving_average"] == 1.5
    assert allocator["invalid_observables"][0]["stale_reason"] == "old"
    assert allocator["valid_observables"][0]["details"] == {"bid_to_cover": 2.8}


def test_what_was_said_before_is_found_in_the_folder_of_its_month(tmp_path, monkeypatch):
    monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(tmp_path))
    day = datetime.now(timezone.utc) - timedelta(days=7)
    folder = tmp_path / "30_Knowledge_Base/Macroeconomics/Daily_Snapshots" / day.strftime("%Y/%m")
    folder.mkdir(parents=True)
    said = {"evaluated_at": day.isoformat(), "market_sentiment": "bearish", "dominant_themes": [{"theme_title": "T", "age_hours": 3}]}
    (folder / f"Macro_Baseline_{day:%Y-%m-%d}.md").write_text(f"# x\n```json\n{json.dumps(said)}\n```\n", encoding="utf-8")
    found = json.loads(baselines.get_macro_baselines.invoke({}))
    assert found["short_baseline_7d"]["dominant_themes"] == [{"theme_title": "T"}]
    assert found["short_baseline_7d"]["market_sentiment"] == "bearish"
    assert found["medium_baseline_30d"]["market_sentiment"] is None  # not known is not neutral


def test_the_ai_is_not_offered_the_list_that_the_system_fills():
    assert "observable_registry" not in MacroStrategyDirection.model_json_schema()["properties"]
    assert "observable_registry" in MacroStrategyDirection.model_fields


def test_places_and_units_of_the_market_figures():
    assert _extract_region({"_H2": "🌏 Asia Pacific ex-Japan"}, "Regional_Macro_Snapshot") == "Global"
    assert _extract_region({"_H2": "🇯🇵 Japan"}, "Regional_Macro_Snapshot") == "Japan"
    for indicator in ("SET Index (`^SET.BK`)", "Japan (iShares MSCI Japan) (`EWJ`)", "Housing Starts (K units/yr) (`HOUST`)"):
        assert _infer_unit("100", indicator)


def test_the_group_of_a_figure_follows_what_it_measures():
    groups = {
        "Gold Futures (USD/oz) (`GC=F`)": "commodities", "WTI Crude Oil (USD/bbl) (`CL=F`)": "commodities",
        "Euro Area CPI (YoY %) (`CP0000EZ19M086NEST`)": "cash", "Europe (Vanguard FTSE Europe) (`VGK`)": "equities",
        "M2 Money Supply (B USD) (`M2SL`)": "cash", "EUR/USD (`EURUSD=X`)": "fx", "US Dollar Index (DXY) (`DX-Y.NYB`)": "fx",
    }
    assert {name: _infer_asset_bucket(name, "Global_Macro_Snapshot") for name in groups} == groups


def test_a_helper_of_the_advisor_reads_the_answer_whole_too(monkeypatch):
    from types import SimpleNamespace as NS

    from tools.hermes_bridge import gemini_stream_engine as engine

    read = []

    class Model:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            if len(messages) > 2:
                read.append(messages[-1].content)
                return NS(content="done", tool_calls=[])
            return NS(content="", tool_calls=[{"name": "t", "args": {}, "id": "1"}])

    monkeypatch.setattr(engine, "get_llm", lambda **_: Model())
    monkeypatch.setattr("core.security.sanitize_messages_for_llm", lambda messages: messages)
    engine.run_readonly_subagents_sync([{"id": "a", "goal": "g"}], [NS(name="t", invoke=lambda args: "x" * 9000)], "gemini-test")
    assert read == ["x" * 9000]


def test_thai_inflation_is_the_headline_figure_in_any_order():
    from schemas.macro_schemas import MarketObservable
    from tools.macro.scoring import _calculate_matrix_scores_from_observables as scores

    headline = _row("obs_th_cpi_moc", indicator="Thailand CPI Inflation YoY", value="3.0", metadata={"val": 3.0, "prev": 4.0, "ma": 3.5})
    core = _row("obs_th_core_cpi_moc", indicator="Thailand Core CPI YoY", value="2.0", metadata={"val": 2.0, "prev": 1.0, "ma": 1.5})
    rows = [MarketObservable.model_validate({**row, "region": "Thailand"}) for row in (headline, core)]
    found = [scores(order)["Thailand"]["inflation"] for order in (rows, rows[::-1])]
    assert found[0] == found[1] > 0
