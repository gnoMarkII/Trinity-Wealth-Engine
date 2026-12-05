"""NotebookLM exports only V2 vault data and survives lost runtime pointers."""
import json
from pathlib import Path

import pytest

from application.macro.notebooklm_export_ports import MacroCorpusSnapshot
from tools._atomic_io import _atomic_write_to
from tools.macro.adapters.macro_corpus_adapter import MacroCorpusAdapter
from tools.macro.adapters.strategy_vault_adapter import StrategyVaultAdapter
from tools.macro.notebooklm_bundle_formatter import format_structured_appendix


def write_json(path, payload):
    _atomic_write_to(path, json.dumps(payload))


def test_v2_series_retains_all_partitioned_history_vintages_and_source_metadata(tmp_path):
    canonical = tmp_path / "30_Knowledge_Base/Macroeconomics/Indicator_Series"
    legacy = tmp_path / "30_Knowledge_Base/Strategies/Macro_Indicator_Series"
    old = {"observed_at": "2020-01-01", "value": "1.00"}
    first_vintage = {"observed_at": "2026-01-01", "value": "2.00"}
    revised_vintage = {"observed_at": "2026-01-01", "value": "2.01", "published_at": "2026-11-16"}
    write_json(canonical / "test_series.json", {"series_key": "test_series", "points": [old, first_vintage]})
    write_json(canonical / "2026/11/test_series.json", {
        "series_key": "test_series", "points": [old, revised_vintage], "lineage": "official-v2-source",
    })
    write_json(legacy / "test_series.json", {"points": [{"observed_at": "2010-01-01", "value": "legacy-v1"}]})
    adapter = MacroCorpusAdapter(tmp_path, shared_cache=object())
    series = adapter._read_indicator_series(StrategyVaultAdapter(tmp_path), None)
    assert len(series) == 1
    assert {json.dumps(point, sort_keys=True) for point in series[0]["points"]} == {json.dumps(point, sort_keys=True) for point in [old, first_vintage, revised_vintage]}
    assert len(series[0]["points"]) == 3
    assert len(series[0]["retained_sources"]) == 2
    appendix = format_structured_appendix(MacroCorpusSnapshot(snapshot_at="today", indicator_series=series))
    assert "official-v2-source" in appendix and "2.01" in appendix and "2020-01-01" in appendix
    assert "legacy-v1" not in appendix


def test_missing_v2_series_never_falls_back_to_v1_or_a_one_year_window(tmp_path):
    write_json(tmp_path / "30_Knowledge_Base/Strategies/Macro_Indicator_Series/only_legacy.json", {
        "points": [{"observed_at": "2020-01-01", "value": "legacy-v1"}],
    })
    warnings = []
    adapter = MacroCorpusAdapter(tmp_path, shared_cache=object())
    series = adapter._read_indicator_series(StrategyVaultAdapter(tmp_path), {
        "dashboard_indicators": [{"series_key": "only_legacy"}],
    }, warnings=warnings)
    assert series[0]["points"] == []
    assert warnings and "Vault V2" in warnings[0]


def test_retired_historical_indicator_without_v2_series_does_not_emit_warning(tmp_path):
    canonical = tmp_path / "30_Knowledge_Base/Macroeconomics/Indicator_Series"
    write_json(canonical / "active_series.json", {
        "series_key": "active_series",
        "points": [{"observed_at": "2026-12-04", "value": "3.48"}],
    })
    warnings = []
    adapter = MacroCorpusAdapter(tmp_path, shared_cache=object())
    latest = {"dashboard_indicators": [{"series_key": "active_series", "label": "Active Series"}]}
    historical = [
        {
            "dashboard_indicators": [
                {"series_key": "obs_country_macro_snapshot_tourism_growth", "label": "Retired Legacy Proxy"},
            ]
        }
    ]
    series = adapter._read_indicator_series(
        StrategyVaultAdapter(tmp_path),
        latest,
        historical_reports=historical,
        warnings=warnings,
    )
    assert warnings == []
    assert [s["series_key"] for s in series] == ["active_series"]


def test_latest_history_and_notes_use_v2_even_when_v1_has_newer_files(tmp_path):
    canonical = tmp_path / "30_Knowledge_Base/Macroeconomics/Strategies"
    legacy = tmp_path / "30_Knowledge_Base/Strategies"
    for folder, prefix, year in [(canonical, "v2", 2026), (legacy, "v1", 2099)]:
        write_json(folder / f"Macro_Strategy_Direction_{prefix}.json", {
            "report_id": prefix, "evaluated_at": f"{year}-11-16",
        })
        _atomic_write_to(folder / f"{prefix}.md", prefix)
    write_json(legacy / "Macro_Strategy_Latest.json", {"strategy_report_id": "macro_report_legacy"})
    assert StrategyVaultAdapter(tmp_path, v2_only=True).latest()["report_id"] == "v2"
    adapter = MacroCorpusAdapter(tmp_path, shared_cache=object())
    assert [r["report_id"] for r in adapter._read_historical_reports(None)] == ["v2"]
    notes = adapter._scan_vault_macro_notes_fallback()
    assert len(notes) == 1 and notes[0]["full_body"] == "v2"


@pytest.mark.parametrize("state", [None, "{invalid", "[]", "{}", '{"latest_snapshot_id":"deleted"}', '{"latest_snapshot_id":"older"}'])
def test_sector_history_recovers_without_rewriting_source_state(tmp_path, state):
    runtime = tmp_path / "v2-runtime/sector_rotation"
    for sid, date in [("older", "2026-01-01"), ("newer", "2026-11-16")]:
        write_json(runtime / f"snapshots/{sid}.json", {
            "snapshot": {"snapshot_id": sid, "as_of_date": date, "rows": []},
            "evidence_ref": {"receipt": f"evidence-{sid}"},
        })
    if state is not None:
        _atomic_write_to(runtime / "state.json", state)
    before = {p.relative_to(runtime).as_posix(): p.read_bytes() for p in runtime.rglob("*") if p.is_file()}
    warnings = []
    adapter = MacroCorpusAdapter(tmp_path, sector_dir=runtime, shared_cache=object())
    data = adapter._read_sector_rotation(warnings)
    assert len(data["historical_snapshots"]) == 2
    expected = "older" if state and '"older"' in state else "newer"
    assert data["latest_snapshot"]["snapshot_id"] == expected
    assert data["evidence_ref"]["receipt"] == f"evidence-{expected}"
    assert data["latest_snapshot_recovered"] == (expected != "older")
    assert bool(warnings) == (expected != "older")
    after = {p.relative_to(runtime).as_posix(): p.read_bytes() for p in runtime.rglob("*") if p.is_file()}
    assert before == after
    appendix = format_structured_appendix(MacroCorpusSnapshot(snapshot_at="today", sector_rotation=data))
    assert "evidence-older" in appendix and "evidence-newer" in appendix


def test_unreadable_v2_series_and_sector_files_are_reported_without_dropping_good_history(tmp_path):
    runtime = tmp_path / "sector"
    write_json(runtime / "snapshots/good.json", {"snapshot": {"snapshot_id": "good"}})
    _atomic_write_to(runtime / "snapshots/bad.json", "{invalid")
    _atomic_write_to(tmp_path / "30_Knowledge_Base/Macroeconomics/Indicator_Series/bad.json", "{invalid")
    adapter = MacroCorpusAdapter(tmp_path, sector_dir=runtime, shared_cache=object())
    warnings = []
    assert adapter._read_indicator_series(StrategyVaultAdapter(tmp_path), None, warnings=warnings) == []
    assert len(adapter._read_sector_rotation(warnings)["historical_snapshots"]) == 1
    assert any("V2 indicator series" in message for message in warnings)
    assert any("sector snapshot bad.json" in message for message in warnings)


def test_absent_v2_sector_runtime_is_read_only_and_never_uses_legacy_data(tmp_path, monkeypatch):
    monkeypatch.delenv("SECTOR_ROTATION_RUNTIME_DIR", raising=False)
    adapter = MacroCorpusAdapter(tmp_path, shared_cache=object())
    assert adapter._sector_dir != Path("data/sector_rotation").resolve()
    assert adapter._read_sector_rotation([]) is None
    assert not adapter._sector_dir.exists()


def test_v2_strategy_pointer_cannot_resolve_a_legacy_receipt(tmp_path, monkeypatch):
    from types import SimpleNamespace
    receipt = SimpleNamespace(is_success=True, note_id="note", revision_id="revision",
                              relative_path="30_Knowledge_Base/Strategies/legacy.md")
    port = SimpleNamespace(get_receipt=lambda **kwargs: receipt)
    monkeypatch.setattr("tools.archivist.composition.build_knowledge_write_port", lambda **kwargs: port)
    with pytest.raises(FileNotFoundError, match="outside Vault V2"):
        StrategyVaultAdapter(tmp_path, v2_only=True).report_by_id("macro_report_legacy")
