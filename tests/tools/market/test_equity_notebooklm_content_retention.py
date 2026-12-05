"""Distinct report payloads and retained financial cache must survive export."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from unittest.mock import patch

import pytest

from tools._atomic_io import _atomic_write_to
from tools.market.adapters.equity_corpus_adapter import EquityCorpusAdapter
from tools.market.adapters.equity_vault_query_adapter import EquityVaultQueryAdapter
from tools.market.financials.adapters.sqlite_cache_adapter import SQLiteCacheAdapter
from tools.market.financials.domain.models import FinancialStatementsDTO
from tools.market.financials.ports.cache_port import CacheEntry
from tools.market.notebooklm_bundle_builder import EquityExportBundleBuilder


def write_json(path, payload):
    _atomic_write_to(path, json.dumps(payload))


def test_pending_and_available_reports_at_same_timestamp_are_both_retained_and_uploaded(tmp_path):
    folder = tmp_path / "30_Knowledge_Base/Stocks/ZZTEST/Analysis"
    pending = {"ticker": "ZZTEST", "analysis_date": "2026-11-16", "narrative_status": "pending",
               "quant_signals": {"evaluated_at": "2026-11-16T00:00:00Z"}, "narrative_analysis": ""}
    available = {**pending, "narrative_status": "available", "narrative_analysis": "Complete retained research narrative",
                 "base_case_summary": "Complete thesis summary"}
    write_json(folder / "ZZTEST Equity Analysis 2026-11-16_ffffff.json", pending)
    write_json(folder / "ZZTEST Equity Analysis 2026-11-16_aaaaaa.json", available)
    # Equivalent payload with different formatting/key order is still one version.
    _atomic_write_to(folder / "ZZTEST Equity Analysis 2026-11-16_bbbbbb.json",
                     json.dumps(dict(reversed(list(available.items()))), indent=4))
    reader = EquityCorpusAdapter(vault_path=tmp_path)
    warnings = []
    records = reader._read_historical_analyses("ZZTEST", warnings)
    assert len(records) == 2 and {r["narrative_status"] for r in records} == {"pending", "available"}
    assert warnings == []
    from application.equity.notebooklm_export_ports import EquityCorpusSnapshot
    snapshot = EquityCorpusSnapshot(ticker="ZZTEST", snapshot_at="today", latest_analysis=available,
                                    historical_analyses=records)
    builder = EquityExportBundleBuilder(tmp_path / "exports")
    directory, full_hash, inventory = builder.build_bundle("complete", snapshot)
    for name in ["02-analysis-history.md", "09-structured-appendix.md"]:
        text = (directory / "sources" / name).read_text(encoding="utf-8")
        assert "Complete retained research narrative" in text
        assert "pending" in text and "available" in text
    snapshot.historical_analyses = [pending]
    assert builder.build_bundle("incomplete", snapshot)[1] != full_hash


def test_unreadable_history_is_reported_without_losing_readable_versions(tmp_path):
    folder = tmp_path / "30_Knowledge_Base/Stocks/ZZTEST/Analysis"
    write_json(folder / "ZZTEST Equity Analysis 2026-11-15.json", {"ticker": "ZZTEST", "narrative_analysis": "Retained body"})
    _atomic_write_to(folder / "ZZTEST Equity Analysis 2026-11-16.json", "{invalid")
    warnings = []
    records = EquityCorpusAdapter(tmp_path)._read_historical_analyses("ZZTEST", warnings)
    assert len(records) == 1 and records[0]["narrative_analysis"] == "Retained body"
    assert warnings and "2026-11-16.json" in warnings[0]


@pytest.mark.parametrize("lookup", ["fallback", "composition"])
def test_both_export_financial_readers_preserve_invalid_cached_rows(tmp_path, monkeypatch, lookup):
    path = tmp_path / "state.sqlite"
    dto = FinancialStatementsDTO(ticker="ZZTEST", market="US", currency="USD",
                                 provider_symbol="ZZTEST", data_status="ok")
    SQLiteCacheAdapter(db_path=str(path)).save("US", "ZZTEST", CacheEntry(dto, "edgartools", 1.0))
    payload = '{"schema_version":6,"retained_evidence":"do not delete"}'
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE financial_statements_cache SET data_json=?", (payload,))
    monkeypatch.setenv("WEBUI_STATE_DB_PATH", str(path))
    if lookup == "composition":
        import api.dependencies as dependencies
        lookup_fn = dependencies._read_offline_cached_financials
    else:
        lookup_fn = EquityCorpusAdapter._load_offline_sqlite_financials
    before = path.read_bytes()
    with patch.object(SQLiteCacheAdapter, "get", side_effect=AssertionError("Mutating cache get called")):
        with pytest.raises((ValueError, RuntimeError), match="retained financials"):
            lookup_fn("ZZTEST", "US")
    assert path.read_bytes() == before
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT data_json FROM financial_statements_cache").fetchone()[0] == payload


def test_invalid_preferred_symbol_can_fall_back_to_valid_alias_without_deletion(tmp_path, monkeypatch):
    path = tmp_path / "state.sqlite"
    adapter = SQLiteCacheAdapter(db_path=str(path))
    for symbol in ["ZZTEST", "ZZTEST.BK"]:
        dto = FinancialStatementsDTO(ticker="ZZTEST", market="TH", currency="THB",
                                     provider_symbol=symbol, data_status="ok")
        adapter.save("TH", symbol, CacheEntry(dto, "yfinance", 1.0))
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE financial_statements_cache SET data_json=? WHERE provider_symbol=?",
                     ('{"schema_version":6}', "ZZTEST.BK"))
    monkeypatch.setenv("WEBUI_STATE_DB_PATH", str(path))
    before = path.read_bytes()
    assert EquityCorpusAdapter._load_offline_sqlite_financials("ZZTEST", "TH")["provider_symbol"] == "ZZTEST"
    assert path.read_bytes() == before


def test_financial_read_error_becomes_a_snapshot_warning(tmp_path, monkeypatch):
    query = EquityVaultQueryAdapter(tmp_path, v2_only=True)
    monkeypatch.setattr(query, "get_detail", lambda ticker: {"ticker": ticker, "quant_signals": {}})
    monkeypatch.setattr(query, "_sidecar_files", lambda ticker: [])
    monkeypatch.setattr(query, "get_news", lambda ticker: None)
    monkeypatch.setattr(EquityCorpusAdapter, "_load_offline_sqlite_financials",
                        lambda *args: (_ for _ in ()).throw(ValueError("retained cache cannot be decoded")))
    monkeypatch.setattr(EquityCorpusAdapter, "_load_local_promise_scores", lambda *args: None)
    import tools.market.adapters.transcript_vault_adapter as transcripts
    monkeypatch.setattr(transcripts, "DEFAULT_TRANSCRIPT_CACHE_DIR", tmp_path / "transcripts")
    snapshot = EquityCorpusAdapter(query_adapter=query).capture_snapshot("ZZTEST")
    assert snapshot.financials is None
    assert any("retained cache cannot be decoded" in warning for warning in snapshot.metadata["warnings"])
