"""Retained equity corpus must not depend on note age or catalog freshness."""
from pathlib import Path
from unittest.mock import patch

from tools._atomic_io import _atomic_write_to
from tools.archivist.catalog_adapter import SqliteNoteCatalogAdapter
from tools.market.adapters.equity_corpus_adapter import EquityCorpusAdapter
from tools.market.adapters.equity_vault_query_adapter import EquityVaultQueryAdapter


def test_partial_catalog_merges_unindexed_and_partitioned_sidecars(tmp_path):
    base = tmp_path / "30_Knowledge_Base/Stocks/ZZTEST/Analysis"
    indexed = base / "ZZTEST Equity Analysis 2026-11-14.json"
    unindexed = base / "2026/11/ZZTEST Equity Analysis 2026-11-15.json"
    revision = base / "Revisions/ZZTEST Equity Analysis 2026-11-16.json"
    for path in (indexed, unindexed, revision):
        _atomic_write_to(path, "{}")
    # Use a real isolated catalog. Patching the resolver during a lazy import
    # would leak a mock alias into other adapters imported by that operation.
    db = tmp_path / ".system/vault_catalog.db"
    SqliteNoteCatalogAdapter(db_path=db, vault_root=tmp_path)
    with patch.object(SqliteNoteCatalogAdapter, "get_sidecars", return_value=[
        indexed.relative_to(tmp_path).as_posix(),
    ]):
        result = EquityVaultQueryAdapter(tmp_path)._sidecar_files("ZZTEST")
    assert set(result) == {indexed, unindexed}


def test_corpus_includes_old_research_bodies_and_undated_stock_notes(tmp_path, monkeypatch):
    old_note = tmp_path / "30_Knowledge_Base/Stocks/ZZTEST/Analysis/ZZTEST_2020-01-01.md"
    undated_note = tmp_path / "30_Knowledge_Base/Stocks/ZZTEST/Research/Research.md"
    _atomic_write_to(old_note, "---\ndate: 2020-01-01\nticker: ZZTEST\n---\nFull retained historical research body")
    _atomic_write_to(undated_note, "Undated complete stock research body")
    query = EquityVaultQueryAdapter(tmp_path)
    monkeypatch.setattr(query, "get_detail", lambda ticker: {"ticker": ticker, "quant_signals": {}})
    monkeypatch.setattr(query, "_sidecar_files", lambda ticker: [])
    monkeypatch.setattr(query, "get_news", lambda ticker: None)
    monkeypatch.setattr(EquityCorpusAdapter, "_load_offline_sqlite_financials", lambda *a: None)
    monkeypatch.setattr(EquityCorpusAdapter, "_load_local_promise_scores", lambda *a: None)
    snapshot = EquityCorpusAdapter(query_adapter=query).capture_snapshot("ZZTEST")
    paths = {n["relative_path"]: n for n in snapshot.notes}
    assert old_note.relative_to(tmp_path).as_posix() in paths
    assert undated_note.relative_to(tmp_path).as_posix() in paths
    assert "Full retained historical research body" in paths[old_note.relative_to(tmp_path).as_posix()]["full_body"]


def test_catalog_and_disk_listing_the_same_only_pointer_does_not_drop_it(tmp_path):
    pointer = tmp_path / "30_Knowledge_Base/Stocks/ZZTEST/Analysis/ZZTEST Equity Analysis latest.json"
    _atomic_write_to(pointer, "{}")
    db = tmp_path / ".system/vault_catalog.db"
    SqliteNoteCatalogAdapter(db_path=db, vault_root=tmp_path)
    with patch.object(SqliteNoteCatalogAdapter, "get_sidecars", return_value=[
        pointer.relative_to(tmp_path).as_posix(),
    ]):
        assert EquityVaultQueryAdapter(tmp_path)._sidecar_files("ZZTEST") == [pointer]


def test_default_export_reader_uses_only_v2_sidecars_news_and_notes(tmp_path):
    import json
    reader = EquityCorpusAdapter(vault_path=tmp_path)
    query = reader._vault_adapter
    assert query._v2_only is True
    stock = tmp_path / "30_Knowledge_Base/Stocks/ZZTEST"
    v2_sidecar = stock / "Analysis/ZZTEST Equity Analysis 2026-11-16.json"
    v1_sidecar = stock / "ZZTEST Equity Analysis 2099-11-16.json"
    for path in (v2_sidecar, v1_sidecar):
        _atomic_write_to(path, "{}")
    assert query._sidecar_files("ZZTEST") == [v2_sidecar]
    v2_note = stock / "Research/ZZTEST_2026-11-16.md"
    legacy_note = tmp_path / "20_Stocks/ZZTEST/ZZTEST_2026-11-16.md"
    flat_legacy_note = stock / "ZZTEST Equity Analysis 2099-11-16.md"
    for path in (v2_note, legacy_note, flat_legacy_note):
        _atomic_write_to(path, "#ZZTEST research note")
    paths = {item["relative_path"] for item in query.list_extended_notes("ZZTEST", days=0)["items"]}
    assert v2_note.relative_to(tmp_path).as_posix() in paths
    assert legacy_note.relative_to(tmp_path).as_posix() not in paths
    assert flat_legacy_note.relative_to(tmp_path).as_posix() not in paths
    for path, title in [(stock / "News/2026/11/ZZTEST News 2026-11-16.json", "V2-only news"),
                        (stock / "ZZTEST News 2099-11-16.json", "Legacy-only news")]:
        _atomic_write_to(path, json.dumps({"items": [{"title": title, "link": f"https://example.test/{title}"}]}))
    titles = {item["title"] for item in query.get_news("ZZTEST")["items"]}
    assert "V2-only news" in titles and "Legacy-only news" not in titles
