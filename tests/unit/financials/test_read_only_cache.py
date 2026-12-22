"""Export cache reads preserve rows, schemas, files, and connection boundaries."""
from contextlib import closing
import json
import sqlite3
from unittest.mock import patch

import pytest

from tools.market.financials.adapters.sqlite_cache_adapter import SQLiteCacheAdapter
from tools.market.financials.domain.models import FINANCIALS_SCHEMA_VERSION, FinancialStatementsDTO
from tools.market.financials.ports.cache_port import CacheEntry


@pytest.fixture
def cache_database(tmp_path):
    path = tmp_path / "retained cache #1.sqlite"
    adapter = SQLiteCacheAdapter(db_path=str(path))
    dto = FinancialStatementsDTO(ticker="ZZTEST", market="US", currency="USD",
                                 provider_symbol="ZZTEST", data_status="ok")
    # The normal writer borrows connections. Close the fixture's writer so
    # the later Windows rename check measures only the read-only reader.
    with closing(adapter._get_conn()) as connection:
        with patch.object(adapter, "_get_conn", return_value=connection):
            adapter.save("US", "ZZTEST", CacheEntry(dto, "edgartools", 1700000000.0))
    return path, adapter


def test_valid_read_only_cache_preserves_file_and_closes_connection(cache_database):
    path, adapter = cache_database
    before = path.read_bytes()
    with patch.object(adapter, "_get_conn", side_effect=AssertionError("Mutating connection used")), patch.object(
        adapter, "delete", side_effect=AssertionError("Export attempted deletion"),
    ):
        entry = adapter.get_read_only("us", "zztest")
    assert entry.statements.ticker == "ZZTEST"
    assert entry.statements.schema_version == FINANCIALS_SCHEMA_VERSION
    assert entry.statements.synced_at == "2023-11-14T22:13:20Z"
    assert path.read_bytes() == before
    # Windows refuses renaming an SQLite database when the reader leaked a handle.
    moved = path.with_name("released.sqlite")
    path.rename(moved)
    moved.rename(path)


@pytest.mark.parametrize("payload", ["{broken", "[]", '{"schema_version":5}', '{"schema_version":7}'])
def test_invalid_cache_read_reports_failure_without_deleting_or_rewriting(cache_database, payload):
    path, adapter = cache_database
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE financial_statements_cache SET data_json=?", (payload,))
    before = path.read_bytes()
    files_before = set(path.parent.iterdir())
    with patch.object(adapter, "delete", side_effect=AssertionError("Export attempted deletion")):
        with pytest.raises(ValueError, match="Cannot decode retained financial cache"):
            adapter.get_read_only("US", "ZZTEST")
    assert path.read_bytes() == before
    assert set(path.parent.iterdir()) == files_before
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT data_json FROM financial_statements_cache").fetchone()[0] == payload


def test_absent_database_or_table_is_not_created_by_read_only_lookup(tmp_path):
    missing = tmp_path / "uncreated" / "missing.sqlite"
    assert SQLiteCacheAdapter(db_path=str(missing)).get_read_only("US", "ZZTEST") is None
    assert not missing.parent.exists()
    path = tmp_path / "no-cache-table.sqlite"
    with closing(sqlite3.connect(path)):
        pass
    before = path.read_bytes()
    assert SQLiteCacheAdapter(db_path=str(path)).get_read_only("US", "ZZTEST") is None
    assert path.read_bytes() == before
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() == []


def test_missing_symbol_returns_none_and_read_only_access_never_uses_a_shared_factory(cache_database):
    path, adapter = cache_database
    before = path.read_bytes()
    assert adapter.get_read_only("US", "ABSENT") is None
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="file-backed"):
        SQLiteCacheAdapter(conn_factory=lambda: None).get_read_only("US", "ZZTEST")
