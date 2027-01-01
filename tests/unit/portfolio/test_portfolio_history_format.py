"""The history file keeps each trade list once; old files, new files and mixtures read the same."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from scripts import compact_portfolio_history as conversion
from tools.archivist.recovery_bundle import _portfolio_runtime_state
from tools.archivist.vault_paths import VaultPaths
from tools.portfolio.history_codec import PortfolioHistoryError, canonical
from tools.portfolio.transaction_store import PortfolioTransactionStore

ROWS = [{"Symbol": "AAA", "Units": "10", "Note": "ซื้อครั้งแรก"}, {"Symbol": "BBB", "Units": "5", "Note": None}]
OLD_SCHEMA = """
    CREATE TABLE portfolio_events (
        event_id TEXT PRIMARY KEY, portfolio_id TEXT NOT NULL, sequence INTEGER NOT NULL,
        event_type TEXT NOT NULL, payload_json TEXT NOT NULL, occurred_at TEXT NOT NULL,
        UNIQUE(portfolio_id, sequence)
    )"""


def _store(folder: Path) -> PortfolioTransactionStore:
    return PortfolioTransactionStore(vault_paths=VaultPaths(folder / "memories"), runtime_root=folder / "runtime")


@pytest.fixture
def store(tmp_path: Path) -> PortfolioTransactionStore:
    return _store(tmp_path)


def _sql(store: PortfolioTransactionStore, statement: str, *params: Any) -> list[Any]:
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        return conn.execute(statement, params).fetchall()


def _some_history(store: PortfolioTransactionStore) -> None:
    store.append_state("p1", {"cash": "1.10"}, ledger_rows=ROWS[:1])
    store.append_state("p1", {"cash": "2.20"}, ledger_rows=ROWS)
    store.append_event("p1", "system_journal_event", {"text": "x"})
    store.append_event("p1", "state_snapshot", {"state": {"cash": "3.30"}})
    store.append_state("p1", {"cash": "4.40"}, ledger_rows=[])
    store.append_state("p1", {"cash": "5.50"}, ledger_rows=[dict(ROWS[0], Units="7"), ROWS[1]])
    store.append_state("p2", {"cash": "9"}, ledger_rows=ROWS)
    store.append_state(
        "p2",
        {"cash": "19"},
        ledger_rows=ROWS,
        command_receipt={"idempotency_key": "k", "request_hash": "h", "command_id": "c"},
        related_events=[
            {
                "event_type": "cash_flow_recorded",
                "payload": {
                    "idempotency_key": "flow",
                    "request_digest": "d",
                    "action": "deposit",
                    "amount_native_decimal": "10",
                    "currency": "THB",
                    "occurred_at_utc": "2026-01-01T00:00:00Z",
                    "flow_kind": "external",
                    "flow_coverage_status": "complete",
                },
            }
        ],
    )


def _facts(store: PortfolioTransactionStore) -> list[Any]:
    """Everything a reader can ask for, at every point in time."""
    facts: list[Any] = [_portfolio_runtime_state(store.db_path), store.list_cash_flow_events("p2")]
    for pid in ("p1", "p2"):
        mark = store.checkpoint(pid)
        facts.append((mark.sequence, mark.event_log_hash, mark.state_hash))
        for through in range(mark.sequence + 1):
            facts.append((store.replay(pid, through_sequence=through), store.replay_ledger(pid, through_sequence=through)))
    return facts


def test_price_updates_share_one_trade_list(store: PortfolioTransactionStore) -> None:
    for price in range(100):
        store.append_state("p1", {"price": price}, ledger_rows=ROWS)
    store.append_state("p2", {}, ledger_rows=ROWS)
    assert _sql(store, "SELECT COUNT(*) FROM portfolio_ledgers") == [(1,)]
    assert store.replay("p1", through_sequence=40) == {"price": 39}
    assert store.replay_ledger("p1") == ROWS


def test_a_failed_save_leaves_no_trade_list_behind(store: PortfolioTransactionStore) -> None:
    with pytest.raises(RuntimeError, match="transaction conflict"):
        store.append_state("p1", {}, ledger_rows=ROWS, expected_sequence=5)
    with pytest.raises(ValueError):
        store.append_state("p1", {}, ledger_rows=ROWS, related_events=[{"event_type": "", "payload": {}}])
    assert _sql(store, "SELECT COUNT(*) FROM portfolio_ledgers") == [(0,)]
    assert store.latest_sequence("p1") == 0


@pytest.mark.parametrize(
    "damage",
    [
        "DELETE FROM portfolio_ledgers",
        "UPDATE portfolio_ledgers SET rows_blob = x'00'",
        "UPDATE portfolio_ledgers SET rows_blob = (SELECT rows_blob FROM portfolio_ledgers WHERE ledger_hash <> 'x' LIMIT 1)",
        "UPDATE portfolio_events SET payload_json = x'00'",
    ],
)
def test_damage_is_an_error_and_never_an_empty_trade_list(store: PortfolioTransactionStore, damage: str) -> None:
    store.append_state("p1", {"cash": 1}, ledger_rows=ROWS[:1])
    store.append_state("p1", {"cash": 1}, ledger_rows=ROWS)
    _sql(store, damage)
    with pytest.raises(PortfolioHistoryError):
        for sequence in (1, 2):
            store.replay_ledger("p1", through_sequence=sequence)


def test_an_old_file_opens_reads_the_same_and_grows_in_the_new_format(tmp_path: Path) -> None:
    path = tmp_path / "runtime" / "portfolio" / "transactions.sqlite3"
    path.parent.mkdir(parents=True)
    old = [
        ("e1", "p1", 1, "state_snapshot", canonical({"state": {"cash": 1}, "ledger_rows": ROWS}), "t1"),
        ("e2", "p1", 2, "state_snapshot", canonical({"state": {"cash": 2}}), "t2"),
    ]
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(OLD_SCHEMA)
        conn.executemany("INSERT INTO portfolio_events VALUES (?, ?, ?, ?, ?, ?)", old)
    # A backup is read as it is, without being changed first.
    before = _portfolio_runtime_state(path)
    assert before["streams"]["p1"]["event_count"] == 2

    store = _store(tmp_path)
    assert _portfolio_runtime_state(path) == before
    assert (store.replay("p1"), store.replay_ledger("p1")) == ({"cash": 2}, ROWS)
    store.append_state("p1", {"cash": 3}, ledger_rows=ROWS[:1])
    assert store.replay_ledger("p1") == ROWS[:1]
    assert store.replay_ledger("p1", through_sequence=2) == ROWS


def test_older_code_fails_on_a_new_event_instead_of_reading_an_older_trade_list(store: PortfolioTransactionStore) -> None:
    store.append_state("p1", {}, ledger_rows=ROWS)
    with pytest.raises(sqlite3.OperationalError, match="malformed JSON"):
        _sql(store, "SELECT sequence FROM portfolio_events WHERE json_type(payload_json, '$.ledger_rows') IS NOT NULL")


def test_converting_there_and_back_changes_nothing_a_reader_sees(store: PortfolioTransactionStore, tmp_path: Path) -> None:
    _some_history(store)
    facts = _facts(store)

    kept = conversion.convert_in_place(store.db_path, tmp_path / "backups", expand=True)
    assert _facts(store) == facts
    assert _sql(store, "SELECT COUNT(*) FROM portfolio_ledgers") == [(0,)]
    assert _sql(store, "SELECT DISTINCT typeof(payload_json) FROM portfolio_events") == [("text",)]
    # New events after the old ones: the mixture every installation has at first.
    store.append_state("p1", {"cash": "6"}, ledger_rows=ROWS)
    mixed = _facts(store)

    conversion.convert_in_place(store.db_path, tmp_path / "backups", expand=False)
    assert _facts(store) == mixed
    assert _sql(store, "SELECT COUNT(*) FROM portfolio_events WHERE ledger_hash IS NULL") == [(3,)]
    assert kept.is_file() and len(list((tmp_path / "backups").iterdir())) == 2
    assert not list(store.db_path.parent.glob("*converting*"))


def _bytes_of(store: PortfolioTransactionStore) -> bytes:
    conversion._close_for_others(store.db_path)
    return store.db_path.read_bytes()


def test_a_conversion_that_differs_or_breaks_off_replaces_nothing(
    store: PortfolioTransactionStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _some_history(store)
    original = _bytes_of(store)
    convert_copy = conversion.convert_copy

    def one_row_lost(source: Path, destination: Path, *, expand: bool) -> None:
        convert_copy(source, destination, expand=expand)
        with closing(sqlite3.connect(destination)) as conn, conn:
            conn.execute("DELETE FROM portfolio_events WHERE portfolio_id='p2' AND sequence=3")

    monkeypatch.setattr(conversion, "convert_copy", one_row_lost)
    with pytest.raises(conversion.HistoryConversionError, match="differ"):
        conversion.convert_in_place(store.db_path, tmp_path / "backups", expand=False)
    monkeypatch.setattr(conversion, "convert_copy", convert_copy)

    def power_cut(*_: Any) -> None:
        raise OSError("power cut")

    monkeypatch.setattr(conversion.os, "replace", power_cut)
    with pytest.raises(OSError, match="power cut"):
        conversion.convert_in_place(store.db_path, tmp_path / "backups", expand=False)
    assert store.db_path.read_bytes() == original


def test_a_file_in_use_is_not_converted(store: PortfolioTransactionStore, tmp_path: Path) -> None:
    _some_history(store)
    with closing(sqlite3.connect(store.db_path)) as reader:
        reader.execute("SELECT COUNT(*) FROM portfolio_events").fetchall()
        with pytest.raises(conversion.HistoryConversionError, match="another program"):
            conversion.convert_in_place(store.db_path, tmp_path / "backups", expand=False)
    assert not (tmp_path / "backups").exists()


def test_a_change_to_any_table_is_noticed(store: PortfolioTransactionStore, tmp_path: Path) -> None:
    _some_history(store)
    for number, table in enumerate(conversion.OTHER_TABLES):
        copy = tmp_path / f"copy{number}.sqlite3"
        conversion.convert_copy(store.db_path, copy, expand=False)
        assert conversion.compare(store.db_path, copy) > 0
        with closing(sqlite3.connect(copy)) as conn, conn:
            conn.execute("DROP TRIGGER trg_cash_flow_events_immutable_delete")
            conn.execute(f"DELETE FROM {table}")
        with pytest.raises(conversion.HistoryConversionError, match="differ"):
            conversion.compare(store.db_path, copy)
