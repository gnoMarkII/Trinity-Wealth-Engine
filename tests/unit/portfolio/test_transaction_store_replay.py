"""Snapshot-anchored replay must match a full fold of the event stream."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import pytest

from tools.archivist.vault_paths import VaultPaths
from tools.portfolio.domain.ledger_change import LedgerChange
from tools.portfolio.domain.models import PortfolioState
from tools.portfolio.history_codec import select_events
from tools.portfolio.transaction_store import PortfolioTransactionStore
from tools.portfolio.transactional_repository import TransactionalPortfolioRepository

PID = "p1"


@pytest.fixture
def store(tmp_path: Path) -> PortfolioTransactionStore:
    return PortfolioTransactionStore(
        vault_paths=VaultPaths(tmp_path / "memories"), runtime_root=tmp_path / "runtime"
    )


def _full_fold(
    store: PortfolioTransactionStore, through: Optional[int]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Reference implementation: fold every event from the beginning."""
    state: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for event in store.events(PID, through_sequence=through):
        kind, payload = event["event_type"], event["payload"]
        if kind == "state_snapshot":
            state = dict(payload.get("state") or {})
            if "ledger_rows" in payload:
                rows = [dict(row) for row in (payload.get("ledger_rows") or [])]
        elif kind in {"state_patch", "transaction"}:
            state.update(dict(payload.get("state_patch") or payload.get("state") or {}))
        elif kind == "delete_field":
            state.pop(str(payload.get("field") or ""), None)
        elif kind == "ledger_replace":
            rows = [dict(row) for row in (payload.get("rows") or [])]
        elif kind == "ledger_append" and payload.get("row") is not None:
            rows.append(dict(payload["row"]))
    return state, rows


SNAPSHOT = ("state_snapshot", {"state": {"cash": 1, "note": "a"}, "ledger_rows": [{"id": 1}]})
SNAPSHOT_2 = ("state_snapshot", {"state": {"cash": 2}, "ledger_rows": [{"id": 1}, {"id": 2}]})
SNAPSHOT_NO_LEDGER = ("state_snapshot", {"state": {"cash": 3}})
SNAPSHOT_NULL_LEDGER = ("state_snapshot", {"state": {"cash": 4}, "ledger_rows": None})
PATCH = ("state_patch", {"state_patch": {"cash": 9, "extra": True}})
TRANSACTION = ("transaction", {"state": {"cash": 8}})
DELETE_FIELD = ("delete_field", {"field": "note"})
APPEND = ("ledger_append", {"row": {"id": 7}})
REPLACE = ("ledger_replace", {"rows": [{"id": 5}]})
DELETED = ("portfolio_deleted", {"portfolio_id": PID})
JOURNAL = ("system_journal_event", {"text": "x"})


@pytest.mark.parametrize(
    "stream",
    [
        [],
        [PATCH, APPEND, DELETE_FIELD],
        [SNAPSHOT, PATCH, DELETE_FIELD, APPEND, TRANSACTION, JOURNAL],
        [SNAPSHOT, APPEND, REPLACE, APPEND, SNAPSHOT_2, PATCH, APPEND],
        [SNAPSHOT, APPEND, SNAPSHOT_NO_LEDGER, APPEND, PATCH],
        [PATCH, APPEND, SNAPSHOT_NO_LEDGER, APPEND],
        [SNAPSHOT, SNAPSHOT_NULL_LEDGER, APPEND],
        [SNAPSHOT, DELETED],
        [SNAPSHOT, DELETED, SNAPSHOT_2, PATCH],
    ],
)
def test_replay_matches_full_fold_at_every_sequence(
    store: PortfolioTransactionStore, stream: list[tuple[str, dict[str, Any]]]
) -> None:
    for event_type, payload in stream:
        store.append_event(PID, event_type, payload)
    store.append_state("other", {"cash": 777}, ledger_rows=[{"id": 777}])

    for through in [None, *range(len(stream) + 1)]:
        state, rows = _full_fold(store, through)
        assert store.replay(PID, through_sequence=through) == state
        assert store.replay_ledger(PID, through_sequence=through) == rows
    assert store.latest_sequence(PID) == len(stream)
    assert store.has_events(PID) is bool(stream)


def test_checkpoint_still_hashes_the_whole_stream(store: PortfolioTransactionStore) -> None:
    def digest(value: Any) -> str:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    for event_type, payload in [SNAPSHOT, PATCH, SNAPSHOT_2, JOURNAL]:
        store.append_event(PID, event_type, payload)
    checkpoint = store.checkpoint(PID)
    assert checkpoint.sequence == 4
    assert checkpoint.event_log_hash == digest(store.events(PID))
    assert checkpoint.state_hash == digest(_full_fold(store, None)[0])


def test_states_between_start_from_the_one_in_force_and_skip_older_ones(store: PortfolioTransactionStore) -> None:
    for event in [SNAPSHOT, SNAPSHOT_2, JOURNAL, SNAPSHOT_NO_LEDGER, SNAPSHOT, JOURNAL]:
        store.append_event(PID, *event)

    def sequences(after: int, through: int) -> list[int]:
        return [e["sequence"] for e in store.state_snapshots_between(PID, after_sequence=after, through_sequence=through)]

    assert sequences(3, 6) == [2, 4, 5]  # 2 was still the state at 3
    assert sequences(4, 4) == [4]
    assert sequences(0, 2) == [1, 2]
    assert next(store.state_snapshots_between(PID, after_sequence=3, through_sequence=3))["payload"] == SNAPSHOT_2[1]


def test_state_checkpoint_agrees_with_the_full_one_without_reading_old_events(
    store: PortfolioTransactionStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = store.state_checkpoint(PID)
    assert (empty.sequence, empty.state_hash) == (0, store.checkpoint(PID).state_hash)

    for event_type, payload in [SNAPSHOT, PATCH, SNAPSHOT_2, JOURNAL]:
        store.append_event(PID, event_type, payload)
    full = store.checkpoint(PID)

    decoded: list[int] = []

    def watched(*args: Any) -> list[dict[str, Any]]:
        events = select_events(*args)
        decoded.extend(event["sequence"] for event in events)
        return events

    monkeypatch.setattr("tools.portfolio.transaction_store.select_events", watched)
    quick = store.state_checkpoint(PID)
    assert (quick.sequence, quick.state_hash) == (full.sequence, full.state_hash)
    assert decoded == [3, 4]


class _UnderlyingUow:
    def __enter__(self) -> "_UnderlyingUow":
        return self

    def __exit__(self, *_: Any) -> None:
        return None

    def read_trade_log_locked(self) -> list[dict[str, Any]]:
        return []

    def load_state(self) -> PortfolioState:
        return PortfolioState(name="legacy", last_updated="2026-01-01T00:00:00Z")

    def commit(self, *_: Any) -> None:
        return None


class _UnderlyingRepo:
    def unit_of_work(self, portfolio_id: str) -> _UnderlyingUow:
        return _UnderlyingUow()

    def portfolio_exists(self, portfolio_id: str) -> bool:
        return False

    def delete_portfolio(self, portfolio_id: str) -> None:
        return None


@pytest.fixture
def repo(store: PortfolioTransactionStore) -> TransactionalPortfolioRepository:
    return TransactionalPortfolioRepository(_UnderlyingRepo(), store=store)  # type: ignore[arg-type]


def test_reads_and_commits_never_load_full_history(
    repo: TransactionalPortfolioRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo.load_state(PID)

    def fail(*_: Any, **__: Any) -> None:
        raise AssertionError("full event history was loaded")

    monkeypatch.setattr(repo.store, "events", fail)
    with repo.unit_of_work(PID) as uow:
        state = uow.load_state()
        state.name = "renamed"
        uow.commit(state, LedgerChange(kind="append", row={"Symbol": "AAPL"}))

    # The commit is visible on the very next read: there is no cache to go stale.
    assert repo.load_state(PID).name == "renamed"
    assert [row["Symbol"] for row in repo.read_trade_log(PID)] == ["AAPL"]
    assert repo.portfolio_exists(PID)


def test_stale_unit_of_work_conflicts_even_after_non_snapshot_event(
    repo: TransactionalPortfolioRepository,
) -> None:
    repo.load_state(PID)
    repo.store.append_event(PID, *JOURNAL)
    with repo.unit_of_work(PID) as uow:
        state = uow.load_state()
        uow.commit(state)  # sequence counts every event type, so this must not conflict

    with repo.unit_of_work(PID) as uow:
        state = uow.load_state()
        repo.store.append_event(PID, *JOURNAL)
        with pytest.raises(RuntimeError, match="transaction conflict"):
            uow.commit(state)


def test_deleted_then_recreated_portfolio(repo: TransactionalPortfolioRepository) -> None:
    repo.load_state(PID)
    assert repo.portfolio_exists(PID)
    repo.delete_portfolio(PID)
    assert not repo.portfolio_exists(PID)
    assert repo._state_from_store(PID) is None
    repo.load_state(PID)
    assert repo.portfolio_exists(PID)


def test_rename_and_reset_after_non_snapshot_event(
    store: PortfolioTransactionStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tools.portfolio.adapters.markdown.repository_adapter import MarkdownVaultRepositoryAdapter

    monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(tmp_path / "memories"))
    repo = TransactionalPortfolioRepository(MarkdownVaultRepositoryAdapter(), store=store)
    pid = repo.create_portfolio("Before", portfolio_id="port_replay").id
    with repo.unit_of_work(pid) as uow:
        uow.commit(uow.load_state(), LedgerChange(kind="append", row={"Symbol": "AAPL"}))

    store.append_event(pid, *JOURNAL)
    repo.rename_portfolio(pid, "After")
    assert repo.load_state(pid).name == "After"
    assert [row["Symbol"] for row in repo.read_trade_log(pid)] == ["AAPL"]

    store.append_event(pid, *JOURNAL)
    epoch = repo.backup_and_reset_clean_slate(pid).pvd_import_epoch
    assert repo.load_state(pid).pvd_import_epoch == epoch
    assert repo.read_trade_log(pid) == []
