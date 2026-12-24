from __future__ import annotations

import os
from pathlib import Path

import pytest

from tools.portfolio.adapters.markdown.repository_adapter import MarkdownVaultRepositoryAdapter
from tools.portfolio.adapters.sqlite_mirror_decorator import SqliteMirroredPortfolioRepository
from tools.portfolio.domain.ledger_change import LedgerChange
from tools.archivist.vault_paths import VaultPaths
from tools.portfolio.transaction_store import PortfolioTransactionStore
from tools.portfolio.transactional_repository import TransactionalPortfolioRepository


def _repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[TransactionalPortfolioRepository, PortfolioTransactionStore]:
    vault = tmp_path / "memories"
    monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(vault))
    store = PortfolioTransactionStore(vault_paths=VaultPaths(vault), runtime_root=tmp_path / "runtime")
    legacy = SqliteMirroredPortfolioRepository(
        underlying_repo=MarkdownVaultRepositoryAdapter(),
        db_path=str(tmp_path / "mirror.sqlite3"),
    )
    return TransactionalPortfolioRepository(underlying_repo=legacy, store=store), store


def test_transaction_source_bootstrap_and_projection_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, store = _repo(tmp_path, monkeypatch)
    initial = repo.load_state("default")
    assert store.checkpoint("default").sequence == 1
    with repo.unit_of_work("default") as uow:
        state = uow.load_state()
        state.name = "External source"
        uow.commit(state, LedgerChange(kind="unchanged"))
    assert store.checkpoint("default").sequence == 2
    assert repo.load_state("default").name == "External source"
    assert store.replay("default")["name"] == "External source"
    assert initial.last_updated


def test_transaction_source_ledger_replay_is_not_markdown_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, store = _repo(tmp_path, monkeypatch)
    repo.load_state("default")
    row = {"Transaction_ID": "tx-1", "Symbol": "AAPL", "Action": "BUY"}
    with repo.unit_of_work("default") as uow:
        state = uow.load_state()
        uow.commit(state, LedgerChange(kind="append", row=row))
    result = repo.read_trade_log("default", symbol="aapl")
    assert len(result) == 1
    assert result[0]["Transaction_ID"] == result[0]["transaction_id"] == "tx-1"
    assert result[0]["Symbol"] == result[0]["symbol"] == "AAPL"
    assert result[0]["Action"] == result[0]["action"] == "BUY"
    assert store.replay_ledger("default") == [row]


def test_a_held_back_exchange_rate_survives_a_restart_and_is_then_accepted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import date

    from tools.portfolio.domain.calculations import confirm_refresh_fx

    repo, _ = _repo(tmp_path, monkeypatch)
    repo.load_state("default")
    _, waiting = confirm_refresh_fx(34.0, 40.0, None, date(2026, 12, 21))
    with repo.unit_of_work("default") as uow:
        state = uow.load_state()
        state.fx_to_confirm = waiting
        uow.commit(state, LedgerChange(kind="unchanged"))

    reopened, _ = _repo(tmp_path, monkeypatch)
    kept = reopened.load_state("default").fx_to_confirm
    assert kept == waiting
    assert MarkdownVaultRepositoryAdapter().load_state("default").fx_to_confirm == waiting
    assert confirm_refresh_fx(34.0, 40.1, kept, date(2026, 12, 22)) == (True, None)
