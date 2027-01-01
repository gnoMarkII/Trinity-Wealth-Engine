"""Opening a new SQLite file from several places at once must wait, not fail."""
import sqlite3
import threading

import pytest

from api.db.connection import get_connection
from tools._sqlite import switch_to_wal
from tools.archivist.vault_paths import VaultPaths
from tools.market.company_data.sqlite_store import SqliteCompanyStore
from tools.portfolio.transaction_store import PortfolioTransactionStore


def _hold(path):
    """Another connection in the middle of writing."""
    conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
    conn.execute("BEGIN EXCLUSIVE")
    return conn


def _mode(path):
    conn = sqlite3.connect(path)
    try:
        return conn.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        conn.close()


def _release_soon(holder):
    timer = threading.Timer(0.3, holder.close)
    timer.start()
    return timer


def test_waits_until_the_other_connection_is_done(tmp_path):
    path = tmp_path / "a.sqlite"
    timer = _release_soon(_hold(path))
    conn = sqlite3.connect(path, timeout=0)
    try:
        switch_to_wal(conn, wait_seconds=10)
    finally:
        conn.close()
        timer.join()
    assert _mode(path) == "wal"


def test_gives_up_after_the_wait(tmp_path):
    path = tmp_path / "a.sqlite"
    holder = _hold(path)
    conn = sqlite3.connect(path, timeout=0)
    try:
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            switch_to_wal(conn, wait_seconds=0.1)
    finally:
        conn.close()
        holder.close()


def test_another_error_is_not_retried():
    class Broken:
        calls = 0

        def execute(self, _sql):
            self.calls += 1
            raise sqlite3.OperationalError("disk I/O error")

    broken = Broken()
    with pytest.raises(sqlite3.OperationalError, match="disk"):
        switch_to_wal(broken)
    assert broken.calls == 1


def _open_portfolio(root):
    PortfolioTransactionStore(vault_paths=VaultPaths(root / "vault"), runtime_root=root / "runtime")


def _open_company(root):
    SqliteCompanyStore(str(root / "company.sqlite"))._connect().close()


def _open_state(root):
    conn = get_connection(str(root / "state.db"))
    try:
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        conn.close()


@pytest.mark.parametrize("open_store", [_open_portfolio, _open_company, _open_state])
def test_many_first_uses_at_the_same_time(tmp_path, open_store):
    errors = []
    for attempt in range(8):
        root = tmp_path / str(attempt)
        (root / "vault").mkdir(parents=True)
        start = threading.Barrier(12)

        def use():
            start.wait()
            try:
                open_store(root)
            except Exception as exc:
                errors.append(repr(exc))

        threads = [threading.Thread(target=use) for _ in range(12)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert errors == []
