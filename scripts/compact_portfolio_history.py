"""Rewrite the portfolio history file in the small format, or back in the old one.

    python scripts/compact_portfolio_history.py check    # convert a copy, compare, throw it away
    python scripts/compact_portfolio_history.py apply    # the same, then put it in place
    python scripts/compact_portfolio_history.py expand   # back to the old format, before older code runs again

``apply`` and ``expand`` need the web server and every other program using the file to be
stopped. The file as it was is kept in ``data/backups``; nothing is ever deleted from there.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sqlite3
import sys
from contextlib import closing
from datetime import datetime
from itertools import zip_longest
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.portfolio.history_codec import (  # noqa: E402
    CARRIES_LEDGER,
    canonical,
    encode_payload,
    ensure_schema,
    select_events,
)

OTHER_TABLES = ("portfolio_command_receipts", "portfolio_cash_flow_events")


class HistoryConversionError(RuntimeError):
    """The file was left as it was."""


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _read_only(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True, timeout=30.0)


def _event_ids(conn: sqlite3.Connection) -> list[str]:
    return [str(row[0]) for row in conn.execute("SELECT event_id FROM portfolio_events ORDER BY portfolio_id, sequence")]


def convert_copy(source: Path, destination: Path, *, expand: bool) -> None:
    """A converted copy of ``source``; tables other than the events are copied as they are."""
    if destination.exists():
        raise HistoryConversionError(f"{destination} is already there; look at it and move it away first")
    with closing(_read_only(source)) as original, closing(sqlite3.connect(destination)) as conn:
        original.backup(conn)
        ensure_schema(conn)
        for event_id in _event_ids(conn):
            [event] = select_events(conn, "WHERE event_id=?", (event_id,))
            stored, ledger_hash = (canonical(event["payload"]), None) if expand else encode_payload(conn, event["payload"])
            conn.execute(
                "UPDATE portfolio_events SET payload_json=?, ledger_hash=? WHERE event_id=?", (stored, ledger_hash, event_id)
            )
        if expand:
            conn.execute("DELETE FROM portfolio_ledgers")
        conn.commit()
        conn.execute("VACUUM")
        conn.execute("PRAGMA journal_mode=DELETE")


def _everything(conn: sqlite3.Connection) -> Iterator[tuple[str, object]]:
    """Every fact in the file, one at a time, in a form that does not depend on the format."""
    for event_id in _event_ids(conn):
        [event] = select_events(conn, "WHERE event_id=?", (event_id,))
        yield "event", canonical(event)
    flags = f"SELECT event_id, {_carries_ledger(conn)} FROM portfolio_events ORDER BY event_id"
    for row in conn.execute(flags):
        yield "has a trade list", (row[0], bool(row[1]))
    for table in OTHER_TABLES:
        for row in conn.execute(f"SELECT * FROM {table} ORDER BY rowid"):
            yield table, tuple(row)


def _carries_ledger(conn: sqlite3.Connection) -> str:
    columns = {row[1] for row in conn.execute("PRAGMA table_info(portfolio_events)")}
    return CARRIES_LEDGER if "ledger_hash" in columns else CARRIES_LEDGER.replace("ledger_hash", "NULL")


def compare(source: Path, converted: Path) -> int:
    """Raise unless both files say exactly the same; returns how many facts were compared."""
    count = 0
    with closing(_read_only(source)) as old, closing(_read_only(converted)) as new:
        for before, after in zip_longest(_everything(old), _everything(new)):
            if before != after:
                raise HistoryConversionError(f"the files differ at item {count + 1} ({(before or after)[0]})")
            count += 1
        verdict = new.execute("PRAGMA integrity_check").fetchone()[0]
    if verdict != "ok":
        raise HistoryConversionError(f"the converted file is damaged: {verdict}")
    return count


def _close_for_others(path: Path) -> None:
    """Fold the write-ahead log into the file; this fails while any other program has it open."""
    with closing(sqlite3.connect(path, timeout=5.0)) as conn:
        try:
            mode = conn.execute("PRAGMA journal_mode=DELETE").fetchone()[0]
        except sqlite3.OperationalError as exc:
            raise HistoryConversionError("another program is using the file; stop the web server first") from exc
    if mode != "delete" or Path(f"{path}-wal").exists():
        raise HistoryConversionError("another program is using the file; stop the web server first")


def convert_in_place(path: Path, backups: Path, *, expand: bool) -> Path:
    """Put the converted file in place of ``path`` and return where the old one is kept."""
    _close_for_others(path)
    before = _sha256(path)
    converted = path.with_name(f"{path.stem}.converting{path.suffix}")
    try:
        convert_copy(path, converted, expand=expand)
        compare(path, converted)
        backups.mkdir(parents=True, exist_ok=True)
        kept = backups / f"portfolio_history_{datetime.now():%Y%m%d_%H%M%S_%f}.sqlite3"
        shutil.copy2(path, kept)
        if _sha256(kept) != before or _sha256(path) != before:
            raise HistoryConversionError("the file changed while it was being converted; nothing was replaced")
        os.replace(converted, path)
    finally:
        converted.unlink(missing_ok=True)
    return kept


def _default_path() -> Path:
    from tools.archivist.runtime_layout import runtime_root_for
    from tools.archivist.vault_paths import VaultPaths

    return runtime_root_for(VaultPaths().root, None, create=False) / "portfolio" / "transactions.sqlite3"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("check", "apply", "expand"))
    parser.add_argument("--file", type=Path, help="another history file than the one in use")
    args = parser.parse_args()
    path: Path = args.file or _default_path()
    size = path.stat().st_size
    try:
        if args.action == "check":
            trial = path.with_name(f"{path.stem}.checking{path.suffix}")
            try:
                convert_copy(path, trial, expand=False)
                count, new_size = compare(path, trial), trial.stat().st_size
            finally:
                trial.unlink(missing_ok=True)
            print(f"[CHECK] | {count} items the same | {size / 2**20:.1f} MB -> {new_size / 2**20:.1f} MB")
            return 0
        kept = convert_in_place(path, ROOT / "data" / "backups", expand=args.action == "expand")
    except RuntimeError as exc:
        print(f"[STOPPED] | nothing replaced | {exc}")
        return 1
    print(f"[{args.action.upper()}] | {size / 2**20:.1f} MB -> {path.stat().st_size / 2**20:.1f} MB | old file kept: {kept}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
