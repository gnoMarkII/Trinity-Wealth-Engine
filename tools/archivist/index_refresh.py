"""Publish a new search index generation: note catalog first, then its vectors.

Published generations are immutable, so notes written since the last one stay out of search
until this job runs. A failure at any step leaves the current generation serving searches.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from filelock import FileLock

from core.logger import get_logger
from tools._atomic_io import _atomic_write_to
from tools.archivist.catalog_adapter import SqliteNoteCatalogAdapter
from tools.archivist.catalog_runtime import (
    catalog_generation_path,
    catalog_outbox_path,
    catalog_runtime_root,
    load_catalog_pointer,
    resolve_catalog_path,
    write_catalog_pointer,
)
from tools.archivist.indexing_worker import IndexingWorker
from tools.archivist.maintenance_guard import assert_write_allowed
from tools.archivist.vector_generation import (
    GENERATION_DATA_DIR,
    active_pointer_path,
    generation_dir,
    vector_runtime_path,
)

logger = get_logger(__name__)

STATUS_FILENAME = "index_refresh.json"
MIN_FREE_BYTES = 5 * 1024**3
# A sudden drop means the vault was not fully readable, not that the notes are gone.
MIN_KEPT_SHARE = 0.8
_CATALOG_SUFFIX = "_refresh"


class IndexRefreshError(RuntimeError):
    """The new generation was not published."""


def _notes(database: Path, vault: Path) -> dict[str, str]:
    catalog = SqliteNoteCatalogAdapter(db_path=database, vault_root=vault, read_only=True)
    return {str(entry.relative_path): str(entry.content_sha256) for entry in catalog.iter_notes(page_size=500)}


def _build_catalog(vault: Path, source: Optional[Path], target: Path) -> None:
    # Starting from the current generation keeps the identities it has already assigned.
    if source is not None:
        uri = f"file:{source.as_posix()}?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as old, closing(sqlite3.connect(target)) as new:
            old.backup(new)
    SqliteNoteCatalogAdapter(db_path=target, vault_root=vault).sync_from_vault(vault_root=vault, force=True)
    # Readers open a published catalog as immutable, so it must not depend on a WAL file.
    with closing(sqlite3.connect(target)) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode=DELETE")
        integrity = str(conn.execute("PRAGMA integrity_check").fetchone()[0])
    if integrity != "ok":
        raise IndexRefreshError(f"new catalog is damaged: {integrity}")


def _clear_outbox(vault: Path, before: str) -> int:
    """Drop queued notes the full vault scan has covered; keep those written since it started."""
    outbox = catalog_outbox_path(vault)
    with FileLock(str(outbox.with_suffix(outbox.suffix + ".lock")), timeout=15):
        if not outbox.is_file():
            return 0
        lines = [line for line in outbox.read_text(encoding="utf-8").splitlines() if line.strip()]
        kept = [line for line in lines if str(json.loads(line).get("created_at") or "") >= before]
        _atomic_write_to(outbox, "".join(f"{line}\n" for line in kept))
    return len(lines) - len(kept)


def _active_vector_id(vault: Path) -> Optional[str]:
    pointer = active_pointer_path(vault)
    return str(json.loads(pointer.read_text(encoding="utf-8"))["generation_id"]) if pointer.is_file() else None


def _prune(vault: Path, keep_vectors: set[Optional[str]], keep_catalogs: set[Optional[str]]) -> list[str]:
    """Delete generations this job made, except the given ones. Older layouts are left alone."""
    vectors = vector_runtime_path(vault)
    removed = []
    for path in (vectors / GENERATION_DATA_DIR).glob("*"):
        if path.name not in keep_vectors:
            # A search process may still hold files open; the next run deletes what is left.
            shutil.rmtree(path, ignore_errors=True)
            shutil.rmtree(vectors / "query_cache" / path.name, ignore_errors=True)
            (generation_dir(vault) / f"{path.name}.json").unlink(missing_ok=True)
            removed.append(path.name)
    for path in (catalog_runtime_root(vault) / "catalog").glob(f"catalog_*{_CATALOG_SUFFIX}"):
        if path.name not in keep_catalogs:
            shutil.rmtree(path, ignore_errors=True)
            removed.append(path.name)
    return removed


def refresh_search_index(vault_root: Path, *, embeddings: Any = None) -> dict[str, Any]:
    vault = vault_root.resolve()
    assert_write_allowed(vault)
    runtime = catalog_runtime_root(vault, create=True)
    with FileLock(str(runtime / "index_refresh.lock"), timeout=5):
        if shutil.disk_usage(runtime).free < MIN_FREE_BYTES:
            raise IndexRefreshError(f"less than {MIN_FREE_BYTES // 1024**3} GB free in {runtime}")
        started = datetime.now(timezone.utc)
        pointer = load_catalog_pointer(vault)
        previous_catalog = str(pointer["generation_id"]) if pointer else None
        source = resolve_catalog_path(vault) if pointer else None
        if source is not None and not source.is_file():
            # Backups leave the index out, so a restored vault points at files that are gone.
            logger.warning("Active catalog %s is missing; building from the vault alone", previous_catalog)
            source = None
        catalog_id = f"catalog_{started.strftime('%Y%m%dT%H%M%S%fZ')}{_CATALOG_SUFFIX}"
        target = catalog_generation_path(vault, catalog_id)
        # Never reuse a folder: a failed run deletes its own, which must not be a published one.
        target.parent.mkdir(parents=True)
        published = False
        try:
            _build_catalog(vault, source, target)
            before = _notes(source, vault) if source else {}
            after = _notes(target, vault)
            if len(after) < len(before) * MIN_KEPT_SHARE:
                raise IndexRefreshError(f"only {len(after)} of {len(before)} notes were found in the vault")

            result: dict[str, Any] = {"notes": len(after), "changed": after != before, "removed": []}
            if after != before:
                previous_vectors = _active_vector_id(vault)
                vectors = IndexingWorker(
                    SqliteNoteCatalogAdapter(db_path=target, vault_root=vault, read_only=True),
                    vault_root=vault,
                    embeddings=embeddings,
                    sync_catalog=False,
                ).sync_index()
                if vectors.get("failed"):
                    raise IndexRefreshError("vectors could not be built; see the log")
                write_catalog_pointer(vault, generation_id=catalog_id, database_path=target)
                published = True
                result.update(vectors=vectors, catalog=catalog_id)
                result["removed"] = _prune(
                    vault, {_active_vector_id(vault), previous_vectors}, {catalog_id, previous_catalog}
                )
            result["queue_cleared"] = _clear_outbox(vault, started.isoformat())
            _atomic_write_to(
                runtime / STATUS_FILENAME, json.dumps({"checked_at": started.isoformat(), **result}, indent=2)
            )
            return result
        finally:
            if not published:
                shutil.rmtree(target.parent, ignore_errors=True)
