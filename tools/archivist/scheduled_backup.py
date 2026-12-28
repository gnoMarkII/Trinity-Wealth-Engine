"""Regular backup of everything git does not hold: the vault, databases and data files.

A backup counts only after it has been restored to a temporary folder and verified. It is kept as
one encrypted .7z file, safe to upload anywhere, which any 7-Zip can open without this project.
"""
from __future__ import annotations

import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from filelock import FileLock

from tools.archivist.recovery_bundle import create_recovery_bundle, restore_recovery_bundle

# Rebuilt from the vault by the search index job.
REBUILDABLE_RUNTIME = frozenset({"vector", "catalog"})
# vault_runtime is copied as the canonical runtime; the rest can be produced again.
SKIPPED_DATA = frozenset({
    "vault_runtime",
    "vector_runtime",
    "backups",
    "backup_passphrase.dpapi",
    "cache",
    "checkpoints.sqlite",
    "notebooklm_macro_exports",
    "notebooklm_equity_exports",
    "notebooklm_pvd_exports",
})
MIN_FREE_BYTES = 5 * 1024**3

# The open folders are from before 2026-12-28; they count and go like the files.
_BACKUP_NAME = re.compile(r"^(?:invest-agents-(\d{8}T\d{6}Z)\.7z|bundle-(\d{8}T\d{6}Z))$")


class BackupError(RuntimeError):
    """The backup could not be made or did not pass verification."""


def encrypt_bundle(bundle: Path, archive: Path, passphrase: str) -> None:
    """Pack a bundle into an AES-256 .7z with hidden file names, then test every byte of it."""
    import py7zr

    with py7zr.SevenZipFile(archive, "w", password=passphrase, header_encryption=True) as output:
        output.writeall(bundle, bundle.name)
    with py7zr.SevenZipFile(archive, "r", password=passphrase) as check:
        damaged = check.testzip()
    if damaged is not None:
        raise BackupError(f"encrypted archive is damaged at {damaged}")


def _rotate(folder: Path, keep: int) -> list[str]:
    """Delete the oldest backups made by this module; anything else in the folder is left alone."""
    ours = sorted(
        (found[1] or found[2], path) for path in folder.iterdir() if (found := _BACKUP_NAME.fullmatch(path.name))
    )
    removed = []
    for _, path in ours[:-keep]:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        removed.append(path.name)
    return removed


def run_backup(
    *,
    vault_root: Path,
    data_root: Path,
    backup_dir: Path,
    passphrase: str,
    keep: int = 3,
) -> dict[str, Any]:
    """Make, verify and rotate one backup."""
    if keep < 1:
        raise ValueError("keep must be at least 1")
    if not passphrase:
        raise BackupError("a password is required: set WEBUI_PASSWORD in .env")
    backup_dir = backup_dir.resolve()
    if backup_dir.is_relative_to(vault_root.resolve()) or backup_dir.is_relative_to(data_root.resolve()):
        raise BackupError("the backup folder must be outside the data it protects")
    backup_dir.mkdir(parents=True, exist_ok=True)

    with FileLock(str(backup_dir / ".backup.lock"), timeout=5):
        # Holding the lock means no other run is using these: they are left from an interrupted one.
        for leftover in backup_dir.glob(".staging-*"):
            shutil.rmtree(leftover)
        if shutil.disk_usage(backup_dir).free < MIN_FREE_BYTES:
            raise BackupError(f"less than {MIN_FREE_BYTES // 1024**3} GB free for backups in {backup_dir}")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        staging = backup_dir / f".staging-{stamp}"
        try:
            made = create_recovery_bundle(
                vault_root=vault_root,
                output_dir=staging,
                runtime_base=data_root / "vault_runtime",
                runtime_exclude=REBUILDABLE_RUNTIME,
                extra_runtime_roots={"data": data_root},
                extra_runtime_exclude={"data": SKIPPED_DATA},
                run_id=f"bundle-{stamp}",
            )
            restored = restore_recovery_bundle(
                bundle_root=made["bundle_root"], restore_root=staging / "restored"
            )
            packed = staging / f"invest-agents-{stamp}.7z"
            encrypt_bundle(Path(made["bundle_root"]), packed, passphrase)
            archive = backup_dir / packed.name
            os.replace(packed, archive)
            return {
                "archive": str(archive),
                "bytes": archive.stat().st_size,
                "vault_files": restored["restored_vault_files"],
                "other_files": restored["restored_external_files_verified"],
                "removed": _rotate(backup_dir, keep),
            }
        finally:
            shutil.rmtree(staging, ignore_errors=True)
