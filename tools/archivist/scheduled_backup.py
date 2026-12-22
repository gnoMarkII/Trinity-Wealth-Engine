"""Daily backup of everything git does not hold: the vault, databases and data files.

A backup counts only after it has been restored to a temporary folder and verified. The copy
for the cloud folder is one encrypted .7z file, which any 7-Zip can open without this project.
"""
from __future__ import annotations

import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from filelock import FileLock

from core.logger import get_logger
from tools.archivist.recovery_bundle import create_recovery_bundle, restore_recovery_bundle, sha256_file

logger = get_logger(__name__)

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

_BUNDLE_NAME = re.compile(r"^bundle-\d{8}T\d{6}Z$")
_ARCHIVE_NAME = re.compile(r"^invest-agents-\d{8}T\d{6}Z\.7z$")


class BackupError(RuntimeError):
    """The backup could not be made or did not pass verification."""


def encrypt_bundle(bundle: Path, archive: Path, passphrase: str) -> None:
    """Pack a bundle into an AES-256 .7z with hidden file names, then test every byte of it."""
    import py7zr

    if not passphrase:
        raise BackupError("a passphrase is required for the cloud copy")
    with py7zr.SevenZipFile(archive, "w", password=passphrase, header_encryption=True) as output:
        output.writeall(bundle, bundle.name)
    with py7zr.SevenZipFile(archive, "r", password=passphrase) as check:
        damaged = check.testzip()
    if damaged is not None:
        raise BackupError(f"encrypted archive is damaged at {damaged}")


def copy_to_cloud_folder(archive: Path, cloud_dir: Path) -> Path:
    if not cloud_dir.is_dir():
        raise BackupError(f"cloud folder is not available: {cloud_dir}")
    target = cloud_dir / archive.name
    partial = cloud_dir / f"{archive.name}.partial"
    try:
        shutil.copyfile(archive, partial)
        if sha256_file(partial) != sha256_file(archive):
            raise BackupError(f"cloud copy does not match: {target}")
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def _rotate(folder: Path, name: re.Pattern[str], keep: int) -> list[str]:
    """Delete the oldest backups made by this module; anything else in the folder is left alone."""
    # The name holds the UTC time, so name order is age order.
    ours = sorted(path for path in folder.iterdir() if name.fullmatch(path.name))
    removed = []
    for path in ours[:-keep]:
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
    cloud_dir: Optional[Path] = None,
    passphrase: Optional[str] = None,
    keep: int = 7,
) -> dict[str, Any]:
    """Make, verify and rotate one backup. A cloud problem is reported, not raised."""
    if keep < 1:
        raise ValueError("keep must be at least 1")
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
            bundle = backup_dir / f"bundle-{stamp}"
            os.replace(made["bundle_root"], bundle)
            result: dict[str, Any] = {
                "bundle": str(bundle),
                "vault_files": restored["restored_vault_files"],
                "other_files": restored["restored_external_files_verified"],
                "removed": _rotate(backup_dir, _BUNDLE_NAME, keep),
                "cloud_copy": None,
                "cloud_error": None,
            }
            if cloud_dir is not None:
                try:
                    archive = staging / f"invest-agents-{stamp}.7z"
                    encrypt_bundle(bundle, archive, passphrase or "")
                    result["cloud_copy"] = str(copy_to_cloud_folder(archive, cloud_dir))
                    result["cloud_bytes"] = archive.stat().st_size
                    result["cloud_removed"] = _rotate(cloud_dir, _ARCHIVE_NAME, keep)
                except Exception as exc:
                    logger.error("Backup was saved locally but not to the cloud folder: %s", exc)
                    result["cloud_error"] = str(exc)
            return result
        finally:
            shutil.rmtree(staging, ignore_errors=True)
