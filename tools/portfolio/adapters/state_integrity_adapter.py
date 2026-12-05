"""Filesystem adapter for Frozen Checkpoint & State Hash Integrity Verification.

Architecture Layer: tools/portfolio/adapters/ (Driven Infrastructure Adapter)
Reads local files and delegates all pure manifest/verification logic to
`core.portfolio_advisory.state_integrity`.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Optional, Sequence

from core.portfolio_advisory.state_integrity import (
    StateIntegrityReport,
    StateManifest,
    compute_bytes_sha256,
    create_state_manifest_from_hashes,
    verify_state_integrity_from_hashes,
)


def compute_file_sha256(file_path: Path) -> str:
    """Reads a file in 64KB blocks and returns hexadecimal SHA-256 digest."""
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            sha.update(chunk)
    return sha.hexdigest()


def create_state_manifest(
    state_id: str,
    base_dir: Path,
    file_rel_paths: Sequence[str],
    cutoff_utc: str,
) -> StateManifest:
    """Constructs a StateManifest by hashing all target files under base_dir."""
    file_hashes: Dict[str, str] = {}
    base = Path(base_dir)
    for rel_str in file_rel_paths:
        target_path = base / rel_str
        if not target_path.is_file():
            raise FileNotFoundError(
                f"Cannot freeze state: immutable input file not found: {target_path}"
            )
        file_hashes[rel_str] = compute_file_sha256(target_path)
    return create_state_manifest_from_hashes(
        state_id=state_id,
        file_hashes=file_hashes,
        cutoff_utc=cutoff_utc,
    )


def verify_state_integrity(
    manifest: StateManifest,
    base_dir: Path,
) -> StateIntegrityReport:
    """Verifies frozen state files on disk against manifest checksums."""
    base = Path(base_dir)
    observed: Dict[str, Optional[str]] = {}
    for file_rel in manifest.immutable_files:
        target_path = base / file_rel
        if not target_path.exists() or not target_path.is_file():
            observed[file_rel] = None
        else:
            observed[file_rel] = compute_file_sha256(target_path)
    return verify_state_integrity_from_hashes(manifest, observed)


__all__ = [
    "compute_bytes_sha256",
    "compute_file_sha256",
    "create_state_manifest",
    "verify_state_integrity",
    "StateManifest",
    "StateIntegrityReport",
]
