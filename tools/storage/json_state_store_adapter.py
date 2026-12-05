"""Atomic, FileLock-protected storage adapters implementing application.storage.ports.

Architecture Layer: tools/storage/ (Driven Infrastructure Adapter)
Uses tools._atomic_io._atomic_write_to (temp + flush + os.fsync + os.replace).
"""
from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager
import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, Iterator, List, Optional

from filelock import FileLock

from application.storage.ports import (
    JsonDirectoryStorePort,
    JsonStateStorePort,
    LockPort,
    ReadinessFilesystemPort,
)
from tools._atomic_io import _atomic_write_to

log = logging.getLogger(__name__)

_SAFE_RECORD_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,160}$")


def sanitize_record_filename(name: str) -> str:
    """Validate and sanitize a record filename to prevent path traversal."""
    cleaned = Path(str(name or "")).name.strip()
    if not cleaned or cleaned in (".", "..") or not _SAFE_RECORD_NAME_RE.match(cleaned):
        cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", cleaned or "record")[:120]
        if not cleaned or cleaned in (".", ".."):
            cleaned = "record"
    return cleaned


class JsonFileStateStoreAdapter(JsonStateStorePort):
    """Thread-safe, cross-process atomic JSON document store backed by a single file."""

    def __init__(self, path: Path | str, *, lock_timeout: float = 15.0) -> None:
        self._path = Path(path)
        self._lock_path = self._path.with_suffix(self._path.suffix + ".lock")
        self._lock_timeout = lock_timeout

    @property
    def path(self) -> Path:
        return self._path

    def exists(self) -> bool:
        return self._path.is_file()

    def load(self) -> Any:
        if not self._path.is_file():
            return None
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self._lock_path), timeout=self._lock_timeout):
            if not self._path.is_file():
                return None
            return json.loads(self._path.read_text(encoding="utf-8"))

    def save(self, data: Any) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self._lock_path), timeout=self._lock_timeout):
            content = json.dumps(data, indent=2, ensure_ascii=False)
            _atomic_write_to(self._path, content)


class JsonDirectoryStateStoreAdapter(JsonDirectoryStorePort):
    """Thread-safe, atomic per-record JSON store inside a bounded directory."""

    def __init__(self, directory: Path | str, *, lock_timeout: float = 15.0) -> None:
        self._dir = Path(directory).resolve()
        self._lock_timeout = lock_timeout

    @property
    def directory(self) -> Path:
        return self._dir

    def list_records(self, pattern: str = "*.json") -> List[Dict[str, Any]]:
        if not self._dir.is_dir():
            return []
        records: List[Dict[str, Any]] = []
        for file in sorted(self._dir.glob(pattern)):
            try:
                data = json.loads(file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    records.append(data)
            except Exception as exc:
                log.warning("Could not load JSON record %s: %s", file, exc)
        return records

    def save_record(self, filename: str, data: Dict[str, Any]) -> None:
        safe_name = sanitize_record_filename(filename)
        if not safe_name.endswith(".json"):
            safe_name = f"{safe_name}.json"
        self._dir.mkdir(parents=True, exist_ok=True)
        target = (self._dir / safe_name).resolve()
        if not target.is_relative_to(self._dir):
            raise ValueError(f"Record filename escapes storage root: {filename!r}")
        lock_path = target.with_suffix(".lock")
        with FileLock(str(lock_path), timeout=self._lock_timeout):
            _atomic_write_to(target, json.dumps(data, indent=2, ensure_ascii=False))


class LocalReadinessFilesystemAdapter(ReadinessFilesystemPort):
    """Concrete filesystem adapter for InstitutionalReadinessAuditService."""

    def exists(self, path: Path) -> bool:
        return Path(path).exists()

    def read_text(self, path: Path) -> Optional[str]:
        p = Path(path)
        if not p.is_file():
            return None
        return p.read_text(encoding="utf-8", errors="ignore")

    def read_bytes(self, path: Path) -> Optional[bytes]:
        p = Path(path)
        if not p.is_file():
            return None
        return p.read_bytes()

    def save_text(self, path: Path, content: str) -> None:
        _atomic_write_to(Path(path), content)


class DirectoryFileLockAdapter(LockPort):
    """Concrete FileLock adapter for exclusive named locks inside a directory."""

    def __init__(self, lock_dir: Path | str) -> None:
        self._lock_dir = Path(lock_dir).resolve()

    @contextmanager
    def acquire(self, key: str, timeout: float = 30.0) -> Iterator[None]:
        safe_key = sanitize_record_filename(key)
        self._lock_dir.mkdir(parents=True, exist_ok=True)
        lock_path = (self._lock_dir / f"{safe_key}.lock").resolve()
        if not lock_path.is_relative_to(self._lock_dir):
            raise ValueError(f"Lock key escapes lock root: {key!r}")
        with FileLock(str(lock_path), timeout=timeout):
            yield
