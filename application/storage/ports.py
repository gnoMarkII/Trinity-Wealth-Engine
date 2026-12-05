"""Outbound persistence & lock ports for Application Layer services.

Architecture Rule (Layer 2 - Application):
Pure typing Protocols only — zero direct filesystem I/O, locking libraries, or adapters.
"""
from __future__ import annotations

from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol


class JsonStateStorePort(Protocol):
    """Port for atomically loading and persisting a JSON state document."""

    def exists(self) -> bool:
        ...

    def load(self) -> Any:
        ...

    def save(self, data: Any) -> None:
        ...


class JsonDirectoryStorePort(Protocol):
    """Port for storing and enumerating individual JSON records in a directory."""

    def list_records(self, pattern: str = "*.json") -> List[Dict[str, Any]]:
        ...

    def save_record(self, filename: str, data: Dict[str, Any]) -> None:
        ...


class ReadinessFilesystemPort(Protocol):
    """Port for reading repository files and persisting audit records safely."""

    def exists(self, path: Path) -> bool:
        ...

    def read_text(self, path: Path) -> Optional[str]:
        ...

    def read_bytes(self, path: Path) -> Optional[bytes]:
        ...

    def save_text(self, path: Path, content: str) -> None:
        ...


class LockPort(Protocol):
    """Port for cross-process / thread-safe exclusive locks."""

    def acquire(self, key: str, timeout: float = 30.0) -> AbstractContextManager[None]:
        ...
