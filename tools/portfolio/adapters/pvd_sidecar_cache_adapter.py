"""Runtime cache adapter for PVD AI Signal sidecars.

Architecture Layer: tools/portfolio/adapters/ (Infrastructure / Driven Adapter)
Implements ``PvdSidecarPort``.

The AI sidecar is a rebuildable operational cache, not published knowledge, so
it lives under the vault-scoped runtime root (``runtime_layout().advisory_cache_root``)
and never inside the Obsidian Vault (CLAUDE.md §5.4).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from schemas.pvd_allocation_schemas import PvdAiSidecarRecord
from tools._atomic_io import _atomic_write_to

log = logging.getLogger(__name__)


class PvdSidecarRuntimeCacheAdapter:
    """Persists and retrieves PVD AI Signal sidecar caches atomically in the runtime root."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)

    def _sidecar_path(self, portfolio_id: str) -> Path:
        suffix = "" if portfolio_id == "default" else f"_{portfolio_id}"
        return self.cache_dir / f"PVD_Allocation{suffix}_latest.json"

    def load_latest_ai_cache(self, portfolio_id: str = "default") -> Optional[PvdAiSidecarRecord]:
        path = self._sidecar_path(portfolio_id)
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return PvdAiSidecarRecord.model_validate(raw)
        except Exception as e:
            log.warning("[PVD SIDECAR LOAD FAILED] | %s | cache miss", e)
            return None

    def save_ai_cache(self, record: PvdAiSidecarRecord, portfolio_id: str = "default") -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_to(self._sidecar_path(portfolio_id), record.model_dump_json(indent=2))
