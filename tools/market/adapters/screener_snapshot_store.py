"""File store for screener results: the latest one, plus the first of each month kept for later measurement."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from tools._atomic_io import _atomic_write_to

log = logging.getLogger(__name__)


class FileScreenerSnapshotStore:
    def __init__(self, root: Path) -> None:
        self._latest = root / "latest.json"
        self._monthly = root / "monthly"

    def load_latest(self) -> Optional[Dict[str, Any]]:
        try:
            return json.loads(self._latest.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            log.warning("Latest screener result is unreadable: %s", exc)
            return None

    def save(self, snapshot: Dict[str, Any]) -> None:
        text = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
        # A recipe change starts its own monthly record; an existing record is never overwritten.
        monthly = self._monthly / f"{snapshot['as_of'][:7]}_{snapshot['recipe_version']}.json"
        self._monthly.mkdir(parents=True, exist_ok=True)
        if not monthly.exists():
            _atomic_write_to(monthly, text)
        _atomic_write_to(self._latest, text)
