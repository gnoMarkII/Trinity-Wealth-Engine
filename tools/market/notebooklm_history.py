"""Shared content identity for retained equity report versions."""
from __future__ import annotations

import hashlib
import json
from typing import Any


def analysis_fingerprint(payload: dict[str, Any]) -> str:
    """Only equivalent JSON payloads share identity; timestamps alone do not."""
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                           separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
