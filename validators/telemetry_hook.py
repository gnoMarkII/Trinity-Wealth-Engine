"""Decoupled probe telemetry callback registry for validators/.

Prevents validators/ from importing tools.telemetry.failure_ledger directly.
Outer adapters register their concrete recorder at import/composition time.
"""
from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

_probe_recorder: Optional[Callable[..., Any]] = None
_probe_lock = threading.Lock()


def register_probe_recorder(recorder: Optional[Callable[..., Any]]) -> None:
    """Register a concrete probe event recorder from tools/ or composition root."""
    global _probe_recorder
    with _probe_lock:
        _probe_recorder = recorder


def emit_probe_event(**kwargs: Any) -> None:
    """Forward probe telemetry event to the registered recorder, if any."""
    with _probe_lock:
        recorder = _probe_recorder
    if recorder is None:
        return
    try:
        recorder(**kwargs)
    except Exception as exc:
        logger.debug("Telemetry recording skipped: %s", exc)
