"""Decoupled contradiction validation hook for schemas.macro_schemas.

Breaks the static package cycle `schemas -> validators -> schemas` by allowing
`validators.contradiction_rules` to register its validation entrypoint while
keeping `schemas/macro_schemas.py` free of direct `validators.*` imports.
"""
from __future__ import annotations

import importlib
import threading
from typing import Any, Callable, Optional

_LOCK = threading.Lock()
_VALIDATOR_FN: Optional[Callable[[Any], Any]] = None


def register_contradiction_validator(fn: Callable[[Any], Any]) -> None:
    """Register the contradiction validation callable used by MacroDirection."""
    global _VALIDATOR_FN
    with _LOCK:
        _VALIDATOR_FN = fn


def run_contradiction_validators(direction: Any) -> Any:
    """Invoke the registered contradiction validator (bootstrapping lazily once)."""
    with _LOCK:
        fn = _VALIDATOR_FN
    if fn is None:
        mod = importlib.import_module("validators.contradiction_rules")
        fn = getattr(mod, "validate_all_contradictions")
        register_contradiction_validator(fn)
    return fn(direction)
