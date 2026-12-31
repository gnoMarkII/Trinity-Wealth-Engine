"""Stable identities and immutable evidence binding for Macro tasks across retries, queue dispatches, and acceptance."""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Any


def next_macro_task_run_id(
    job_id: str | None,
    turn_id: str,
    sequence: int,
    *,
    retry_run_id: str | None = None,
) -> tuple[str, int]:
    """Reuse the logical run on retry; allocate a new sequence for a new task."""
    if retry_run_id:
        return retry_run_id, max(0, int(sequence))
    next_sequence = max(0, int(sequence)) + 1
    run_root = str(job_id or turn_id)
    return f"{run_root}:{turn_id}:{next_sequence}", next_sequence
