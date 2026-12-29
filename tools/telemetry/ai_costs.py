"""Reads the monthly files that core.ai_usage.recorder writes."""
from __future__ import annotations

from datetime import datetime
import json
from typing import Any, Optional

from application.resilience.ai_cost_service import AiCostLogPort
from core.ai_usage.recorder import Use, usage_dir
from core.ai_usage.summary import MonthCosts, add_up


def _read(line: str) -> Optional[Use]:
    try:
        raw: dict[str, Any] = json.loads(line)
        use = Use(**{**raw, "at": datetime.fromisoformat(raw["at"])})
        counts = (use.tokens_in or 0, use.tokens_out or 0, use.cached, use.audio_in)
        names = (use.kind, use.task, use.model)
        good = all(isinstance(n, int) and n >= 0 for n in counts) and all(isinstance(n, str) for n in names)
        return use if use.at.tzinfo and good else None
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


class AiCostLog(AiCostLogPort):
    def months(self) -> list[str]:
        return sorted((path.stem for path in usage_dir().glob("????-??.jsonl")), reverse=True)

    def read(self, month: str) -> MonthCosts:
        """`month` as 2027-01, in Thai time. A line that cannot be read is counted, not hidden."""
        path = usage_dir() / f"{datetime.strptime(month, '%Y-%m'):%Y-%m}.jsonl"
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines() if path.is_file() else []
        read = [_read(line) for line in lines if line.strip()]
        uses = [use for use in read if use is not None]
        return add_up(month, uses, len(read) - len(uses))
