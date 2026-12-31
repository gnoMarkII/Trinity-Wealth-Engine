"""Which earnings-call note of a company is the newest, and whether it is too old to be guidance."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
import re
from typing import Any, List, Optional, Tuple

import yaml

from core.logger import get_logger

log = get_logger(__name__)

_QUARTER_PATTERNS = (
    re.compile(r"Q([1-4])[\s_\-]*(?:FY)?[\s_\-]*(\d{4})", re.IGNORECASE),
    re.compile(r"(\d{4})[\s_\-]*Q([1-4])", re.IGNORECASE),
)
MAX_TRANSCRIPT_AGE_DAYS = 200  # older than ~2 quarters: guidance is no longer current


def _parse_iso_fiscal_quarter(period_str: Optional[str]) -> Optional[Tuple[str, str]]:
    """Map 'YYYY-MM-DD' to calendar fiscal ('YYYY', 'Qn') when possible."""
    if not period_str:
        return None
    m = re.match(r"^\s*(\d{4})-(\d{2})-(\d{2})", str(period_str))
    if not m:
        return None
    year, month = m.group(1), int(m.group(2))
    if not 1 <= month <= 12:
        return None
    quarter = f"Q{((month - 1) // 3) + 1}"
    return year, quarter


def _parse_quarter_tag(text: Optional[str]) -> Optional[Tuple[int, int]]:
    """'Q3 2026' / '2026-Q3' / 'Q2_2026_X' / '2026-06-30' -> (2026, 3)."""
    if not text:
        return None
    raw = str(text)
    m = _QUARTER_PATTERNS[0].search(raw)
    if m:
        return int(m.group(2)), int(m.group(1))
    m = _QUARTER_PATTERNS[1].search(raw)
    if m:
        return int(m.group(1)), int(m.group(2))
    iso = _parse_iso_fiscal_quarter(raw)
    if iso is not None:
        return int(iso[0]), int(iso[1][1])
    return None


def _read_frontmatter_quick(path: Path) -> Tuple[dict[str, Any], str]:
    """Read file text and parse optional YAML frontmatter safely."""
    content = path.read_text(encoding="utf-8")
    metadata: dict[str, Any] = {}
    body = content
    if content.startswith("---"):
        parts = content.split("---", 2)
        if len(parts) >= 3:
            try:
                loaded = yaml.safe_load(parts[1])
                if isinstance(loaded, dict):
                    metadata = loaded
            except Exception:
                metadata = {}
            body = parts[2]
    return metadata, body


@dataclass(frozen=True)
class CallNote:
    path: Path
    metadata: dict[str, Any]
    body: str

    @property
    def published(self) -> str:
        return str(self.metadata.get("date") or self.metadata.get("published_at") or "")

    @property
    def period(self) -> str:
        return str(self.metadata.get("period") or "")

    @property
    def quarter(self) -> Tuple[int, int]:
        """(0, 0) when neither the note nor its name tells."""
        return _parse_quarter_tag(self.period) or _parse_quarter_tag(self.path.name) or (0, 0)

    @property
    def is_navigation(self) -> bool:
        return any(
            str(self.metadata.get(field) or "").strip().lower() == "navigation" for field in ("document_role", "entity_type")
        )


def newest_call(base_path: Path, ticker: str) -> Optional[CallNote]:
    """A call newer than the latest annual report is current, not lagging."""
    found: List[CallNote] = []
    for folder in (
        base_path / "30_Knowledge_Base" / "Earnings_Calls" / ticker,
        base_path / "30_Knowledge_Base" / "Stocks" / ticker / "Earnings",
    ):
        for path in folder.glob("*.md") if folder.exists() else ():
            if path.name.lower() == "index.md":
                continue
            try:
                note = CallNote(path, *_read_frontmatter_quick(path))
            except Exception as e:
                log.warning("Failed to inspect earnings call note %s: %s", path, e)
                continue
            if not note.is_navigation:
                found.append(note)
    return max(found, key=lambda note: (note.quarter, note.published), default=None)


def why_out_of_date(note: CallNote, reported_period: Optional[str]) -> List[str]:
    """One flag for each reason. Empty when the call is current."""
    reasons: List[str] = []
    reported = _parse_quarter_tag(reported_period) if reported_period else None
    if reported is not None and note.quarter != (0, 0) and note.quarter < reported:
        reasons.append(f"transcript_lags_reported_period:{reported_period}")
    day = note.published[:10]
    try:
        age = (date.today() - date.fromisoformat(day)).days if day else None
    except ValueError:
        age = None
    if age is not None and age > MAX_TRANSCRIPT_AGE_DAYS:
        reasons.append(f"stale_earnings_transcript:{age}d")
    return reasons
