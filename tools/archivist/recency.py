"""Rules that let newer notes rank first when a question asks for the latest."""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Optional

# "ปัจจุบัน" and "current" are left out: they belong to finance terms such as
# present value ("มูลค่าปัจจุบัน") and current ratio.
_RECENCY_RE = re.compile(
    r"ล่าสุด|ช่วงนี้|เร็ว\s*ๆ\s*นี้|วันนี้|สัปดาห์นี้|เดือนนี้"
    r"|\b(?:latest|newest|recent|recently|today|this\s+week|this\s+month)\b",
    re.IGNORECASE,
)
_DATE_RE = re.compile(r"(?<!\d)20\d{2}-\d{2}-\d{2}(?!\d)")
_HALF_LIFE_DAYS = 30


def split_recency(query: str) -> tuple[str, bool]:
    """Return (the query without its time words, whether it had any).

    Thai has no spaces, so "เงินเฟ้อล่าสุด" would otherwise be searched as one word.
    A query made only of time words is returned unchanged.
    """
    topic, found = _RECENCY_RE.subn(" ", query)
    topic = " ".join(topic.split())
    return (topic, True) if found and topic else (query, bool(found))


def note_date(catalog_date: Any, relative_path: str) -> Optional[date]:
    """Return the note's date from the catalog, else from its file name, else None."""
    for text in (str(catalog_date or ""), relative_path.rsplit("/", 1)[-1]):
        for match in _DATE_RE.findall(text):
            try:
                return date.fromisoformat(match)
            except ValueError:
                continue
    return None


def recency_weight(noted: Optional[date], today: date) -> float:
    """Return 2 for a note of today, 1.5 after 30 days, and close to 1 for old or undated notes."""
    if noted is None:
        return 1.0
    return 1.0 + 0.5 ** (max((today - noted).days, 0) / _HALF_LIFE_DAYS)
