"""Keeps the expected results day of a saved thesis in step with the calendar it was taken from."""
from __future__ import annotations

from dataclasses import replace
from datetime import date
from typing import Optional

from core.thesis.models import CatalystEvent, ThesisClaimRecord

CALENDAR_SOURCE = "Yahoo Finance calendar (estimate)"
UNSCHEDULED = "UNSCHEDULED"
# Results come about 90 days apart, so a day further away than this belongs to the next quarter.
_SAME_RESULTS_DAYS = 45


def undated_disclosure_id(ticker: str) -> str:
    """The event of a thesis written while the results day was unknown."""
    return f"CAT-{ticker}-DISCLOSURE"


def _saved_day(event: CatalystEvent) -> Optional[date]:
    try:
        return date.fromisoformat(event.expected_date_str.strip())
    except ValueError:
        return None


def _is_undated(claim: ThesisClaimRecord, event: CatalystEvent) -> bool:
    return event.expected_date_str == UNSCHEDULED and event.catalyst_id == undated_disclosure_id(claim.ticker)


def _follows_calendar(claim: ThesisClaimRecord, event: CatalystEvent) -> bool:
    """Only a day that was an estimate from the calendar follows it; a day from another source stays."""
    if event.status.upper() != "PENDING":
        return False
    return _is_undated(claim, event) or (event.source_locator.startswith("Yahoo Finance") and _saved_day(event) is not None)


def waits_for_results(claim: ThesisClaimRecord) -> bool:
    return any(_follows_calendar(claim, event) for event in claim.linked_catalysts)


def with_current_results_day(claim: ThesisClaimRecord, next_day: Optional[date]) -> ThesisClaimRecord:
    """The claim as read today. The saved version, which its checksum covers, does not change."""
    if next_day is None:
        return claim

    def current(event: CatalystEvent) -> CatalystEvent:
        if not _follows_calendar(claim, event):
            return event
        if _is_undated(claim, event):
            return replace(event, expected_date_str=next_day.isoformat(), source_locator=CALENDAR_SOURCE)
        saved = _saved_day(event)
        if saved is None or saved == next_day or abs((next_day - saved).days) > _SAME_RESULTS_DAYS:
            return event
        return replace(event, expected_date_str=next_day.isoformat(), moved_from_str=event.expected_date_str)

    return replace(claim, linked_catalysts=tuple(current(event) for event in claim.linked_catalysts))
