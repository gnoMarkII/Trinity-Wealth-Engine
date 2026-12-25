"""A digest belongs to the user's day in Bangkok, not to the UTC day."""
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from application.macro import digest_service as module
from application.macro.digest_service import DigestApplicationService


def _service_at(monkeypatch: pytest.MonkeyPatch, now_utc: datetime) -> tuple[DigestApplicationService, MagicMock]:
    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now_utc.astimezone(tz)

    monkeypatch.setattr(module, "datetime", FixedClock)
    storage = MagicMock()
    storage.load_store.return_value = {}
    reader = MagicMock()
    reader.get_portfolio_context.return_value = ([], {}, "")
    fetcher = MagicMock()
    fetcher.fetch_candidates.return_value = ([], [], 0)
    llm = MagicMock()
    llm.invoke_daily.return_value = SimpleNamespace(
        items=[], youtube_highlights=[], market_mood="neutral", market_mood_summary="",
        transmission_chain="", top_portfolio_focus="",
    )
    llm.invoke_weekly.return_value = SimpleNamespace(
        items=[], youtube_highlights=[], executive_themes=[], portfolio_health_summary="", portfolio_matrix=[],
        consensus_narratives=[], contrarian_and_pitches=[], week_ahead_checklist=[],
    )
    return DigestApplicationService(reader, fetcher, MagicMock(), llm, storage), storage


@pytest.mark.parametrize(
    ("now_utc", "date", "period"),
    [
        (datetime(2026, 12, 24, 23, 30, tzinfo=timezone.utc), "2026-12-25", "morning"),  # 06:30
        (datetime(2026, 12, 25, 4, 59, tzinfo=timezone.utc), "2026-12-25", "morning"),  # 11:59
        (datetime(2026, 12, 25, 5, 0, tzinfo=timezone.utc), "2026-12-25", "evening"),  # 12:00
        (datetime(2026, 12, 25, 16, 59, tzinfo=timezone.utc), "2026-12-25", "evening"),  # 23:59
    ],
)
def test_daily_digest_is_filed_under_the_bangkok_day(monkeypatch, now_utc, date, period):
    service, storage = _service_at(monkeypatch, now_utc)
    service.synthesize_daily()
    saved = storage.save_daily.call_args.args[0]
    assert (saved["date"], saved["period"], saved["digest_id"]) == (date, period, f"daily-{date}-{period}")
    assert saved["generated_at"] == now_utc.isoformat()


def test_weekly_digest_ends_on_the_bangkok_day(monkeypatch):
    service, storage = _service_at(monkeypatch, datetime(2026, 12, 24, 23, 30, tzinfo=timezone.utc))
    service.synthesize_weekly(days=7)
    saved = storage.save_weekly.call_args.args[0]
    assert (saved["from_date"], saved["to_date"]) == ("2026-12-18", "2026-12-25")
