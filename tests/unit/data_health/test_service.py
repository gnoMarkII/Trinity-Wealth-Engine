from datetime import datetime, timedelta, timezone

import pytest

from api.db.adapters import SqliteDataHealthAdapter
from application.resilience.data_health_service import KEEP_DAYS, SHOW_DAYS, DataHealthService
from core.data_health.datasets import DATASETS
from core.data_health.state import Outcome, Report


class Clock:
    now = datetime(2026, 12, 24, 18, 0, tzinfo=timezone.utc)  # already 25 December in Bangkok

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(tmp_path):
    return SqliteDataHealthAdapter(str(tmp_path / "state.db"))


@pytest.fixture
def service(store, clock):
    return DataHealthService(store, now=clock, later=lambda _seconds, _work: None)


def source(service, name):
    return next(s for s in service.get_overview()["sources"] if s["id"] == name)


def test_lists_every_source_before_anything_was_read(service):
    overview = service.get_overview()
    assert {s["id"] for s in overview["sources"]} == set(DATASETS)
    assert {s["status"] for s in overview["sources"]} == {"unknown", "unchecked"}
    assert overview["problem_count"] == 0


def test_counts_by_day_in_bangkok_and_adds_up_between_programs(service, store, clock):
    other = DataHealthService(store, now=clock, later=lambda *_: None)
    for s in (service, other):
        s.note(Report("portfolio.fx", Outcome.OK, clock.now))
        s.note(Report("portfolio.fx", Outcome.FAILED, clock.now, reason="Timeout"))
        s.save()
    found = source(service, "portfolio.fx")
    assert len(found["history"]) == SHOW_DAYS
    assert found["history"][-1] == {"day": "2026-12-25", "ok": 2, "empty": 0, "saved": 0, "half": 0, "suspect": 0, "failed": 2}
    assert found["status"] == "failed" and found["problems"][0]["reason"] == "Timeout"


def test_problems_come_first_and_are_counted(service, clock):
    service.note(Report("macro.fred", Outcome.OK, clock.now))
    for _ in range(2):
        service.note(Report("macro.thai_gold", Outcome.FAILED, clock.now))
    overview = service.get_overview()
    assert overview["sources"][0]["id"] == "macro.thai_gold"
    assert overview["problem_count"] == service.count_problems() == 1


def test_old_days_are_dropped(service, store, clock):
    service.note(Report("macro.fred", Outcome.OK, clock.now - timedelta(days=KEEP_DAYS + 2)))
    service.save()
    service.note(Report("macro.fred", Outcome.OK, clock.now))
    service.save()
    days = store.load_daily(clock.now.date() - timedelta(days=400))["macro.fred"]
    assert list(days) == ["2026-12-25"]


def test_reports_wait_when_the_database_refuses(service, store, clock, monkeypatch):
    good = store.add
    monkeypatch.setattr(store, "add", lambda *a: (_ for _ in ()).throw(OSError("locked")))
    service.note(Report("macro.fred", Outcome.OK, clock.now))
    service.save()
    monkeypatch.setattr(store, "add", good)
    assert source(service, "macro.fred")["status"] == "ok"


def test_notes_are_stored_later_and_once(store, clock):
    planned = []
    service = DataHealthService(store, now=clock, later=lambda seconds, work: planned.append(work))
    service.note(Report("macro.fred", Outcome.OK, clock.now))
    service.note(Report("macro.fred", Outcome.OK, clock.now))
    assert len(planned) == 1 and store.load_states() == {}
    planned[0]()
    assert store.load_states()["macro.fred"].last_ok_at == clock.now


@pytest.mark.parametrize("outcomes, expected", [
    ([], "unknown"), ([Outcome.OK], "ok"), ([Outcome.FAILED], "unavailable"), ([Outcome.SAVED], "degraded"),
])
def test_plain_health_check_tells_the_truth(service, clock, outcomes, expected):
    for outcome in outcomes:
        service.note(Report("portfolio.prices", outcome, clock.now))
    service.save()
    assert service.get_component_status("portfolio.prices") == expected
