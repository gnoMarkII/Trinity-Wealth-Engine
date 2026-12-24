"""Announcement dates: the official pages, Thai time, the saved copy and the yearly table."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
import json

import pytest

from application.macro.economic_calendar_service import EconomicCalendarService
from core.macro.economic_calendar import RELEASE_KINDS, EconomicRelease
from core.market_calendar import get_us_market_holidays
from tools.macro.adapters.economic_calendar_adapter import (
    JsonEconomicReleaseStore,
    YearlyUsScheduleSource,
    official_sources,
    parse_bea,
    parse_boj,
    parse_bot,
    parse_ecb,
    parse_fed,
)

NOW = datetime(2026, 12, 24, 5, 0, tzinfo=timezone.utc)


def _fed_row(month: str, days: str) -> str:
    return (
        f'<div class="fomc-meeting--shaded fomc-meeting__month col-xs-5"><strong>{month}</strong></div>\n'
        f'<div class="fomc-meeting__date col-xs-4">{days}</div>'
        '<div class="fomc-meeting__minutes"><br> (Released February 18, 2026)</div>'
    )


def test_fed_uses_the_last_day_and_skips_unscheduled_entries():
    page = (
        '<h4><a id="1">2027 FOMC Meetings</a></h4>' + _fed_row("January", "26-27") + _fed_row("March", "16-17*")
        + '<h4><a id="2">2024 FOMC Meetings</a></h4>' + _fed_row("Apr/May", "30-1") + _fed_row("August", "22 (notation vote)")
    )
    assert [r.day for r in parse_fed(page)] == [date(2027, 1, 27), date(2027, 3, 17), date(2024, 5, 1)]


def test_bot_reads_only_decision_dates_from_the_escaped_and_repeated_table():
    def row(number: str, decision: str, minutes: str) -> str:
        return (
            f'&lt;tr>&lt;td style=\\&#34;x\\&#34;>{number}&lt;br>\\r\\n&amp;nbsp;&lt;/td>\\r\\n&lt;td>{decision}&lt;/td>'
            f'\\r\\n&lt;td>&amp;nbsp;&lt;/td>&lt;td>{minutes}&lt;/td>&lt;/tr>'
        )

    table = row("1", "Wed. 3&amp;nbsp;Mar. 2027", "Wed. 17&amp;nbsp;Mar. 2027") + row("2", "Wed. 9&amp;nbsp;June 2027", "Wed. 5&amp;nbsp;Jan. 2028")
    assert parse_bot(table + table) == [
        EconomicRelease("bot_rate", date(2027, 3, 3)), EconomicRelease("bot_rate", date(2027, 6, 9)),
    ]


def test_ecb_takes_the_second_day_of_monetary_meetings_only():
    entries = (
        ("03/02/2027", "Governing Council of the ECB: monetary policy meeting in Frankfurt (Day 1)"),
        ("04/02/2027", "Governing Council of the ECB: monetary policy meeting in Frankfurt (Day 2), followed by press conference"),
        ("24/02/2027", "Governing Council of the ECB: non-monetary policy meeting (virtual)"),
        ("28/10/2027", "Governing Council of the ECB: monetary policy meeting hosted by a national bank, followed by press conference"),
        ("25/11/2027", "General Council meeting of the ECB in Frankfurt"),
    )
    page = "".join(f"<dt> \t\n{day}\n</dt>\n<dd>        \n{what}<br>\n</dd>" for day, what in entries)
    assert [r.day for r in parse_ecb(page)] == [date(2027, 2, 4), date(2027, 10, 28)]


def test_boj_takes_the_last_day_of_the_first_column():
    def row(meeting: str) -> str:
        return f"<tr>\n  <td>{meeting}</td>\n  <td>Jan. 22 (Fri.)</td>\n  <td>Feb. 1 (Mon.)</td></tr>"

    page = (
        "<caption>Table : 2027</caption><tr><th>Date of MPM</th></tr>"
        + row("Jan. 21 (Thurs.), 22 (Fri.)") + row("Apr. 30\n  (Fri.), May 1 (Sat.)") + "</table>"
        + "<table><tr><td>Dec. 1 (Wed.), 2 (Thurs.)</td></tr></table>"
    )
    assert [r.day for r in parse_boj(page)] == [date(2027, 1, 22), date(2027, 5, 1)]


def test_bea_times_are_local_and_repeated_dates_count_once():
    stamps = ["2027-01-28T13:30:00+00:00", "2027-01-28T13:30:00+00:00", "2027-04-29T12:30:00+00:00"]
    page = json.dumps({
        "Gross Domestic Product": {"release_dates": stamps},
        "Personal Income and Outlays": {"release_dates": stamps[:1]},
        "file_last_updated": "2026-12-01",
    })
    releases = parse_bea(page)
    assert [(r.kind, r.day) for r in releases] == [
        ("us_gdp", date(2027, 1, 28)), ("us_pce", date(2027, 1, 28)), ("us_gdp", date(2027, 4, 29)),
    ]
    assert {r.at for r in releases} == {time(8, 30)}


@pytest.mark.parametrize("release, thai", [
    (EconomicRelease("fed_rate", date(2027, 1, 27), time(14, 0)), (date(2027, 1, 28), time(2, 0))),
    (EconomicRelease("fed_rate", date(2027, 7, 28), time(14, 0)), (date(2027, 7, 29), time(1, 0))),
    (EconomicRelease("us_cpi", date(2027, 1, 13), time(8, 30)), (date(2027, 1, 13), time(20, 30))),
    (EconomicRelease("ecb_rate", date(2027, 7, 22), time(14, 15)), (date(2027, 7, 22), time(19, 15))),
    (EconomicRelease("bot_rate", date(2027, 3, 3)), (date(2027, 3, 3), None)),
])
def test_dates_are_shown_in_thai_time(release, thai):
    assert release.in_bangkok() == thai


def test_yearly_table_is_complete_and_never_on_a_weekend_or_holiday():
    releases = YearlyUsScheduleSource().fetch()
    for year in {r.day.year for r in releases}:
        for kind in ("us_cpi", "us_jobs", "us_ppi", "us_retail"):
            days = [r.day for r in releases if r.kind == kind and r.day.year == year]
            assert [d.month for d in days] == list(range(1, 13)), (kind, year)
            # Jobs figures do come out on Good Friday, when only the stock market is closed.
            closed = get_us_market_holidays(year) if kind != "us_jobs" else set()
            assert not [d for d in days if d.weekday() >= 5 or d in closed], (kind, year)


def test_every_source_knows_its_kinds():
    assert [s.source_id for s in official_sources()] == ["fed", "bot", "ecb", "boj", "bea", "us_yearly"]
    assert all(k.title and k.why and k.source_url.startswith("https://") for k in RELEASE_KINDS.values())


class Source:
    source_id = "fed"
    name = "Fed"

    def __init__(self, answer, is_yearly=False):
        self.answer = answer
        self.is_yearly = is_yearly
        self.calls = 0

    def fetch(self):
        self.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


JANUARY = [EconomicRelease("fed_rate", date(2027, 1, 27), time(14, 0))]


def test_a_schedule_is_read_once_a_day_and_survives_a_dead_site_and_a_restart(tmp_path):
    clock = [NOW]
    store = JsonEconomicReleaseStore(tmp_path / "calendar.json")
    source = Source(JANUARY)
    service = EconomicCalendarService([source], store, now=lambda: clock[0])
    first = service.get_calendar()
    service.get_calendar()
    assert source.calls == 1
    event = first["events"][0]
    assert (event["event_date"], event["event_time"], event["local_date"], event["days_until"]) == (
        "2027-01-28", "02:00", "2027-01-27", 35)
    assert first["sources"][0]["status"] == "current"

    # Next day, after a restart, the site answers with an error, then with a page that has no dates.
    clock[0] = NOW + timedelta(days=1, hours=1)
    dead = Source(RuntimeError("503"))
    service = EconomicCalendarService([dead], JsonEconomicReleaseStore(tmp_path / "calendar.json"), now=lambda: clock[0])
    for _ in range(3):
        later = service.get_calendar()
    assert dead.calls == 1  # not asked again on every request
    assert later["sources"][0]["status"] == "saved" and later["sources"][0]["fetched_at"] == NOW.isoformat()
    assert [e["event_date"] for e in later["events"]] == ["2027-01-28"]
    clock[0] += timedelta(hours=1)
    dead.answer = []
    assert service.get_calendar()["sources"][0]["status"] == "saved"
    assert dead.calls == 2
    assert store.load("fed")[1] == JANUARY


def test_one_missing_source_does_not_hide_the_others(tmp_path):
    broken = Source(RuntimeError("down"))
    broken.source_id = "bot"
    result = EconomicCalendarService([broken, Source(JANUARY)], JsonEconomicReleaseStore(tmp_path / "c.json"), now=lambda: NOW).get_calendar()
    assert [s["status"] for s in result["sources"]] == ["missing", "current"]
    assert len(result["events"]) == 1


@pytest.mark.parametrize("today, status", [
    (datetime(2027, 6, 1, tzinfo=timezone.utc), "current"),
    (datetime(2027, 12, 1, tzinfo=timezone.utc), "ending"),
    (datetime(2028, 1, 2, tzinfo=timezone.utc), "ended"),
])
def test_the_yearly_table_warns_before_it_runs_out(tmp_path, today, status):
    service = EconomicCalendarService([YearlyUsScheduleSource()], JsonEconomicReleaseStore(tmp_path / "c.json"), now=lambda: today)
    assert service.get_calendar()["sources"][0]["status"] == status
    assert not (tmp_path / "c.json").exists()


def test_days_are_counted_from_the_thai_date(tmp_path):
    # 18:00 UTC is already the next day in Thailand
    evening = datetime(2027, 1, 26, 18, 0, tzinfo=timezone.utc)
    service = EconomicCalendarService([Source(JANUARY)], JsonEconomicReleaseStore(tmp_path / "c.json"), now=lambda: evening)
    assert service.get_calendar()["events"][0]["days_until"] == 1


def test_a_damaged_saved_file_is_read_again(tmp_path):
    path = tmp_path / "c.json"
    path.write_text('{"fed": {"fetched_at": "x"}}', encoding="utf-8")
    source = Source(JANUARY)
    assert EconomicCalendarService([source], JsonEconomicReleaseStore(path), now=lambda: NOW).get_calendar()["events"]
    assert source.calls == 1
