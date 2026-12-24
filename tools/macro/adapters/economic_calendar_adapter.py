"""Official announcement schedules: central banks, BEA, and the yearly US statistics table."""
from __future__ import annotations

import html
import json
import re
import threading
from datetime import date, datetime, time
from pathlib import Path
from typing import Callable, List, Optional, Tuple
from zoneinfo import ZoneInfo

import requests

from core.macro.economic_calendar import RELEASE_KINDS, EconomicRelease
from tools._atomic_io import _atomic_write_to

DEFAULT_STORE_PATH = Path("data/macro/economic_calendar.json")
YEARLY_SCHEDULE_PATH = Path(__file__).with_name("us_release_schedule.json")
BEA_DATES_URL = "https://apps.bea.gov/API/signup/release_dates.json"

_MONTHS = {name: i for i, name in enumerate(
    ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), start=1)}
_FED_TIME = time(14, 0)
_ECB_TIME = time(14, 15)
_US_STATISTICS_TIME = time(8, 30)


def _month(name: str) -> int:
    return _MONTHS[name.strip()[:3].lower()]


def _text(markup: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", markup)).split())


def parse_fed(page: str) -> List[EconomicRelease]:
    """The decision comes on the last day of a meeting, which may be in the next month."""
    releases = []
    panels = re.split(r">\s*(\d{4}) FOMC Meetings\s*<", page)
    for year, panel in zip(panels[1::2], panels[2::2]):
        meetings = re.findall(
            r'fomc-meeting__month[^>]*>(.*?)</div>.*?fomc-meeting__date[^>]*>(.*?)</div>', panel, re.S)
        for months, days in meetings:
            # "26-27", "16-17*"; "22 (notation vote)" and similar are not scheduled meetings
            span = re.fullmatch(r"(\d{1,2})\s*[-\u2013]\s*(\d{1,2})\*?", _text(days))
            if span:
                last_month = _month(_text(months).split("/")[-1])
                releases.append(EconomicRelease("fed_rate", date(int(year), last_month, int(span.group(2))), _FED_TIME))
    return releases


def parse_bot(page: str) -> List[EconomicRelease]:
    """The tables are escaped inside attributes; the second cell of a numbered row is the decision date."""
    for _ in range(3):
        page = html.unescape(page)
    days = set()
    for row in re.findall(r"<tr\b.*?</tr>", page.replace("\\r\\n", " "), re.S):
        cells = [_text(cell) for cell in re.findall(r"<td\b[^>]*>(.*?)</td>", row, re.S)]
        if len(cells) < 2 or not re.fullmatch(r"\d", cells[0]):
            continue
        found = re.search(r"(\d{1,2}) ([A-Za-z]{3})[a-z]*\.? (\d{4})", cells[1])
        if found:
            days.add(date(int(found.group(3)), _month(found.group(2)), int(found.group(1))))
    return [EconomicRelease("bot_rate", day) for day in sorted(days)]


def parse_ecb(page: str) -> List[EconomicRelease]:
    """Meetings take two days; the second one is not always marked "(Day 2)"."""
    releases = []
    for day, what in re.findall(r"<dt>(.*?)</dt>\s*<dd>(.*?)</dd>", page, re.S):
        what = _text(what)
        if ": monetary policy meeting" in what and "(Day 1)" not in what:
            releases.append(EconomicRelease("ecb_rate", datetime.strptime(_text(day), "%d/%m/%Y").date(), _ECB_TIME))
    return releases


def parse_boj(page: str) -> List[EconomicRelease]:
    """The first cell reads "Jan. 21 (Thurs.), 22 (Fri.)"; the decision comes on the last day."""
    releases = []
    tables = re.split(r"Table : (\d{4})", page)
    for year, table in zip(tables[1::2], tables[2::2]):
        for cell in re.findall(r"<tr>\s*<td[^>]*>(.*?)</td>", table.split("</table>")[0], re.S):
            days = re.findall(r"(?:([A-Z][a-z]+)\.? )?(\d{1,2}) \(", _text(cell))
            months = [name for name, _ in days if name]
            if len(days) == 2 and months:
                releases.append(EconomicRelease("boj_rate", date(int(year), _month(months[-1]), int(days[-1][1]))))
    return releases


def parse_bea(page: str) -> List[EconomicRelease]:
    data = json.loads(page)
    releases = set()
    for name, kind in (("Gross Domestic Product", "us_gdp"), ("Personal Income and Outlays", "us_pce")):
        for stamp in data[name]["release_dates"]:
            local = datetime.fromisoformat(stamp).astimezone(ZoneInfo(RELEASE_KINDS[kind].timezone))
            releases.add(EconomicRelease(kind, local.date(), local.time()))
    return sorted(releases, key=lambda r: (r.day, r.kind))


class WebScheduleSource:
    """A schedule published on an official page."""

    is_yearly = False

    def __init__(self, source_id: str, name: str, url: str, parse: Callable[[str], List[EconomicRelease]]) -> None:
        self.source_id = source_id
        self.name = name
        self._url = url
        self._parse = parse

    def fetch(self) -> List[EconomicRelease]:
        response = requests.get(self._url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        response.raise_for_status()
        return self._parse(response.content.decode("utf-8", errors="replace"))


class YearlyUsScheduleSource:
    """CPI, jobs, PPI and retail dates; their own sites do not allow programs to read them."""

    source_id = "us_yearly"
    name = "ตารางประจำปีของรัฐบาลสหรัฐ"
    is_yearly = True

    def __init__(self, path: Path = YEARLY_SCHEDULE_PATH) -> None:
        self._path = path

    def fetch(self) -> List[EconomicRelease]:
        years = json.loads(self._path.read_text(encoding="utf-8"))["years"]
        return [
            EconomicRelease(kind, date(int(year), month, day), _US_STATISTICS_TIME)
            for year, table in years.items()
            for kind, days in table.items() if kind in RELEASE_KINDS
            for month, day in enumerate(days, start=1)
        ]


def official_sources() -> list:
    def web(source_id: str, kind: str, parse: Callable[[str], List[EconomicRelease]], url: str = "") -> WebScheduleSource:
        info = RELEASE_KINDS[kind]
        return WebScheduleSource(source_id, info.source_name, url or info.source_url, parse)

    return [
        web("fed", "fed_rate", parse_fed),
        web("bot", "bot_rate", parse_bot),
        web("ecb", "ecb_rate", parse_ecb),
        web("boj", "boj_rate", parse_boj),
        web("bea", "us_gdp", parse_bea, BEA_DATES_URL),
        YearlyUsScheduleSource(),
    ]


class JsonEconomicReleaseStore:
    """Keeps the last schedule of each source in one JSON file."""

    def __init__(self, path: Path = DEFAULT_STORE_PATH) -> None:
        self._path = Path(path)
        self._lock = threading.Lock()

    def _all(self) -> dict:
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def load(self, source_id: str) -> Optional[Tuple[datetime, List[EconomicRelease]]]:
        try:
            entry = self._all()[source_id]
            releases = [
                EconomicRelease(r["kind"], date.fromisoformat(r["day"]), time.fromisoformat(r["at"]) if r["at"] else None)
                for r in entry["releases"]
            ]
            return datetime.fromisoformat(entry["fetched_at"]), releases
        except (KeyError, TypeError, ValueError):
            return None

    def save(self, source_id: str, fetched_at: datetime, releases: List[EconomicRelease]) -> None:
        with self._lock:
            data = self._all()
            data[source_id] = {
                "fetched_at": fetched_at.isoformat(),
                "releases": [
                    {"kind": r.kind, "day": r.day.isoformat(), "at": r.at.isoformat() if r.at else None} for r in releases
                ],
            }
            _atomic_write_to(self._path, json.dumps(data, ensure_ascii=False, indent=1))
