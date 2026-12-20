"""Promise sync: fiscal year-end month reaches the extraction prompt; window flags and run_date stay current."""
from datetime import datetime
from typing import Optional

from application.earnings_call.promise_service import PromiseApplicationService
from schemas.promise_schemas import TranscriptCallDTO


class FakeScraper:
    def __init__(self, quarters):
        self._calls = [
            TranscriptCallDTO(quarter=q, date=f"2026-0{i + 1}-15", source_url=f"https://example.test/{q}")
            for i, q in enumerate(quarters)
        ]

    def discover_calls(self, ticker, limit=8):
        return self._calls[-limit:]

    def fetch_transcript(self, call):
        return f"transcript {call.quarter}", 2


class FakeVault:
    def __init__(self, ledger=None):
        self.ledger = ledger
        self.transcripts = {}

    def save_transcript(self, ticker, quarter, text):
        self.transcripts[quarter] = text
        return quarter

    def load_transcript(self, ticker, quarter):
        return self.transcripts.get(quarter)

    def list_cached(self, ticker):
        return list(self.transcripts)

    def save_ledger(self, ticker, ledger):
        self.ledger = ledger
        return "ledger"

    def load_ledger(self, ticker):
        return self.ledger


class FakeExtractor:
    def __init__(self):
        self.fy_end_months = []

    def extract_commitments_from_transcript(self, *, fy_end_month, fiscal_quarter, **_):
        self.fy_end_months.append(fy_end_month)
        return {"promises": [], "reiterations": []}

    def resolve_promise(self, **_):
        return {"status": "Pending"}


class FakeCalendar:
    def __init__(self, month: Optional[int], fail: bool = False):
        self._month, self._fail = month, fail

    def fiscal_year_end_month(self, ticker):
        if self._fail:
            raise RuntimeError("provider down")
        return self._month


def _service(calendar, vault=None, quarters=("FY2027Q2", "FY2027Q3")):
    extractor = FakeExtractor()
    svc = PromiseApplicationService(
        extractor_port=extractor, scraper_port=FakeScraper(quarters), vault_port=vault or FakeVault(),
        fiscal_calendar_port=calendar,
    )
    return svc, extractor


def test_fiscal_year_end_month_reaches_prompt_and_ledger():
    svc, extractor = _service(FakeCalendar(1))  # NVDA: fiscal year ends in January
    response = svc.sync_ledger("NVDA", limit_calls=2)
    assert extractor.fy_end_months == ["January", "January"]
    assert response.ledger.fiscal_year_end_month == 1


def test_calendar_failure_falls_back_to_stored_then_december():
    stored = {"ticker": "MSFT", "company": "MSFT", "calls": [], "promises": [], "fiscal_year_end_month": 6}
    svc, extractor = _service(FakeCalendar(None, fail=True), vault=FakeVault(stored))
    svc.sync_ledger("MSFT", limit_calls=1)
    assert extractor.fy_end_months == ["June"]

    svc, extractor = _service(FakeCalendar(None))
    svc.sync_ledger("KO", limit_calls=1)
    assert extractor.fy_end_months == ["December"]

    svc, extractor = _service(None)  # no calendar wired
    svc.sync_ledger("KO", limit_calls=1)
    assert extractor.fy_end_months == ["December"]


def test_wider_window_reactivates_retired_calls_and_run_date_updates():
    vault = FakeVault()
    svc, _ = _service(FakeCalendar(12), vault=vault, quarters=("FY2026Q1", "FY2026Q2", "FY2026Q3"))
    svc.sync_ledger("ABC", limit_calls=3)
    svc.sync_ledger("ABC", limit_calls=1)  # narrow window: the two older calls are retired
    assert [bool(c.get("retired")) for c in vault.ledger["calls"]] == [True, True, False]

    vault.ledger["run_date"] = "2026-01-01"
    svc.sync_ledger("ABC", limit_calls=3)
    assert [bool(c.get("retired")) for c in vault.ledger["calls"]] == [False, False, False]
    assert vault.ledger["run_date"] == datetime.utcnow().strftime("%Y-%m-%d")
