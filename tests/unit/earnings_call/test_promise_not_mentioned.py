"""Unit tests for Phase 0: Not mentioned vs Quietly dropped resolution rules."""
from application.earnings_call.promise_service import PromiseApplicationService
from schemas.promise_schemas import TranscriptCallDTO


class _FakeScraper:
    def __init__(self, quarters):
        self._calls = [
            TranscriptCallDTO(quarter=q, date=f"2026-0{i + 1}-15", source_url=f"https://example.test/{q}")
            for i, q in enumerate(quarters)
        ]

    def discover_calls(self, ticker, limit=8):
        return self._calls[-limit:]

    def fetch_transcript(self, call):
        return f"transcript {call.quarter}", 2


class _FakeVault:
    def __init__(self, ledger):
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


class _FakeExtractor:
    def __init__(self, resolution):
        self._resolution = resolution

    def extract_commitments_from_transcript(self, **_):
        return {"promises": [], "reiterations": []}

    def resolve_promise(self, **_):
        return self._resolution


def _pending_ledger():
    return {
        "ticker": "TEST",
        "company": "TEST",
        "fiscal_year_end_month": 12,
        "calls": [],
        "promises": [
            {
                "id": "P-TEST-FY2026Q1-01",
                "made_in": "FY2026Q1",
                "speaker": "Jane Doe, CFO",
                "section": "prepared",
                "type": "B_milestone",
                "category": "product",
                "scope": "company",
                "quote": "We will launch feature X in Q2.",
                "metric": "Launch feature X",
                "target_kind": "milestone",
                "due": "FY2026Q2",
                "due_precision": "explicit",
                "status": "Pending",
                "notes": "",
            }
        ],
    }


def _run_sync(resolution, quarters=("FY2026Q1", "FY2026Q2", "FY2026Q3")):
    vault = _FakeVault(_pending_ledger())
    svc = PromiseApplicationService(
        extractor_port=_FakeExtractor(resolution),
        scraper_port=_FakeScraper(quarters),
        vault_port=vault,
    )
    res = svc.sync_ledger("TEST", limit_calls=len(quarters))
    return res, vault.ledger["promises"][0]


def test_grace_expired_pending_becomes_not_mentioned():
    res, promise = _run_sync({"status": "Pending", "evidence_quote": ""})
    assert promise["status"] == "Not mentioned"
    assert promise["resolved_in"] == "FY2026Q3"
    assert "not mentioned" in promise["notes"].lower()
    assert res.scores.counts["Not mentioned"] == 1
    assert res.scores.counts["Quietly dropped"] == 0
    assert res.scores.transparency == 100.0


def test_quietly_dropped_with_evidence_quote_is_accepted():
    quote = "Updated 2026 roadmap focuses solely on feature Y and no longer lists feature X."
    res, promise = _run_sync({
        "status": "Quietly dropped",
        "evidence_quote": quote,
        "notes": "Omitted from updated roadmap.",
        "notes_th": "ถูกตัดออกจากแผนงานใหม่",
    })
    assert promise["status"] == "Quietly dropped"
    assert promise["evidence_quote"] == quote
    assert promise["resolved_in"] == "FY2026Q2"
    assert res.scores.counts["Quietly dropped"] == 1
    assert res.scores.counts["Not mentioned"] == 0
    assert res.scores.transparency == 0.0


def test_quietly_dropped_without_evidence_quote_falls_back_to_not_mentioned_after_grace():
    res, promise = _run_sync({
        "status": "Quietly dropped",
        "evidence_quote": "   ",
        "notes": "No mention found.",
    })
    assert promise["status"] == "Not mentioned"
    assert promise["resolved_in"] == "FY2026Q3"
    assert res.scores.counts["Quietly dropped"] == 0
    assert res.scores.counts["Not mentioned"] == 1
    assert res.scores.transparency == 100.0


def test_quietly_dropped_without_evidence_quote_stays_pending_before_grace():
    res, promise = _run_sync(
        {"status": "Quietly dropped", "evidence_quote": ""},
        quarters=("FY2026Q1", "FY2026Q2"),
    )
    assert promise["status"] == "Pending"
    assert res.scores.counts["Quietly dropped"] == 0
    assert res.scores.counts["Not mentioned"] == 0


def test_normalize_speaker_name_merges_minor_truncation():
    from application.earnings_call.promise_service import _normalize_speaker_name

    assert (
        _normalize_speaker_name("Spence Neumann, CFO", ["Spencer Neumann, CFO"])
        == "Spencer Neumann, CFO"
    )
    assert (
        _normalize_speaker_name("Ted Sarandos, Co-CEO", ["Spencer Neumann, CFO"])
        == "Ted Sarandos, Co-CEO"
    )
