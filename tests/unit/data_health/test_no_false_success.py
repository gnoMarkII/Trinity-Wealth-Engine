"""A source that gave nothing must never be noted as working."""
from types import SimpleNamespace

import pandas as pd
import pytest

from core.data_health import set_sink


@pytest.fixture
def notes():
    got = []
    set_sink(got.append)
    yield got
    set_sink(None)


def short(notes, dataset):
    return [(n.outcome.value, n.reason) for n in notes if n.dataset == dataset]


@pytest.mark.parametrize("error, expected", [
    (ConnectionError("blocked"), [("failed", "ConnectionError")]),
    (None, []),  # a clip without a transcript says nothing about YouTube
])
def test_a_blocked_transcript_is_a_failure(monkeypatch, notes, error, expected):
    from tools.knowledge import youtube

    def transcript(_):
        raise error or youtube.TranscriptUnavailable("dQw4w9WgXcQ")

    def no_model(*_):
        raise RuntimeError("off")

    monkeypatch.setattr(youtube, "_find_existing_insight", lambda _: None)
    monkeypatch.setattr(youtube, "_get_raw_transcript", transcript)
    monkeypatch.setattr(youtube, "_get_ytdlp_subtitles", lambda _: None)
    monkeypatch.setattr(youtube, "_extract_via_gemini_url_direct", no_model)
    answer = youtube.ingest_youtube_transcript.invoke({"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"})
    assert answer.startswith("ERROR")
    assert short(notes, "digest.videos") == expected


@pytest.mark.parametrize("payload", [{"chart": {"error": "x"}}, {"chart": {"result": []}}])
def test_a_chart_without_data_is_a_failure(monkeypatch, notes, payload):
    from tools.macro import macro_autopsy

    response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload)
    monkeypatch.setattr(macro_autopsy.requests, "get", lambda *a, **k: response)
    assert macro_autopsy._fetch_yahoo_chart_series({"series_id": "^VIX"}) is None
    assert short(notes, "macro.markets") == [("failed", "no entries")]


def test_no_price_history_does_not_prove_the_splits_were_read(monkeypatch, notes):
    from tools.market.financials.adapters import yahoo_split_source

    ticker = SimpleNamespace(history=lambda **_: pd.DataFrame())
    monkeypatch.setattr(yahoo_split_source.yf, "Ticker", lambda *a, **k: ticker)
    assert yahoo_split_source.fetch_splits("AAPL") is None
    assert notes == []


def test_the_sec_is_not_noted_when_it_was_never_asked(monkeypatch, notes):
    from tools.market.financials.adapters import foreign_annual_report

    monkeypatch.delenv("SEC_EDGAR_USER_AGENT", raising=False)
    known = {"income": SimpleNamespace(period_end_date="2025-12-31")}
    assert foreign_annual_report.read_year_before("NVO", known, {}) == {}
    assert notes == []


def test_a_rate_looked_up_for_a_trade_does_not_clear_the_warning_on_todays_rate(monkeypatch, notes):
    from tools.portfolio import prices

    monkeypatch.setattr(prices, "_fetch_last_price", lambda _: 34.0)
    monkeypatch.setattr(prices.yf, "download", lambda *a, **k: pd.DataFrame())
    assert prices.fetch_fx_rate() == (34.0, "live")
    assert prices.fetch_fx_rate("2020-01-02")[1] == "fallback"
    assert [n.outcome.value for n in notes] == ["ok", "empty"]
    assert all(n.item for n in notes)  # today's rate is noted without a name
