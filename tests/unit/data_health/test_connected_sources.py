"""The places that read a source say how it went."""
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from core.data_health import Outcome, check, set_sink
from core.data_health.model_calls import NoteModelHealth
from tools.market.terminal_v2.application.cache import ThreadSafeTTLCache
from tools.market.terminal_v2.domain.errors import InvalidCapabilityError, ProviderError


@pytest.fixture
def notes():
    got = []
    set_sink(got.append)
    yield got
    set_sink(None)


def outcomes(notes):
    return [n.outcome.value for n in notes]


def down():
    raise ConnectionError("x")


def test_shared_cache_notes_reads_not_hits(notes):
    cache = ThreadSafeTTLCache()
    for _ in range(3):
        cache.get_or_set("nyfed:rates:latest", lambda: 1, ttl_seconds=60)
    assert outcomes(notes) == ["ok"]


def test_shared_cache_tells_old_data_from_none(notes):
    cache = ThreadSafeTTLCache()
    with pytest.raises(ConnectionError):
        cache.get_or_set("nyfed:rates:latest", down)
    cache.get_or_set("nyfed:rates:latest", lambda: 1, ttl_seconds=0)
    assert cache.get_or_set("nyfed:rates:latest", down) == 1
    assert cache.get_or_set("ofr:fsi:latest", down, fallback_loader=lambda: 2) == 2
    assert outcomes(notes) == ["failed", "ok", "saved", "saved"]


def test_an_unknown_symbol_is_not_an_outage(notes):
    def not_found():
        raise ProviderError("no such symbol", source="Yahoo Finance", status_code=404)

    def wrong_question():
        raise InvalidCapabilityError("x")

    for loader in (not_found, wrong_question):
        with pytest.raises(Exception):
            ThreadSafeTTLCache().get_or_set("yahoo:consensus:XXXX", loader)
    assert outcomes(notes) == ["empty"]


def test_a_broken_page_counts_as_a_failure(notes):
    def changed_layout():
        raise ValueError("no table")

    with pytest.raises(ValueError):
        ThreadSafeTTLCache().get_or_set("goldtraders:retail:quote", changed_layout)
    assert outcomes(notes) == ["failed"]


def test_a_model_failure_shows_even_when_the_fallback_answers(notes):
    class Broken(FakeListChatModel):
        def _call(self, *args, **kwargs):
            raise TimeoutError("slow")

    main = Broken(responses=["x"], callbacks=[NoteModelHealth("main")])
    spare = FakeListChatModel(responses=["hi"], callbacks=[NoteModelHealth("spare")])
    assert main.with_fallbacks([spare]).invoke("q").content == "hi"
    assert [(n.item, n.outcome.value, n.reason) for n in notes] == [("MAIN", "failed", "TimeoutError"), ("SPARE", "ok", "")]


def test_a_name_the_source_does_not_know_is_not_an_outage():
    class NotFound(Exception):
        status_code = 404

    noted = []
    set_sink(noted.append)
    try:
        for item in ("AAPL", ""):
            with pytest.raises(NotFound), check("equity.quotes", item):
                raise NotFound
    finally:
        set_sink(None)
    assert [n.outcome for n in noted] == [Outcome.EMPTY, Outcome.FAILED]


def test_an_article_reports_its_site_never_its_address(monkeypatch):
    from tools.content import provenance_enrichment as pages

    noted = []
    monkeypatch.setattr(pages, "_CACHE", {})
    monkeypatch.setattr(pages, "_safe_fetch", lambda url, timeout: ("<html></html>", url))
    monkeypatch.setattr(pages, "_is_public_web_url", lambda url: False)
    set_sink(noted.append)
    try:
        pages.refresh_url_provenance("https://news.example/story?token=secret")
    finally:
        set_sink(None)
    assert [(n.dataset, n.item) for n in noted] == [("digest.articles", "NEWS.EXAMPLE")]
