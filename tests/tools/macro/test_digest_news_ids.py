"""A news item the user left out must stay out after the news is fetched again."""
import subprocess
import sys

from tools.macro.adapters import digest_adapter


class _Reader:
    def get_portfolio_context(self):
        return [], {}, ""


def _fetch(monkeypatch, news):
    monkeypatch.setattr(digest_adapter, "fetch_fresh_news_candidates", lambda **_: (news, 0))
    monkeypatch.setattr(digest_adapter, "get_youtube_candidates", lambda **_: [])
    found, _, _ = digest_adapter.DigestCandidateFetcherAdapter(_Reader()).fetch_candidates([])
    return {item.title: item.candidate_id for item in found}


def _news(name):
    return {"title": name, "link": f"https://example.com/{name}"}


def test_id_does_not_depend_on_the_order(monkeypatch):
    before = _fetch(monkeypatch, [_news("a"), _news("b")])
    after = _fetch(monkeypatch, [_news("new"), _news("b"), _news("a")])

    assert after["a"] == before["a"] and after["b"] == before["b"]
    assert len(set(after.values())) == 3


def test_id_is_the_same_after_a_restart():
    code = "from tools.macro.adapters.digest_adapter import _news_id; print(_news_id('https://example.com/a', 'a'))"
    other = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    assert other.stdout.split()[-1] == digest_adapter._news_id("https://example.com/a", "a")


def test_missing_link_still_gives_an_id(monkeypatch):
    found = _fetch(monkeypatch, [{"title": "a", "link": None}, {"title": "b"}])

    assert len(set(found.values())) == 2
