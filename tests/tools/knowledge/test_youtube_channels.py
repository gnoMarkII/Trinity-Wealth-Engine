"""New clips come from a channel's feed, or from its page while the feed is down."""
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError

import pytest

from core.data_health import set_sink
from tools.knowledge import youtube_monitor as monitor

NOW = datetime.now(timezone.utc)
FEED = """<feed xmlns="http://www.w3.org/2005/Atom" xmlns:media="http://search.yahoo.com/mrss/"
 xmlns:yt="http://www.youtube.com/xml/schemas/2015"><title>ช่องหนึ่ง</title>
<entry><yt:videoId>new1</yt:videoId><title>คลิป | ใหม่</title><link href="https://www.youtube.com/watch?v=new1"/>
<published>{new}</published><media:group><media:thumbnail url="https://i.ytimg.com/new1.jpg"/></media:group></entry>
<entry><yt:videoId>old1</yt:videoId><title>เก่า</title><link href="https://www.youtube.com/watch?v=old1"/>
<published>{old}</published></entry>
<entry><yt:videoId>sh1</yt:videoId><title>สั้น</title><link href="https://www.youtube.com/shorts/sh1"/>
<published>{new}</published></entry></feed>"""


@pytest.fixture(autouse=True)
def one_channel(monkeypatch, tmp_path):
    monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(tmp_path))
    monkeypatch.setattr(monitor, "TARGET_CHANNELS", {"@one": "UC1"})


@pytest.fixture
def notes():
    got = []
    set_sink(got.append)
    yield got
    set_sink(None)


def _feed_down(_url):
    raise HTTPError(_url, 503, "Service Unavailable", {}, None)


def _entry(video_id, title, days=1, **extra):
    stamp = None if days is None else (NOW - timedelta(days=days)).timestamp()
    return {"id": video_id, "title": title, "timestamp": stamp, **extra}


def test_the_feed_is_used_while_it_works(monkeypatch, notes):
    feed = FEED.format(new=(NOW - timedelta(days=1)).isoformat(), old=(NOW - timedelta(days=9)).isoformat())
    monkeypatch.setattr(monitor, "_fetch_rss_with_retry", lambda _: feed.encode())
    monkeypatch.setattr(monitor, "_list_tab", lambda *_: pytest.fail("the page was not needed"))
    clip, = monitor.get_youtube_candidates()
    assert (clip["channel"], clip["video_id"], clip["title"]) == ("ช่องหนึ่ง", "new1", "คลิป ｜ ใหม่")
    assert clip["thumbnail"] == "https://i.ytimg.com/new1.jpg"
    assert [n.outcome.value for n in notes] == ["ok"]


def test_the_channel_page_stands_in_when_the_feed_is_down(monkeypatch, notes):
    pages = {
        ("videos", None): {"channel": "ช่องหนึ่ง ", "entries": [
            _entry("v1", "Translated", 2), _entry("v2", "No date", None), _entry("v3", "Old", 30)]},
        ("videos", "th"): {"entries": [_entry("v1", "ชื่อจริง", None)]},
        ("streams", None): {"entries": [_entry("s1", "Live", 1), _entry("s2", "Later", 0, live_status="is_upcoming")]},
        ("streams", "th"): {"entries": []},
    }
    monkeypatch.setattr(monitor, "_fetch_rss_with_retry", _feed_down)
    monkeypatch.setattr(monitor, "_list_tab", lambda _id, tab, lang=None: pages[tab, lang])
    clips = monitor.get_youtube_candidates()
    assert [(c["channel"], c["video_id"], c["title"]) for c in clips] == [
        ("ช่องหนึ่ง", "s1", "Live"), ("ช่องหนึ่ง", "v1", "ชื่อจริง")]
    assert clips[1]["link"] == "https://www.youtube.com/watch?v=v1"
    assert [n.outcome.value for n in notes] == ["ok"]


def _page_down(*_):
    raise OSError("blocked")


@pytest.mark.parametrize("page", [_page_down, lambda *_: {}])
def test_a_channel_nobody_can_read_is_reported(monkeypatch, notes, page):
    monkeypatch.setattr(monitor, "_fetch_rss_with_retry", _feed_down)
    monkeypatch.setattr(monitor, "_list_tab", page)
    assert monitor.get_youtube_candidates() == []
    assert [(n.dataset, n.outcome.value, n.item) for n in notes] == [("digest.channels", "failed", "@ONE")]


def test_english_titles_do_when_the_thai_page_fails(monkeypatch):
    def tab(_id, _tab, lang=None):
        if lang:
            raise OSError("blocked")
        return {"entries": [_entry(_tab, "Translated")]}

    monkeypatch.setattr(monitor, "_fetch_rss_with_retry", _feed_down)
    monkeypatch.setattr(monitor, "_list_tab", tab)
    assert {c["title"] for c in monitor.get_youtube_candidates()} == {"Translated"}
