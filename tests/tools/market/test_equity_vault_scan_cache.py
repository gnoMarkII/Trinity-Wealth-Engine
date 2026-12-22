"""The Vault scan caches must never change results, only skip redundant reads."""
from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import tools.market.adapters.equity_vault_query_adapter as module
from tools.market.adapters.equity_vault_query_adapter import EquityVaultQueryAdapter


@pytest.fixture(autouse=True)
def _clear_caches():
    for cache in (
        module._evaluated_at_cache,
        module._unmatched_notes_cache,
        module._note_signatures,
        module._news_media_cache,
        module._note_ascii_cache,
    ):
        cache.clear()


@pytest.fixture
def news_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "30_Knowledge_Base" / "News"
    folder.mkdir(parents=True)
    return folder


def _write(path: Path, ticker: str, title: str = "T") -> Path:
    path.write_text(
        f"---\ntitle: {title}\nextracted_tickers: [{ticker}]\nsource_url: https://x.test/{path.stem}\n"
        f"date: 2026-12-01\n---\n# {title}\n- detail\n",
        encoding="utf-8",
    )
    return path


def _titles(vault: Path, ticker: str = "NVDA") -> set[str]:
    payload = EquityVaultQueryAdapter(vault).get_news(ticker)
    return {item["title"] for item in payload["items"]} if payload else set()


def _count_reads(monkeypatch) -> list[str]:
    reads: list[str] = []
    original = Path.read_text

    def spy(self, *args, **kwargs):
        reads.append(self.name)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", spy)
    return reads


def test_repeat_scan_reads_no_unchanged_note(tmp_path, news_dir, monkeypatch):
    _write(news_dir / "hit.md", "NVDA", "Hit")
    _write(news_dir / "miss.md", "AAPL", "Miss")
    assert _titles(tmp_path) == {"Hit"}
    reads = _count_reads(monkeypatch)
    assert _titles(tmp_path) == {"Hit"}
    assert "hit.md" not in reads and "miss.md" not in reads
    # An unmatched result for one ticker must not hide the note from another.
    assert _titles(tmp_path, "AAPL") == {"Miss"}


def test_added_edited_moved_and_deleted_notes_are_seen(tmp_path, news_dir):
    note = _write(news_dir / "note.md", "AAPL", "First")
    assert _titles(tmp_path) == set()
    _write(note, "NVDA", "Edited")
    assert _titles(tmp_path) == {"Edited"}
    _write(news_dir / "added.md", "NVDA", "Added")
    assert _titles(tmp_path) == {"Edited", "Added"}
    (news_dir / "sub").mkdir()
    shutil.move(str(note), str(news_dir / "sub" / "moved.md"))
    assert _titles(tmp_path) == {"Edited", "Added"}
    (news_dir / "added.md").unlink()
    assert _titles(tmp_path) == {"Edited"}


def test_same_size_edit_is_detected_by_mtime(tmp_path, news_dir):
    note = _write(news_dir / "note.md", "AAPL")
    assert _titles(tmp_path) == set()
    before = note.stat()
    _write(note, "NVDA")
    assert note.stat().st_size == before.st_size
    os.utime(note, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000))
    assert _titles(tmp_path) == {"T"}


def test_edited_news_replaces_the_cached_item(tmp_path, news_dir):
    note = _write(news_dir / "note.md", "NVDA", "Before")
    assert _titles(tmp_path) == {"Before"}
    _write(note, "NVDA", "After the edit")
    assert _titles(tmp_path) == {"After the edit"}
    _write(note, "AAPL", "Moved to another ticker")
    assert _titles(tmp_path) == set()


def test_second_ticker_reads_only_notes_that_name_it(tmp_path, news_dir, monkeypatch):
    _write(news_dir / "nvda.md", "NVDA", "N")
    _write(news_dir / "aapl.md", "AAPL", "A")
    _titles(tmp_path)
    reads = _count_reads(monkeypatch)
    assert _titles(tmp_path, "AAPL") == {"A"}
    assert "aapl.md" in reads and "nvda.md" not in reads


def test_cached_items_are_copies_and_their_age_is_recomputed(tmp_path, news_dir, monkeypatch):
    _write(news_dir / "note.md", "NVDA")
    first = EquityVaultQueryAdapter(tmp_path).get_news("NVDA")["items"][0]
    first["title"] = "changed by a caller"
    first["affected_tickers"].append("BAD")

    class Later(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + timedelta(days=10)

    monkeypatch.setattr(module, "datetime", Later)
    second = EquityVaultQueryAdapter(tmp_path).get_news("NVDA")["items"][0]
    assert second["title"] == "T" and second["affected_tickers"] == ["NVDA"]
    assert second["age_hours"] - first["age_hours"] in (240, 241)


def test_news_is_newest_first_across_date_formats(tmp_path, news_dir):
    stamps = {
        "a": "2026-07-19 19:59:22",
        "b": "2026-12-19T23:47:00+00:00",
        "c": "2026-12-20T01:00:00+07:00",  # 18:00 UTC on 19 December
        "d": "2026-12-01",
        "e": "not a date",
    }
    for name, stamp in stamps.items():
        (news_dir / f"{name}.md").write_text(
            f"---\ntitle: {name}\ntickers: [NVDA]\nsource_url: https://x.test/{name}\npublished_at: {stamp}\n---\n- d\n",
            encoding="utf-8",
        )
    payload = EquityVaultQueryAdapter(tmp_path).get_news("NVDA")
    assert [item["title"] for item in payload["items"]] == ["b", "c", "d", "a", "e"]


def test_last_updated_is_the_newest_note_not_the_first_file(tmp_path, news_dir):
    for day in ("2026-07-19", "2026-12-20", "2026-08-01"):
        (news_dir / f"{day}.md").write_text(
            f"---\ntitle: {day}\ntickers: [NVDA]\nlast_updated: {day} 10:00:00\n---\n- d\n", encoding="utf-8"
        )
    assert EquityVaultQueryAdapter(tmp_path).get_news("NVDA")["last_updated"] == "2026-12-20 10:00:00"


def test_news_matches_the_uncached_note_scan(tmp_path, news_dir):
    videos = tmp_path / "30_Knowledge_Base" / "YouTube_Summaries"
    videos.mkdir()
    _write(videos / "video.md", "NVDA", "Video")
    _write(news_dir / "note.md", "NVDA", "Note")
    (news_dir / "list.md").write_text(
        "---\nticker: NVDA\ndate: 2026-12-02\n---\n1. **Listed** (Reuters)\n   - สรุปย่อ: detail\n", encoding="utf-8"
    )
    adapter = EquityVaultQueryAdapter(tmp_path)
    adapter.get_news("NVDA")
    cached = adapter.get_news("NVDA")
    scanned, _ = adapter.capture_news_and_notes("NVDA", include_extended=False)
    assert cached == scanned
    assert {item["title"] for item in cached["items"]} == {"Note", "Listed"}
    assert [video["title"] for video in cached["youtube_mentions"]] == ["Video"]


def test_date_cutoff_skip_is_not_remembered_as_unmatched(tmp_path, news_dir):
    _write(news_dir / "2020-01-01 old.md", "NVDA", "Old")
    adapter = EquityVaultQueryAdapter(tmp_path)
    assert adapter.list_notes("NVDA", days=3)["total_count"] == 0
    assert _titles(tmp_path) == {"Old"}


def test_extended_filename_match_survives_plain_scan(tmp_path, news_dir):
    (news_dir / "NVDA outlook.md").write_text("# Outlook\n- no symbol here\n", encoding="utf-8")
    adapter = EquityVaultQueryAdapter(tmp_path)
    assert adapter.list_notes("NVDA", days=0)["total_count"] == 0
    assert adapter.list_extended_notes("NVDA", days=0)["total_count"] == 1


def test_concurrent_scans_agree(tmp_path, news_dir):
    for index in range(40):
        _write(news_dir / f"n{index}.md", "NVDA" if index % 4 == 0 else "AAPL", f"N{index}")
    expected = {f"N{index}" for index in range(0, 40, 4)}
    with ThreadPoolExecutor(8) as pool:
        assert all(result == expected for result in pool.map(lambda _: _titles(tmp_path), range(24)))


def test_unmatched_cache_is_bounded(tmp_path, news_dir, monkeypatch):
    monkeypatch.setattr(module, "_MAX_UNMATCHED_TICKERS", 3)
    _write(news_dir / "miss.md", "ZZZZ")
    for ticker in ("AAPL", "MSFT", "NVDA", "AMD", "META"):
        _titles(tmp_path, ticker)
    assert len(module._unmatched_notes_cache) == 3


def test_news_media_cache_is_bounded(tmp_path, news_dir, monkeypatch):
    monkeypatch.setattr(module, "_MAX_NEWS_MEDIA_TICKERS", 2)
    for ticker in ("AAPL", "MSFT", "NVDA"):
        _titles(tmp_path, ticker)
    assert len(module._news_media_cache) == 2


def test_date_key_is_cached_and_refreshed_on_change(tmp_path, monkeypatch):
    path = tmp_path / "NVDA Equity Analysis 2026-12-01.json"
    path.write_text(json.dumps({"quant_signals": {"evaluated_at": "2026-12-01T01:00:00Z"}}), encoding="utf-8")
    first = EquityVaultQueryAdapter._date_key(path)
    original = json.load
    monkeypatch.setattr(module.json, "load", lambda *_: pytest.fail("should use cache"))
    assert EquityVaultQueryAdapter._date_key(path) == first
    monkeypatch.setattr(module.json, "load", original)
    path.write_text(json.dumps({"quant_signals": {"evaluated_at": "2026-12-02T01:00:00.5Z"}}), encoding="utf-8")
    assert EquityVaultQueryAdapter._date_key(path)[0] == "2026-12-02T01:00:00.5Z"


def test_malformed_sidecar_is_not_cached(tmp_path):
    path = tmp_path / "NVDA Equity Analysis 2026-12-01.json"
    path.write_text("{broken", encoding="utf-8")
    assert EquityVaultQueryAdapter._date_key(path)[0] == "2026-12-01"
    assert not module._evaluated_at_cache
