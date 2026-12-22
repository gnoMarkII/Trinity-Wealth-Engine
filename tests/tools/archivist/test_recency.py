"""Newer notes come first on equal scores, and rank higher when the question asks for the latest."""
from datetime import date, timedelta
from types import SimpleNamespace

import pytest

from tools.archivist.hybrid_retriever import HybridRetriever
from tools.archivist.recency import note_date, recency_weight, split_recency
from tools.archivist.search import _format_search_results

TODAY = date(2026, 12, 22)


@pytest.mark.parametrize(("query", "expected"), [
    ("เงินเฟ้อล่าสุด", ("เงินเฟ้อ", True)),
    ("ข่าว NVDA ช่วงนี้", ("ข่าว NVDA", True)),
    ("หุ้นเด่นเร็ว ๆ นี้", ("หุ้นเด่น", True)),
    ("Latest inflation this  week", ("inflation", True)),
    ("ล่าสุด", ("ล่าสุด", True)),
    ("current ratio", ("current ratio", False)),
    ("มูลค่าปัจจุบัน", ("มูลค่าปัจจุบัน", False)),
])
def test_time_words_are_taken_out_of_the_query(query, expected):
    assert split_recency(query) == expected


def test_date_comes_from_the_catalog_then_the_file_name():
    assert note_date("2026-10-14", "a/2026-01-01 x.md") == date(2026, 10, 14)
    assert note_date(date(2026, 10, 14), "x.md") == date(2026, 10, 14)
    assert note_date(None, "a/_undated/Sector_2026-10-29_sr.md") == date(2026, 10, 29)
    assert note_date("None", "a/2026-13-45.md") is None


def test_weight_fades_with_age_and_ignores_future_dates():
    assert recency_weight(TODAY, TODAY) == recency_weight(date(2027, 1, 5), TODAY) == 2.0
    assert recency_weight(date(2026, 11, 22), TODAY) == 1.5
    assert recency_weight(None, TODAY) == 1.0


def _search(tmp_path, notes, query, k=5):
    """notes: (file name, catalog date, title, body)."""
    entries = []
    for name, day, title, body in notes:
        (tmp_path / name).write_text(body, encoding="utf-8")
        entries.append(SimpleNamespace(relative_path=name, note_id=name, title=title, ticker="", date=day))
    database = tmp_path / "catalog.db"
    database.write_bytes(b"x")
    catalog = SimpleNamespace(iter_notes=lambda page_size: iter(entries))
    found = HybridRetriever(tmp_path, catalog, database).search(query, k=k, today=TODAY)
    return [document.metadata["relative_path"] for document in found]


def test_equal_scores_put_the_newest_first_even_behind_many_old_notes(tmp_path):
    old = [(f"2026-07-{day:02d} {n}.md", f"2026-07-{day:02d}", "note", "inflation") for day in range(1, 31) for n in "ab"]
    recent = [("z.md", "2026-10-23", "note", "inflation"), ("a undated.md", None, "note", "inflation")]
    # 60 older notes on the same score, and only 40 candidates are kept.
    assert _search(tmp_path, old + recent, "inflation")[0] == "z.md"
    assert _search(tmp_path, old[:3] + recent, "inflation")[-1] == "a undated.md"


def test_asking_for_the_latest_beats_a_slightly_better_old_match_only_then(tmp_path):
    notes = [
        ("old.md", "2026-07-01", "note", "เงินเฟ้อ เงินเฟ้อ เงินเฟ้อ"),
        ("new.md", "2026-12-20", "note", "เงินเฟ้อ"),
    ]
    assert _search(tmp_path, notes, "เงินเฟ้อล่าสุด") == ["new.md", "old.md"]
    assert _search(tmp_path, notes, "เงินเฟ้อ") == ["old.md", "new.md"]


def test_latest_earnings_still_finds_the_earnings_call_behind_newer_notes(tmp_path):
    body = "GOOGL revenue and earnings"
    notes = [("call.md", "2026-11-12", "GOOGL Earnings Call Q3 2026", "GOOGL earnings call")]
    notes += [(f"quant {day}.md", f"2026-12-{day}", f"GOOGL Quant Signals 2026-12-{day}", body) for day in (18, 19, 20)]
    notes += [(f"news {day}.md", f"2026-12-{day}", f"GOOGL Latest News 2026-12-{day}", body) for day in (18, 19, 20)]
    assert "call.md" in _search(tmp_path, notes, "GOOGL latest earnings")[:3]


def test_results_state_the_date_of_each_note():
    def result(path, day):
        return SimpleNamespace(page_content="x", metadata={"relative_path": path, "date": day})

    noted = date.today() - timedelta(days=60)
    text = _format_search_results("q", [result("a.md", str(noted)), result("b.md", None)])
    assert f"วันที่: {noted} (60 วันก่อน) | แหล่งที่มา: [a.md]" in text
    assert "วันที่: ไม่ระบุ | แหล่งที่มา: [b.md]" in text
