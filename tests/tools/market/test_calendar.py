"""Unit tests for tools/market/calendar.py in-memory caching behavior.

Phase 2 ของ fix Corporate Calendar bug (2026-08-12): ผลลัพธ์ว่างเปล่า (ไม่มีทั้ง
Earnings Date และ Ex-Dividend Date) ต้อง cache ด้วย TTL สั้น (เหมือน failure cache)
แทน TTL ยาว 4 ชม. เพราะอาจเป็นแค่ transient hiccup (เช่น yfinance session/crumb
เสียเงียบๆ) ไม่ใช่ "ไม่มีกิจกรรมจริง" เสมอไป
"""
from datetime import date, datetime, timezone

import pytest

import tools.market.calendar as calendar_mod


@pytest.fixture(autouse=True)
def _clear_calendar_caches():
    """กัน state รั่วข้าม test — module-level dict ไม่ reset เองระหว่าง test"""
    calendar_mod._CALENDAR_CACHE.clear()
    calendar_mod._CALENDAR_FAILED_CACHE.clear()
    yield
    calendar_mod._CALENDAR_CACHE.clear()
    calendar_mod._CALENDAR_FAILED_CACHE.clear()


def test_empty_result_refetches_after_short_ttl(monkeypatch):
    """ผลลัพธ์ว่างเปล่าต้องหมดอายุเร็ว (60s) ไม่ใช่ 4 ชม. เผื่อเป็นแค่ transient hiccup"""
    call_count = {"n": 0}

    def fake_fetch(symbol, timeout=5.0):
        call_count["n"] += 1
        return {}

    monkeypatch.setattr(calendar_mod, "_fetch_yf_calendar_blocking", fake_fetch)

    fake_now = [1000.0]
    monkeypatch.setattr(calendar_mod.time, "time", lambda: fake_now[0])

    assert calendar_mod.get_asset_calendar("PG") == {}
    assert call_count["n"] == 1

    # ยังไม่ถึง 60 วินาที — ต้องยังใช้ cache เดิม ไม่ fetch ซ้ำ
    fake_now[0] = 1000.0 + 30
    assert calendar_mod.get_asset_calendar("PG") == {}
    assert call_count["n"] == 1

    # เกิน 60 วินาที — ต้อง fetch ใหม่
    fake_now[0] = 1000.0 + 61
    assert calendar_mod.get_asset_calendar("PG") == {}
    assert call_count["n"] == 2


def test_nonempty_result_stays_cached_past_short_ttl(monkeypatch):
    """ผลลัพธ์ที่มีข้อมูลจริงต้องยัง cache นาน 4 ชม. ตามปกติ ไม่ใช่หมดอายุเร็วแบบผลลัพธ์ว่าง"""
    call_count = {"n": 0}
    real_cal = {"Earnings Date": ["2026-10-22"], "Ex-Dividend Date": "2026-07-24"}

    def fake_fetch(symbol, timeout=5.0):
        call_count["n"] += 1
        return real_cal

    monkeypatch.setattr(calendar_mod, "_fetch_yf_calendar_blocking", fake_fetch)

    fake_now = [2000.0]
    monkeypatch.setattr(calendar_mod.time, "time", lambda: fake_now[0])

    assert calendar_mod.get_asset_calendar("PG") == real_cal
    assert call_count["n"] == 1

    # ผ่านไป 61 วินาที (เกิน short TTL แต่ยังไม่เกิน 4 ชม.) — ต้องยังใช้ cache เดิม
    fake_now[0] = 2000.0 + 61
    assert calendar_mod.get_asset_calendar("PG") == real_cal
    assert call_count["n"] == 1

    # เกิน 4 ชม. — ต้อง fetch ใหม่
    fake_now[0] = 2000.0 + 4 * 3600 + 1
    assert calendar_mod.get_asset_calendar("PG") == real_cal
    assert call_count["n"] == 2


def test_is_empty_calendar():
    assert calendar_mod._is_empty_calendar({}) is True
    assert calendar_mod._is_empty_calendar({"Dividend Date": "2026-08-17"}) is True
    assert calendar_mod._is_empty_calendar({"Earnings Date": ["2026-10-22"]}) is False
    assert calendar_mod._is_empty_calendar({"Ex-Dividend Date": "2026-07-24"}) is False


def _real_ticker_answering(symbol, stamps, monkeypatch):
    """yfinance's own class with only the network answer made up, so an upgrade that breaks us fails here."""
    import yfinance as yf

    ticker = yf.Ticker(symbol)
    answer = {"quoteSummary": {"result": [{"calendarEvents": {"earnings": {"earningsDate": stamps}}}]}}
    monkeypatch.setattr(ticker._quote, "_fetch", lambda modules: answer)
    return ticker


@pytest.mark.parametrize(
    "symbol, utc, day",
    [
        ("TEST", datetime(2027, 1, 28, 1, 0), date(2027, 1, 27)),  # evening in New York, next day in Bangkok and London
        ("TEST", datetime(2027, 1, 14, 13, 30), date(2027, 1, 14)),
        ("TEST.BK", datetime(2027, 2, 23, 20, 0), date(2027, 2, 24)),
    ],
)
def test_earnings_day_is_the_day_in_the_companys_market(symbol, utc, day, monkeypatch):
    ticker = _real_ticker_answering(symbol, [int(utc.replace(tzinfo=timezone.utc).timestamp())], monkeypatch)
    assert calendar_mod._read_calendar(ticker, symbol)["Earnings Date"] == [day]


def test_calendar_without_earnings_stays_as_it_is():
    from types import SimpleNamespace

    assert calendar_mod._read_calendar(SimpleNamespace(calendar=None), "TEST") == {}
    only_dividend = {"Ex-Dividend Date": date(2027, 1, 5)}
    assert calendar_mod._read_calendar(SimpleNamespace(calendar=only_dividend), "TEST") == only_dividend
