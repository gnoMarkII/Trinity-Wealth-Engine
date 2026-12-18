"""Treasury auction series selection and cadence-based staleness."""
from datetime import date
from types import SimpleNamespace

from tools.market.terminal_v2.adapters.treasury_adapter import _auction_history_filter
from tools.market.terminal_v2.application.terminal_data_service import TerminalDataService
from tools.market.terminal_v2.domain.calculations import auction_age_stale_reason


def test_note_filter_includes_reopenings_and_excludes_tips():
    f = _auction_history_filter("Note", "10-Year")
    assert "original_security_term:eq:10-Year" in f
    assert "inflation_index_security:eq:No" in f
    assert "security_term:eq:10-Year" not in f.replace("original_security_term", "")


def test_bill_filter_uses_auctioned_term():
    f = _auction_history_filter("Bill", "13-Week")
    assert "security_term:eq:13-Week" in f
    assert "original_security_term" not in f


def test_auction_age_respects_cadence():
    today = date(2026, 12, 18)
    assert auction_age_stale_reason("Bill", "2026-12-08", today) is None  # 10 days
    assert "14-day" in auction_age_stale_reason("Bill", "2026-10-13", today)
    assert auction_age_stale_reason("Note", "2026-11-12", today) is None  # 36 days
    assert "45-day" in auction_age_stale_reason("Note", "2026-10-07", today)
    assert auction_age_stale_reason("Note", "", today) == "Missing or invalid auction date"


def _auction(d, btc):
    return SimpleNamespace(
        auction_date=d, bid_to_cover_ratio=btc, high_yield=4.1, high_investment_rate=None,
        high_discount_rate=None, offering_amount_usd=None, total_accepted_usd=None,
        fetched_at=0.0, is_stale=False, stale_reason=None,
    )


def _service_with(auctions):
    svc = TerminalDataService.__new__(TerminalDataService)
    svc._auction_history = SimpleNamespace(fetch_completed_auction_history=lambda **_: tuple(auctions))
    return svc


def test_demand_summary_marks_lagging_source_stale():
    old = [_auction(f"2026-{m:02d}-10", 2.5) for m in (10, 9, 8, 7, 6)]
    snap = _service_with(old).get_auction_demand_summary(security_type="Note", security_term="10-Year")
    assert snap.is_stale is True
    assert "auction cadence" in snap.stale_reason


def test_demand_summary_fresh_auction_not_stale():
    today = date.today()
    fresh = [_auction(today.isoformat(), 2.6)] + [_auction("2026-01-10", 2.5)] * 4
    snap = _service_with(fresh).get_auction_demand_summary(security_type="Note", security_term="10-Year")
    assert snap.is_stale is False
    assert snap.stale_reason is None
