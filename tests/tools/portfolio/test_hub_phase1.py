"""Test Phase 1 Portfolio Hub backend extensions: fundamentals cache, derived metrics, structured accessors, and atomic upsert."""
import time
from unittest.mock import MagicMock, patch
import pytest


def test_fetch_fundamentals_ttl_and_caching(isolated_portfolio):
    pt = isolated_portfolio
    post, state = pt._load_or_init()
    # Add a stock holding
    h = pt.Holding(
        symbol="AAPL",
        asset_type="Stock",
        units=10,
        avg_cost_usd=150.0,
        current_price_usd=200.0,
    )
    state.holdings.append(h)

    mock_info = {
        "quoteType": "EQUITY",
        "maxAge": 86400,
        "trailingPE": 25.5,
        "trailingEps": 4.12,
        "payoutRatio": 0.4,
        "marketCap": 250_000_000_000,
        "dividendRate": 1.5,
        "dividendYield": 0.74,  # percent, as Yahoo sends it
        "longName": "Apple Inc.",
    }

    with patch("yfinance.Ticker") as mock_ticker:
        mock_instance = MagicMock()
        mock_instance.info = mock_info
        mock_ticker.return_value = mock_instance

        results = pt._fetch_fundamentals(state, force=False)
        assert results.get("AAPL") == "ok"
        assert h.pe_ratio == 25.5
        assert h.eps == 4.12
        assert h.payout_ratio == 40.0
        assert h.market_cap_value == 250_000_000_000
        assert h.dividend_per_share == 1.5
        assert h.dividend_yield == 0.74
        assert h.company_name == "Apple Inc."
        assert h.fundamentals_updated_at is not None
        assert mock_ticker.call_count == 1

        # Second call within TTL should NOT trigger yfinance call when force=False
        results2 = pt._fetch_fundamentals(state, force=False)
        assert mock_ticker.call_count == 1

        # Force reads again, from the answer that every page shares for some hours
        assert pt._fetch_fundamentals(state, force=True)["AAPL"] == "ok"
        assert mock_ticker.call_count == 1


def test_dividend_yield_falls_back_to_the_trailing_fraction(isolated_portfolio):
    pt = isolated_portfolio
    _, state = pt._load_or_init()
    h = pt.Holding(symbol="NVDA", asset_type="Stock", units=1, avg_cost_usd=100.0, current_price_usd=130.0)
    state.holdings.append(h)
    with patch("yfinance.Ticker") as mock_ticker:
        mock_ticker.return_value = MagicMock(info={"trailingAnnualDividendYield": 0.0038})
        pt._fetch_fundamentals(state, force=True)
    assert h.dividend_yield == 0.38


def test_recalc_fundamentals_derived(isolated_portfolio):
    pt = isolated_portfolio
    post, state = pt._load_or_init()
    state.fx_rates["USDTHB"] = 35.0

    # Stock 1: Mega Cap + Dividend + USD cost
    h1 = pt.Holding(
        symbol="MEGA",
        asset_type="Stock",
        units=100,
        avg_cost_usd=100.0,
        current_price_usd=120.0,
        market_cap_value=250_000_000_000,  # >= $200B -> Mega
        dividend_per_share=5.0,
    )
    # Stock 2: Small Cap + THB cost
    h2 = pt.Holding(
        symbol="SMALL",
        asset_type="Stock",
        units=1000,
        avg_cost_thb=10.0,
        current_price_thb=12.0,
        market_cap_value=1_000_000_000,  # < $2B -> Small
    )
    state.holdings.extend([h1, h2])

    pt._recalc_all(state)

    # Check H1
    assert h1.market_cap_tier == "Mega"
    # yield_on_cost: (5.0 / 100.0) * 100 = 5.0%
    assert h1.yield_on_cost == 5.0
    # unrealized_pnl_value: market_value_thb - cost_thb
    # market_value_thb = 100 * 120 * 35 = 420000; cost_thb = 100 * 100 * 35 = 350000 -> 70000
    assert h1.unrealized_pnl_value == 70000.0

    # Check H2
    assert h2.market_cap_tier == "Small"
    assert h2.yield_on_cost is None
    # market_value_thb = 1000 * 12 = 12000; cost_thb = 1000 * 10 = 10000 -> 2000
    assert h2.unrealized_pnl_value == 2000.0


def test_get_structured_bucket_allocation(isolated_portfolio):
    pt = isolated_portfolio
    post, state = pt._load_or_init()
    state.fx_rates["USDTHB"] = 35.0

    # Define targets: 60% Core, 40% Growth
    state.allocation_targets = [
        pt.AllocationTarget(bucket_id="core", name="Core Portfolio", target_percent=60.0),
        pt.AllocationTarget(bucket_id="growth", name="Growth Portfolio", target_percent=40.0),
    ]

    h1 = pt.Holding(
        symbol="CORE_ETF",
        asset_type="Stock",
        units=100,
        avg_cost_thb=600.0,
        current_price_thb=600.0,
        bucket_id="core",
    )
    h2 = pt.Holding(
        symbol="GROWTH_STK",
        asset_type="Stock",
        units=100,
        avg_cost_thb=400.0,
        current_price_thb=400.0,
        bucket_id="growth",
    )
    state.holdings.extend([h1, h2])
    pt._save(post, state)

    summaries, warning = pt.get_structured_bucket_allocation(state)
    assert warning is None
    assert len(summaries) == 2
    core_sum = next(s for s in summaries if s["bucket_id"] == "core")
    assert core_sum["actual_value_thb"] == 60000.0
    assert core_sum["actual_percent"] == 60.0
    assert core_sum["variance"] == 0.0

    # Check warning when targets don't sum to 100%
    state.allocation_targets[1].target_percent = 30.0  # Sum is now 90%
    _, warning = pt.get_structured_bucket_allocation(state)
    assert warning is not None
    assert "ไม่เท่ากับ 100%" in warning


def test_record_performance_snapshot_atomic_upsert(isolated_portfolio):
    pt = isolated_portfolio
    post, state = pt._load_or_init()
    state.fx_rates["USDTHB"] = 35.0
    h = pt.Holding(symbol="CASH_THB", asset_type="Cash", units=100_000.0)
    state.holdings.append(h)
    pt._save(post, state)

    # First snapshot record
    res1 = pt.record_performance_snapshot.invoke({"refresh_prices": False})
    assert "recorded" in res1
    history1 = pt.get_structured_performance_history()
    assert len(history1) == 1
    assert history1[0]["Total_NAV"] == 100_000.0

    # Modify NAV and record snapshot again on the same day
    h.units = 150_000.0
    pt._save(post, state)
    res2 = pt.record_performance_snapshot.invoke({"refresh_prices": False})
    assert "recorded" in res2

    # Same-day snapshots are immutable revisions; readers retain both and expose the latest NAV.
    history2 = pt.get_structured_performance_history()
    assert len(history2) == 2
    assert [row["Revision"] for row in history2] == [1, 2]
    assert history2[-1]["Total_NAV"] == 150_000.0


def test_structured_read_accessors(isolated_portfolio):
    pt = isolated_portfolio
    # Portfolio state accessor
    state = pt.get_structured_portfolio_state(refresh_prices=False, fetch_fundamentals=False)
    assert state.summary is not None

    # Watchlist accessor
    pt.add_to_watchlist.invoke({"symbol": "TSLA", "asset_type": "Stock", "target_price": 200.0})
    wl = pt.get_structured_watchlist()
    assert len(wl.items) == 1
    assert wl.items[0].symbol == "TSLA"

    # Journal accessor
    pt.append_trading_journal.invoke({"entry": "Initial setup note."})
    journal = pt.get_structured_journal()
    assert len(journal) == 1
    assert "Initial setup note." in journal[0]["content"]

    # Goals accessor
    pt.set_goal.invoke({"name": "Retirement", "target_amount_thb": 10_000_000.0, "goal_type": "nav_target"})
    goals = pt.get_structured_goals()
    assert len(goals) == 1
    assert goals[0]["name"] == "Retirement"



def test_price_ratios_follow_the_price_between_company_updates(isolated_portfolio):
    pt = isolated_portfolio
    _, state = pt._load_or_init()
    state.fx_rates["USDTHB"] = 35.0
    common = {"asset_type": "Stock", "units": 1}
    us = pt.Holding(symbol="AAA", avg_cost_usd=80.0, current_price_usd=125.0, eps=5.0, pe_ratio=20.0, dividend_per_share=2.0, dividend_yield=2.0, **common)
    th = pt.Holding(symbol="BBB.BK", avg_cost_thb=8.0, current_price_thb=12.5, eps=0.5, pe_ratio=20.0, dividend_per_share=0.5, dividend_yield=5.0, **common)
    loss = pt.Holding(symbol="CCC", avg_cost_usd=80.0, current_price_usd=100.0, eps=-1.0, pe_ratio=30.0, **common)
    # Profit per share in another currency than the price: Yahoo's own ratio is kept
    foreign = pt.Holding(symbol="DDD", avg_cost_usd=80.0, current_price_usd=100.0, eps=150.0, pe_ratio=21.0, **common)
    unpriced = pt.Holding(symbol="EEE", avg_cost_usd=80.0, eps=5.0, pe_ratio=20.0, dividend_per_share=2.0, dividend_yield=2.0, **common)
    state.holdings.extend([us, th, loss, foreign, unpriced])

    pt._recalc_all(state)
    assert (us.pe_ratio, us.dividend_yield) == (25.0, 1.6)
    assert (th.pe_ratio, th.dividend_yield) == (25.0, 4.0)
    assert (loss.pe_ratio, loss.dividend_yield) == (None, None)
    assert foreign.pe_ratio == 21.0
    assert (unpriced.pe_ratio, unpriced.dividend_yield) == (20.0, 2.0)


def test_company_figures_that_are_gone_are_removed_but_an_empty_answer_keeps_them(isolated_portfolio):
    from tools.portfolio.services.portfolio_state_service import _merge_refreshed_market_fields

    pt = isolated_portfolio
    _, state = pt._load_or_init()
    h = pt.Holding(
        symbol="AAA", asset_type="Stock", units=1, avg_cost_usd=80.0, current_price_usd=100.0, company_name="Alpha",
        eps=5.0, pe_ratio=20.0, dividend_per_share=2.0, dividend_yield=2.0, fundamentals_updated_at=1.0,
    )
    state.holdings.append(h)
    saved = state.model_copy(deep=True)

    with patch("yfinance.Ticker") as ticker:
        ticker.return_value = MagicMock(info={"quoteType": "EQUITY", "symbol": "AAA", "trailingPegRatio": None})
        assert pt._fetch_fundamentals(state)["AAA"].startswith("error")
        assert (h.eps, h.dividend_yield, h.fundamentals_updated_at) == (5.0, 2.0, 1.0)

        ticker.return_value = MagicMock(info={"trailingEps": -1.2, "marketCap": 5_000_000_000})
        assert pt._fetch_fundamentals(state)["AAA"] == "ok"
    assert (h.eps, h.pe_ratio, h.dividend_per_share, h.dividend_yield, h.company_name) == (-1.2, None, None, None, "Alpha")

    _merge_refreshed_market_fields(saved, state, merge_prices=False, merge_fundamentals=True)
    kept = next(x for x in saved.holdings if x.symbol == "AAA")
    assert (kept.eps, kept.pe_ratio, kept.dividend_yield, kept.company_name) == (-1.2, None, None, "Alpha")
