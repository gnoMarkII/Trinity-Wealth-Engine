"""Rules of the stock screener: who is compared, on what, and what a rank means."""
from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal

from core.equity_screener.eligibility import select_universe
from core.equity_screener.factors import compute_metrics, momentum_12_1, usable_years
from core.equity_screener.flags import compute_flags
from core.equity_screener.models import AnnualHistory, AnnualRow, MarketData, Membership, UniverseMember
from core.equity_screener.ranking import screen
from core.equity_screener.recipes import COMPUTED_FACTORS, PROVIDER_FACTORS, RECIPES

TODAY = date(2026, 12, 22)


def D(value) -> Decimal:
    return Decimal(str(value))


def member(symbol, sector="Technology", **changes) -> UniverseMember:
    values = dict(
        symbol=symbol, name=f"{symbol} Inc.", sector=sector, price=D(100), market_cap=D(10_000_000_000),
        avg_daily_volume=D(1_000_000), reporting_currency="USD", has_earnings_date=True, trailing_pe=D(20),
        dividend_yield_pct=D(3), change_52w_pct=D(10), avg_price_50d=D(100),
    )
    return UniverseMember(**{**values, **changes})


def year(end, profit=100, **changes) -> AnnualRow:
    values = dict(
        fiscal_end=end, assets=D(1000), net_income=D(profit) * D("0.8"), operating_income=D(profit), revenue=D(500),
        gross_profit=D(300), equity=D(600), operating_cash_flow=D(120), capex=D(20), dividends_paid=D(40),
    )
    return AnnualRow(**{**values, **changes})


def history(profits=(100, 100, 100, 100, 100), source="sec", **changes) -> AnnualHistory:
    first = 2026 - len(profits)
    rows = [year(date(first + i, 12, 31), p, revenue=D(500 + 20 * i), **changes) for i, p in enumerate(profits)]
    return AnnualHistory(tuple(rows), source)


def market(members, growers=None, **orders) -> MarketData:
    symbols = [m.symbol for m in members]
    return MarketData(members, {f: orders.get(f, symbols) for f in PROVIDER_FACTORS}, frozenset(symbols if growers is None else growers))


def by_symbol(result):
    return {s.member.symbol: s for s in result.stocks}


def test_recipe_weights_add_up_and_use_known_factors():
    known = {*PROVIDER_FACTORS, *COMPUTED_FACTORS, "quality"}
    for recipe in RECIPES.values():
        for weights in (recipe.general, recipe.financial):
            assert sum(weights.values()) == 100
            assert set(weights) <= known


def test_universe_removes_what_cannot_be_compared():
    kept, excluded = select_universe([
        member("GOOD"),
        member("BAC-PB"),
        member("BRK-B"),
        member("UTG", "Financial Services", is_asset_manager=True, has_earnings_date=False),
        member("BLK", "Financial Services", is_asset_manager=True),
        member("PLD", "Real Estate", is_reit=True),
        member("THIN", avg_daily_volume=D(1000)),
        member("NOCAP", market_cap=None),
        member("GOOG", name="Alphabet Inc.", avg_daily_volume=D(1_000_000)),
        member("GOOGL", name="Alphabet Inc.", avg_daily_volume=D(2_000_000)),
    ])
    assert [m.symbol for m in kept] == ["BLK", "BRK-B", "GOOD", "GOOGL"]
    assert excluded == {"preferred_share": 1, "fund": 1, "reit": 1, "illiquid": 1, "too_small": 1, "other_share_class": 1}


def test_a_report_counts_only_once_it_is_public():
    rows = [year(date(y, 9, 30)) for y in range(2020, 2027)]
    before = usable_years(rows, date(2026, 12, 28))
    after = usable_years(rows, date(2026, 12, 29))
    assert before[-1].fiscal_end == date(2025, 9, 30)
    assert after[-1].fiscal_end == date(2026, 9, 30)
    assert len(before) == len(after) == 5


def test_history_must_be_long_recent_and_unbroken():
    assert usable_years([year(date(y, 12, 31)) for y in (2023, 2024, 2025)], TODAY) == []
    assert usable_years([year(date(y, 12, 31)) for y in range(2019, 2025)], TODAY) == []  # latest report too old
    assert usable_years([year(date(y, 12, 31)) for y in (2021, 2022, 2024, 2025)], TODAY) == []


def test_operating_profit_missing_in_one_year_is_not_replaced_by_another_measure():
    rows = [*history().rows[:4], year(date(2025, 12, 31), operating_income=None)]
    metrics = compute_metrics(member("A"), rows, D(1))
    assert "operating_profitability_5y" not in metrics
    assert "gross_profitability_5y" in metrics


def test_foreign_profit_is_converted_before_it_meets_the_dollar_market_value():
    accounts = {"TSM": history((100, 100, 100, 100, 200), source="yahoo")}
    listed = market([member("TSM", reporting_currency="TWD", market_cap=D(3_000_000_000))])
    metrics = by_symbol(screen(listed, accounts, TODAY, usd_rates={"TWD": D("0.03")}))["TSM"].metrics
    assert metrics["earnings_yield_5y"] == D(96) * D("0.03") / D(3_000_000_000)
    assert metrics["latest_year_pe"] == D(3_000_000_000) / (D(160) * D("0.03"))
    assert "earnings_yield_5y" not in by_symbol(screen(listed, accounts, TODAY))["TSM"].metrics


def test_currency_of_the_accounts_wins_over_the_quoted_one():
    accounts = AnnualHistory(history().rows, "yahoo", "USD")  # as PBR: quoted as BRL, reported in dollars
    listed = market([member("PBR", reporting_currency="BRL", market_cap=D(8_000_000_000))])
    stock = by_symbol(screen(listed, {"PBR": accounts}, TODAY, usd_rates={"BRL": D("0.2")}))["PBR"]
    assert stock.metrics["earnings_yield_5y"] == D("0.00000001")
    assert stock.accounts_currency == "USD" and "foreign_currency_accounts" not in stock.flags


def test_average_yield_does_not_follow_a_wrong_quoted_pe():
    """CXW: a quoted P/E of 2.13 against 24 from the accounts made the average yield 38% instead of 3.4%."""
    m, rows = member("CXW", market_cap=D(1920), trailing_pe=D("2.13")), history().rows
    metrics = compute_metrics(m, rows, D(1))
    assert metrics["earnings_yield_5y"] == D(80) / D(1920)
    assert "pe_differs_from_accounts" in compute_flags(m, rows, metrics, "yahoo", "USD", TODAY)
    assert "pe_differs_from_accounts" not in compute_flags(replace(m, trailing_pe=D(20)), rows, metrics, "yahoo", "USD", TODAY)


def test_losses_and_weak_prices_are_flagged_but_stay_ranked():
    symbols = [f"S{i}" for i in range(6)]
    members = [member(s, change_52w_pct=D(10 * i)) for i, s in enumerate(symbols)]
    result = by_symbol(screen(market(members), {s: history((100, 100, 100, 100, -10 if s == "S1" else 100)) for s in symbols}, TODAY))
    assert [s for s in symbols if "losing_money" in result[s].flags] == ["S1"]
    assert [s for s in symbols if "weak_price" in result[s].flags] == ["S0"]
    assert "growth" in result["S0"].recipes


def test_momentum_leaves_out_the_last_month():
    m = member("A", price=D(150), change_52w_pct=D(50), avg_price_50d=D(120))
    assert momentum_12_1(m) == D("0.2")


def test_ranks_compare_within_the_sector_only():
    members = [member("T1"), member("T2"), member("E1", "Energy"), member("E2", "Energy")]
    result = by_symbol(screen(
        market(members),
        {"T1": history((300,) * 5), "T2": history((200,) * 5), "E1": history((20,) * 5), "E2": history((10,) * 5)},
        TODAY,
    ))
    assert result["E1"].percentiles["operating_profitability_5y"] == 100
    assert result["T2"].percentiles["operating_profitability_5y"] == 0


def test_equal_values_share_a_percentile():
    members = [member(s) for s in "ABC"]
    result = by_symbol(screen(market(members), {s: history() for s in "ABC"}, TODAY))
    assert {s.percentiles["operating_profitability_5y"] for s in result.values()} == {D("50.00")}


def test_one_peak_year_does_not_beat_steady_profit():
    members = [member("STEADY"), member("PEAK"), *(member(f"X{i}") for i in range(4))]
    histories = {"STEADY": history((150,) * 5), "PEAK": history((10, 20, 10, 20, 400))}
    histories.update({f"X{i}": history((100 + i,) * 5) for i in range(4)})
    result = by_symbol(screen(market(members), histories, TODAY))
    assert result["STEADY"].recipes["quality"].rank < result["PEAK"].recipes["quality"].rank
    assert "peak_earnings" in result["PEAK"].flags
    assert "peak_earnings" not in result["STEADY"].flags


def test_profit_far_below_its_average_is_flagged():
    result = by_symbol(screen(market([member("ZIM")]), {"ZIM": history((400, 400, 100, 100, 50))}, TODAY))
    assert "falling_earnings" in result["ZIM"].flags


def test_other_flags():
    m = member("A", reporting_currency="TWD", next_earnings=TODAY + timedelta(days=14))
    rows = [*history(source="yahoo").rows[:4], year(date(2025, 12, 31), 100, net_income=D(130))]
    flags = by_symbol(screen(market([m]), {"A": AnnualHistory(tuple(rows), "yahoo")}, TODAY))["A"].flags
    assert flags == ["non_operating_gain", "foreign_currency_accounts", "accounts_from_yahoo", "earnings_soon"]


def test_financials_use_their_own_factors():
    rows = history(operating_income=None, gross_profit=None)
    bank = by_symbol(screen(market([member("JPM", "Financial Services")]), {"JPM": rows}, TODAY))["JPM"]
    assert bank.recipes["quality"].factors_used_pct == 100


def test_quality_gate_removes_the_most_expensive():
    symbols = [f"S{i}" for i in range(11)]
    result = screen(market([member(s) for s in symbols]), {s: history() for s in symbols}, TODAY)
    missing = [s for s, x in by_symbol(result).items() if "quality" not in x.recipes]
    assert missing == ["S10", "S9"]
    assert result.not_ranked["quality"] == {"too_expensive": 2}


def test_dividend_gate_reasons():
    members = [
        member("OK"), member("LOWYIELD", dividend_yield_pct=D(1)), member("NOGROW"), member("UNCOVERED"),
        member("SHRINK"), member("NEW"),
    ]
    shrinking = [year(date(2021 + i, 12, 31), revenue=D(500 - i)) for i in range(5)]
    histories = {s: history() for s in ("OK", "LOWYIELD", "NOGROW")}
    histories.update(UNCOVERED=history(dividends_paid=D(200)), SHRINK=AnnualHistory(tuple(shrinking), "sec"))
    result = screen(market(members, growers=["OK", "UNCOVERED", "SHRINK", "NEW", "LOWYIELD"]), histories, TODAY)
    assert [s for s, x in by_symbol(result).items() if "dividend" in x.recipes] == ["OK"]
    assert result.not_ranked["dividend"] == {
        "yield_too_low": 1, "dividend_not_growing": 1, "dividend_not_covered": 1, "revenue_shrinking": 1, "history_too_short": 1,
    }


def test_dividend_list_needs_quality():
    symbols = [f"S{i}" for i in range(5)]
    histories = {s: history((300 - 40 * i,) * 5) for i, s in enumerate(symbols)}
    result = screen(market([member(s) for s in symbols]), histories, TODAY)
    # Quality percentiles 100, 75, 50, 25, 0: the bottom 30% stay out.
    assert [s for s, x in by_symbol(result).items() if "dividend" in x.recipes] == ["S0", "S1", "S2"]
    assert result.not_ranked["dividend"] == {"low_quality": 2}


def test_utilities_cover_dividends_from_profit():
    building = history(capex=D(500))  # invests far more than its operations bring in
    result = screen(
        market([member("AEP", "Utilities"), member("TECH")]), {"AEP": building, "TECH": building}, TODAY
    )
    assert [s for s, x in by_symbol(result).items() if "dividend" in x.recipes] == ["AEP"]
    assert by_symbol(result)["AEP"].metrics["dividend_cover_5y"] == 2


def test_too_little_data_is_counted_not_hidden():
    result = screen(market([member("A"), member("B")], pb=[], pe=[], ev_ebitda=["A", "B"]), {"A": history((200,) * 5), "B": history()}, TODAY)
    # Without P/E and P/B, 70% of the Value weight is left, which is just enough.
    assert by_symbol(result)["A"].recipes["value"].factors_used_pct == 70
    result = screen(market([member("A"), member("B")], ev_ebitda=[]), {"A": history((200,) * 5), "B": history()}, TODAY)
    assert result.not_ranked["quality"] == {"price_unknown": 2}


def test_membership_enters_at_80_and_leaves_below_65():
    symbols = [f"S{i:02d}" for i in range(11)]  # percentiles 100, 90, 80, 70, 60, ...
    histories = {s: history((300 - 10 * i,) * 5) for i, s in enumerate(symbols)}
    data = market([member(s) for s in symbols], ev_ebitda=list(symbols))
    # Two names fail the price gate, so nine are ranked: 100, 87.5, 75, 62.5, ...
    before = Membership(members={"S02": "2026-11-01", "S03": "2026-11-01"}, dropped={"S08": "2026-10-01", "S07": "2026-12-01"})
    result = screen(data, histories, TODAY, {"quality": before})
    now = result.membership["quality"]
    assert now.members == {"S00": "2026-12-22", "S01": "2026-12-22", "S02": "2026-11-01"}
    assert now.dropped == {"S03": "2026-12-22", "S07": "2026-12-01"}
    fresh = screen(data, histories, TODAY).membership["quality"]
    assert set(fresh.members) == {"S00", "S01"}


def test_member_that_fails_a_gate_is_reported_as_dropped():
    before = {"dividend": Membership(members={"A": "2026-11-01"})}
    result = screen(market([member("A", dividend_yield_pct=D(1))]), {"A": history()}, TODAY, before)
    assert result.membership["dividend"].dropped == {"A": "2026-12-22"}


def test_dividend_yield_is_ranked_from_the_quotes():
    members = [member("LOW", dividend_yield_pct=D(2)), member("HIGH", dividend_yield_pct=D(5)), member("NONE", dividend_yield_pct=D(0))]
    result = screen(market(members), {m.symbol: history() for m in members}, TODAY)
    found = {s: x.percentiles.get("dividend_yield") for s, x in by_symbol(result).items()}
    assert found == {"HIGH": 100, "LOW": 0, "NONE": None}
    assert result.factor_coverage["dividend_yield"] == 2
