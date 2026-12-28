"""Everything owned, added up over all portfolios. All data is made up."""
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import pytest

from application.net_worth.service import NetWorthService
from core.portfolio.net_worth import OwnedAsset, OwnedPortfolio, access_of, add_up, is_out_of_date
from tools.portfolio.domain.models import Holding, PortfolioState, PvdHoldingValuation

TODAY = date(2026, 12, 28)


def asset(symbol="AAA", kind="Stock", value="100", currency="THB", day=TODAY, has_price=True):
    return OwnedAsset(symbol, kind, Decimal(value), currency, day, has_price)


@pytest.mark.parametrize("kind, access", [
    ("Cash", "now"), ("Stock", "days"), ("Fund", "days"), ("Gold", "days"),
    ("PVD", "tied"), ("Coop", "tied"), ("Fund-RMF", "tied"), ("ThaiESG", "tied"),
])
def test_how_soon_each_kind_can_be_used(kind, access):
    assert access_of(kind) == access


@pytest.mark.parametrize("kind, currency, day, old", [
    ("Stock", "THB", date(2026, 12, 21), False), ("Stock", "THB", date(2026, 12, 20), True),
    ("Stock", "USD", date(2026, 12, 25), False), ("Stock", "USD", date(2026, 12, 24), True),
    ("PVD", "THB", date(2026, 6, 30), False), ("PVD", "THB", date(2026, 6, 27), True),
    ("Fund", "THB", None, True), ("Cash", "THB", None, False), ("Coop", "THB", date(2024, 2, 20), False),
])
def test_when_a_figure_is_out_of_date(kind, currency, day, old):
    assert is_out_of_date(asset(kind=kind, currency=currency, day=day), TODAY) is old


def test_the_total_is_the_sum_of_every_line_whichever_way_it_is_split():
    worth = add_up([
        OwnedPortfolio("small", "Small", [asset("CASH_THB", "Cash", "100.10", day=None)]),
        OwnedPortfolio("big", "Big", [asset(value="200.20"), asset("BBB", "Fund", "0.30", day=date(2026, 12, 24)),
                                      asset("C", "Coop", "99.40", day=date(2024, 2, 20))]),
    ], TODAY)
    assert worth.total_thb == Decimal("400.00") == sum(p.value_thb for p in worth.portfolios)
    assert worth.total_thb == sum(g.value_thb for g in worth.access) == sum(t.value_thb for g in worth.access for t in g.types)
    big, small = worth.portfolios
    assert (big.portfolio_id, big.share_pct, small.share_pct) == ("big", Decimal("75.0"), Decimal("25.0"))
    # The day the cooperative shares were bought says nothing about how old the figure is
    assert (big.oldest_day, big.newest_day, small.oldest_day) == (date(2026, 12, 24), TODAY, None)
    assert worth.is_complete


def test_nothing_owned_is_zero_and_not_an_error():
    worth = add_up([], TODAY)
    assert (worth.total_thb, worth.is_complete, [g.share_pct for g in worth.access]) == (0, True, [0, 0, 0])


def _service(states):
    def read(refresh_prices, portfolio_id):
        assert refresh_prices is False
        if isinstance(states[portfolio_id], Exception):
            raise states[portfolio_id]
        return states[portfolio_id]

    metas = [SimpleNamespace(id=pid, name=pid.upper()) for pid in states]
    return NetWorthService(SimpleNamespace(list_portfolios=lambda: metas, get_structured_portfolio_state=read), lambda: TODAY)


def _state(*holdings):
    return PortfolioState(last_updated="2026-12-28T00:00:00", holdings=list(holdings))


def test_saved_holdings_are_read_with_the_day_each_figure_is_of():
    statement = PvdHoldingValuation.model_construct(as_of_date=date(2026, 6, 30))
    fund = Holding(symbol="PVD_X", asset_type="PVD", units=1, market_value_thb=300).model_copy(update={"pvd_valuation": statement})
    worth = _service({
        "main": _state(
            Holding(symbol="AAA", asset_type="Stock", units=1, market_value_thb=50, current_price_usd=1, price_as_of="2026-12-23"),
            Holding(symbol="GONE", asset_type="Stock", units=0, market_value_thb=0),
            Holding(symbol="NEW", asset_type="Stock", units=5, valuation_status="MISSING_PRICE", price_as_of=None),
        ),
        "pvd": _state(fund),
    }).get()
    pvd, main = worth.portfolios
    assert (pvd.value_thb, pvd.oldest_day, pvd.from_statement, pvd.out_of_date) == (300, date(2026, 6, 30), True, [])
    assert (main.value_thb, main.out_of_date, main.without_price) == (50, ["AAA"], ["NEW"])
    assert not worth.is_complete


def test_a_portfolio_that_cannot_be_read_is_named_and_the_rest_still_adds_up():
    worth = _service({"ok": _state(Holding(symbol="CASH_THB", asset_type="Cash", units=10, market_value_thb=10)),
                      "bad": RuntimeError("damaged")}).get()
    assert (worth.total_thb, worth.unreadable, worth.is_complete) == (10, ["BAD"], False)
