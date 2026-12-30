"""Everything owned, added up over all portfolios. All data is made up."""
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import pytest

from api.db.adapters import SqliteNetWorthItemsAdapter
from application.net_worth.ports import GoldPriceUnavailableError
from application.net_worth.service import ItemNotFoundError, NetWorthService
from core.portfolio.net_worth import (
    DatedAmount,
    NetWorthItem,
    OwnedAsset,
    OwnedPortfolio,
    access_of,
    add_up,
    is_out_of_date,
)
from tools.portfolio.domain.models import Holding, PortfolioState, PvdHoldingValuation

TODAY = date(2026, 12, 28)


def asset(symbol="AAA", kind="Stock", value="100", currency="THB", day=TODAY, has_price=True):
    return OwnedAsset(symbol, kind, Decimal(value), currency, day, has_price)


@pytest.mark.parametrize("kind, access", [
    ("Cash", "now"), ("Stock", "days"), ("Fund", "days"), ("Gold", "days"),
    ("PVD", "tied"), ("Coop", "tied"), ("Fund-RMF", "tied"), ("ThaiESG", "tied"),
    ("bank", "now"), ("deposit", "tied"), ("home", "tied"), ("car", "tied"), ("other_asset", "tied"),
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
    assert worth.assets_thb == Decimal("400.00") == sum(p.value_thb for p in worth.portfolios)
    assert worth.assets_thb == sum(g.value_thb for g in worth.access) == sum(t.value_thb for g in worth.access for t in g.types)
    big, small = worth.portfolios
    assert (big.portfolio_id, big.share_pct, small.share_pct) == ("big", Decimal("75.0"), Decimal("25.0"))
    # The day the cooperative shares were bought says nothing about how old the figure is
    assert (big.oldest_day, big.newest_day, small.oldest_day) == (date(2026, 12, 24), TODAY, None)
    assert worth.is_complete


def test_nothing_owned_is_zero_and_not_an_error():
    worth = add_up([], TODAY)
    assert (worth.assets_thb, worth.is_complete, [g.share_pct for g in worth.access]) == (0, True, [0, 0, 0])


NO_GOLD = SimpleNamespace(ornament_buy_thb=None)


def _service(states, items=None, history=None, trades=None, gold=NO_GOLD, today=lambda: TODAY):
    def read(refresh_prices, portfolio_id):
        assert refresh_prices is False
        if isinstance(states[portfolio_id], Exception):
            raise states[portfolio_id]
        return states[portfolio_id]

    metas = [SimpleNamespace(id=pid, name=pid.upper()) for pid in states]
    portfolios = SimpleNamespace(
        list_portfolios=lambda: metas,
        get_structured_portfolio_state=read,
        get_structured_performance_history=lambda portfolio_id: (history or {}).get(portfolio_id, []),
        get_structured_trades_log=lambda portfolio_id: (trades or {}).get(portfolio_id, []),
    )
    return NetWorthService(portfolios, items or SimpleNamespace(items=list, gold_prices=list), gold, today)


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
    }).get().worth
    pvd, main = worth.portfolios
    assert (pvd.value_thb, pvd.oldest_day, pvd.from_statement, pvd.out_of_date) == (300, date(2026, 6, 30), True, [])
    assert (main.value_thb, main.out_of_date, main.without_price) == (50, ["AAA"], ["NEW"])
    assert not worth.is_complete


def test_a_portfolio_that_cannot_be_read_is_named_and_the_rest_still_adds_up():
    worth = _service({"ok": _state(Holding(symbol="CASH_THB", asset_type="Cash", units=10, market_value_thb=10)),
                      "bad": RuntimeError("damaged")}).get().worth
    assert (worth.assets_thb, worth.unreadable, worth.is_complete) == (10, ["BAD"], False)


def _item(kind, category, *amounts, closed_on=None, name=None):
    dated = tuple(DatedAmount(day, Decimal(amount)) for day, amount in amounts)
    return NetWorthItem(category, kind, name or category, category, dated, closed_on)


def test_debts_come_off_and_closed_items_do_not_count():
    worth = add_up([OwnedPortfolio("p", "P", [asset(value="300")])], TODAY, items=[
        _item("asset", "bank", (date(2026, 1, 1), "999"), (date(2026, 12, 1), "100")),
        _item("debt", "home_loan", (date(2026, 9, 27), "1000")),
        _item("asset", "car", (date(2026, 1, 1), "500"), closed_on=date(2026, 6, 1)),
    ])
    assert (worth.assets_thb, worth.debts_thb, worth.net_thb) == (400, 1000, -600)
    now, days, tied = worth.access
    assert (now.value_thb, now.types[0].asset_type, days.share_pct, tied.value_thb) == (100, "bank", Decimal("75.0"), 0)
    # Three months after its day an open amount wants a new look; a closed one never does
    assert [(line.item.category, line.out_of_date) for line in worth.items] == [
        ("home_loan", False), ("car", False), ("bank", False),
    ]
    older = add_up([], TODAY, items=[_item("debt", "card", (date(2026, 9, 26), "1"))])
    assert older.items[0].out_of_date


@pytest.fixture
def desk(tmp_path):
    return _service({}, SqliteNetWorthItemsAdapter(db_path=str(tmp_path / "state.sqlite")))


def _only(report):
    (line,) = report.worth.items
    return line.item


def test_an_item_keeps_the_amount_of_every_day(desk):
    item_id = _only(desk.add_item("asset", "  Demo   bank ", "bank", Decimal("100.005"), date(2026, 11, 1))).item_id
    desk.set_amount(item_id, TODAY, Decimal("250"))
    desk.set_amount(item_id, date(2026, 10, 1), Decimal("80"))  # an older one, entered late
    report = desk.set_amount(item_id, TODAY, Decimal("240.50"))  # corrects the same day
    assert _only(report).name == "Demo bank"
    assert [(a.day.month, str(a.amount_thb)) for a in _only(report).amounts] == [(10, "80.00"), (11, "100.01"), (12, "240.50")]
    assert report.worth.net_thb == Decimal("240.50")

    report = desk.remove_amount(item_id, TODAY)
    assert report.worth.net_thb == Decimal("100.01")
    desk.remove_amount(item_id, date(2026, 10, 1))
    with pytest.raises(ValueError, match="เหลือยอดเดียว"):
        desk.remove_amount(item_id, date(2026, 11, 1))
    with pytest.raises(ItemNotFoundError):
        desk.remove_amount(item_id, date(2026, 10, 1))


def test_an_item_is_closed_opened_again_and_deleted(desk):
    item_id = _only(desk.add_item("debt", "Demo loan", "car_loan", Decimal("500"), date(2026, 12, 1))).item_id
    with pytest.raises(ValueError, match="ไม่ก่อน"):
        desk.set_closed(item_id, date(2026, 11, 30))
    assert desk.set_closed(item_id, date(2026, 12, 20)).worth.debts_thb == 0
    with pytest.raises(ValueError, match="ปิดแล้ว"):
        desk.set_amount(item_id, TODAY, Decimal("1"))
    # Its name is free for another while it is closed, so opening it again has to wait
    other = desk.add_item("debt", "demo LOAN", "card", Decimal("9"), TODAY)
    with pytest.raises(ValueError, match="อยู่แล้ว"):
        desk.set_closed(item_id, None)
    desk.delete_item(next(line.item.item_id for line in other.worth.items if line.item.category == "card"))
    assert desk.set_closed(item_id, None).worth.debts_thb == 500
    assert _only(desk.describe_item(item_id, "Demo loan", "other_debt")).category == "other_debt"
    assert desk.delete_item(item_id).worth.items == []


@pytest.mark.parametrize("change", [
    {"name": " "}, {"name": "x" * 81}, {"name": "TAKEN"}, {"amount_thb": Decimal("-1")}, {"amount_thb": Decimal("NaN")},
    {"day": date(2026, 12, 29)}, {"category": "card"}, {"category": "yacht"},
])
def test_what_cannot_be_right_is_refused_and_nothing_is_saved(desk, change):
    desk.add_item("asset", "Taken", "bank", Decimal("1"), TODAY)
    entry = {"kind": "asset", "name": "New", "category": "bank", "amount_thb": Decimal("5"), "day": TODAY, **change}
    with pytest.raises(ValueError):
        desk.add_item(**entry)
    assert _only(desk.get()).name == "Taken"


def test_an_unknown_item_is_not_found(desk):
    for change in (lambda: desk.set_amount("x", TODAY, Decimal("1")), lambda: desk.describe_item("x", "A", "bank"),
                   lambda: desk.set_closed("x", None), lambda: desk.delete_item("x")):
        with pytest.raises(ItemNotFoundError):
            change()


class GoldDesk:
    """A desk whose day and gold price can be moved; a price of None means the source does not answer."""

    def __init__(self, path):
        self.day, self.price, self.asked = TODAY, "50000", 0
        self.desk = _service({}, SqliteNetWorthItemsAdapter(db_path=path), gold=self, today=lambda: self.day)

    def ornament_buy_thb(self):
        self.asked += 1
        if self.price is None:
            raise GoldPriceUnavailableError("down")
        return Decimal(self.price)

    def on(self, day, price):
        self.day, self.price = day, price
        self.desk.record_gold_price()
        return self.desk.get()


@pytest.fixture
def gold(tmp_path):
    return GoldDesk(str(tmp_path / "state.sqlite"))


def test_gold_is_worth_its_weight_at_the_latest_price(gold):
    report = gold.desk.add_gold("Demo ring", Decimal("0.25"))
    assert (report.worth.net_thb, report.gold_price.buy_thb) == (Decimal("12500.00"), 50000)
    assert [g.value_thb for g in report.worth.access] == [0, 12500, 0]

    report = gold.on(date(2026, 12, 31), "52000.40")
    assert _only(report).latest == DatedAmount(date(2026, 12, 31), Decimal("13000.10"), Decimal("0.25"))
    # A later price of the same day replaces the earlier one
    assert gold.on(date(2026, 12, 31), "52400").worth.net_thb == 13100
    # The end of December keeps its own price and weight
    gold.on(date(2027, 1, 5), "60000")
    report = gold.desk.set_gold(_only(report).item_id, Decimal("1"))
    assert [(p.day, p.net_thb) for p in report.history.points][-1] == (date(2027, 1, 5), 60000)
    assert report.history.points == report.history.points[-1:]  # no portfolio was recorded before today
    held = _only(report)
    assert [(a.day, a.amount_thb) for a in held.worth_by_day] == [(TODAY, 12500), (date(2026, 12, 31), 13100), (date(2027, 1, 5), 60000)]
    assert [a.gold_baht for a in held.amounts] == [Decimal("0.2500"), Decimal("1.0000")]


def test_gold_is_worth_the_last_price_while_the_source_is_down(gold):
    gold.price = None
    with pytest.raises(GoldPriceUnavailableError):
        gold.desk.add_gold("Demo ring", Decimal("1"))
    assert gold.desk.get().worth.items == []

    gold.price = "50000"
    gold.desk.add_gold("Demo ring", Decimal("1"))
    gold.day, gold.price = date(2026, 12, 30), None
    assert gold.desk.add_gold("Demo chain", Decimal("2")).worth.net_thb == 150000
    gold.day = date(2027, 1, 1)
    assert [line.out_of_date for line in gold.desk.get().worth.items] == [False, True]
    with pytest.raises(GoldPriceUnavailableError):
        gold.desk.add_gold("Demo coin", Decimal("1"))


def test_gold_sold_stops_following_the_price(gold):
    item_id = _only(gold.desk.add_gold("Demo ring", Decimal("1"))).item_id
    gold.on(date(2026, 12, 30), "51000")
    assert gold.desk.set_closed(item_id, date(2026, 12, 30)).worth.net_thb == 0
    asked = gold.asked
    report = gold.on(date(2026, 12, 31), "90000")
    assert gold.asked == asked  # nobody needs the price without gold
    assert _only(report).latest.amount_thb == 50000
    assert gold.desk.set_closed(item_id, None).worth.net_thb == 90000
    gold.desk.set_closed(item_id, gold.day)
    gold.price = None
    assert gold.desk.set_closed(item_id, None).worth.net_thb == 90000


def test_the_price_is_not_asked_for_without_gold(desk):
    desk.add_item("asset", "Demo bank", "bank", Decimal("1"), TODAY)
    desk.record_gold_price()  # NO_GOLD cannot be called
    assert desk.get().gold_price is None


def test_gold_takes_a_weight_and_nothing_else_does(gold):
    desk = gold.desk
    ring = _only(desk.add_gold("Demo ring", Decimal("1"))).item_id
    bank = desk.add_item("asset", "Demo bank", "bank", Decimal("5"), TODAY)
    bank_id = next(line.item.item_id for line in bank.worth.items if line.item.category == "bank")
    for wrong in (
        lambda: desk.add_item("asset", "New", "gold_ornament", Decimal("1"), TODAY),
        lambda: desk.set_amount(ring, TODAY, Decimal("1")),
        lambda: desk.set_gold(bank_id, Decimal("1")),
        lambda: desk.describe_item(bank_id, "Demo bank", "gold_ornament"),
        lambda: desk.describe_item(ring, "Demo ring", "bank"),
        lambda: desk.add_gold("demo RING", Decimal("1")),
        *(lambda weight=weight: desk.add_gold("New", Decimal(weight)) for weight in ("0", "-1", "NaN", "0.00001", "100000")),
    ):
        with pytest.raises(ValueError):
            wrong()
    assert desk.get().worth.net_thb == 50005
    assert desk.describe_item(ring, "Demo band", "gold_ornament").worth.net_thb == 50005
