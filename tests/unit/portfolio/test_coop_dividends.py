"""The yearly dividend of cooperative shares: its estimate, its wait for the money, and its corrections. Made-up data."""
from __future__ import annotations

from datetime import date
from decimal import Decimal as D

import pytest

from core.portfolio.coop_dividend import check_year, estimate_dividend, full_month_units, month_end_after, pays_for
from tests.unit.portfolio.test_coop_shares import COOP, Desk, TODAY
from tools.portfolio.domain.calculations import resolve_dividend_withholding_rate
from tools.portfolio.services.performance_service import build_accrued_dividend_context

YEAR = date(2025, 12, 31)
# An accounting year that has ended, whose dividend may still be waited for
LAST = month_end_after(TODAY, -1)
PAYS = month_end_after(TODAY, 1)
FIRST_DAY = month_end_after(LAST, -12).isoformat()  # the day before that year began


@pytest.fixture
def desk(tmp_path, monkeypatch):
    return Desk(tmp_path, monkeypatch)


def rate(desk, percent=5, year_end=LAST, pays=PAYS):
    desk.cash_flows.set_coop_dividend_year(COOP, year_end.isoformat(), percent, pays.isoformat())


def rounds(desk):
    state = desk.repo.load_state("default")
    held = [r for h in state.holdings for r in h.dividend_rounds]
    return {r.coop_year.year_end: r for r in [*held, *state.closed_dividend_rounds] if r.coop_year}


def waiting(desk, year_end=LAST):
    rnd = rounds(desk)[year_end.isoformat()]
    return rnd.status, rnd.net_thb


# --- the formula, against figures worked out by hand --------------------------------------------


def amount(moves, percent="5", opening="0"):
    return estimate_dividend(full_month_units(YEAR, D(opening), moves), D("10"), D(percent))


def test_a_whole_year_and_a_purchase_halfway():
    whole = (date(2024, 3, 9), D(10000))
    assert amount([whole]) == D("5000.00")
    assert amount([whole, (date(2025, 6, 30), D(1200))]) == D("5300.00")


def test_the_first_day_counts_for_the_month_and_the_second_does_not():
    assert amount([(date(2025, 1, 1), D(1200))]) == D("600.00")
    assert amount([(date(2025, 1, 2), D(1200))]) == D("550.00")


def test_a_withdrawal_takes_its_own_month_away():
    assert amount([(date(2025, 6, 15), D(-1200))], opening="1200") == D("250.00")
    assert amount([(date(2025, 3, 10), D(-600)), (date(2025, 3, 20), D(600))], opening="1200") == D("575.00")
    # Moves on one day are taken together
    assert amount([(date(2025, 3, 10), D(-600)), (date(2025, 3, 10), D(600))], opening="1200") == D("600.00")


def test_it_is_rounded_once():
    # 7 x 10 x 1% / 12 = 0.0583 a month; rounded each month it would be 0.72
    assert amount([(date(2024, 1, 1), D(7))], percent="1") == D("0.70")


def test_accounting_years_that_end_in_other_months():
    year_end = date(2026, 2, 28)
    assert [month_end_after(year_end, m) for m in (-12, -2, 12, 24)] == [
        date(2025, 2, 28), date(2025, 12, 31), date(2027, 2, 28), date(2028, 2, 29),
    ]
    assert full_month_units(year_end, D(0), [(date(2025, 3, 1), D(5))]) == [D(5)] * 12
    assert [pays_for(year_end, d) for d in (year_end, date(2026, 3, 1), date(2027, 2, 28), date(2027, 3, 1))] == [
        False, True, True, False,
    ]


@pytest.mark.parametrize(("year_end", "percent", "pays", "problem"), [
    (date(2026, 12, 30), "5", date(2027, 2, 1), "วันสุดท้ายของเดือน"),
    (date(2029, 12, 31), "5", date(2030, 2, 1), "ปีบัญชีปัจจุบัน"),
    (date(2026, 12, 31), "0", date(2027, 2, 1), "มากกว่า 0"),
    (date(2026, 12, 31), "NaN", date(2027, 2, 1), "มากกว่า 0"),
    (date(2026, 12, 31), "5", date(2026, 12, 31), "วันจ่ายต้องอยู่ระหว่าง"),
    (date(2025, 12, 31), "5", date(2026, 2, 1), "บันทึกยอดจริง"),
])
def test_years_that_cannot_be_estimated(year_end, percent, pays, problem):
    with pytest.raises(ValueError, match=problem):
        check_year(year_end, D(percent), pays, date(2026, 12, 27), date(2027, 1, 5))


def test_a_cooperative_takes_no_tax_unless_told_to():
    assert [resolve_dividend_withholding_rate(own, "THB", kind) for own, kind in ((None, "Coop"), (0.1, "Coop"), (None, "Stock"))] == [
        D("0"), D("0.1"), D("0.10"),
    ]


# --- waiting -------------------------------------------------------------------------------------


def test_the_estimate_follows_every_change_of_the_trades(desk):
    first = desk.trade(units=1200, date=FIRST_DAY)
    rate(desk)
    assert waiting(desk) == ("upcoming", 600)
    assert (desk.held().upcoming_dividend_thb, desk.held().accumulated_dividend_thb or 0) == (600, 0)
    halfway = month_end_after(LAST, -6).isoformat()
    more = desk.trade(units=1200, date=halfway)
    assert waiting(desk) == ("upcoming", 900)
    desk.ledger.edit_transaction(more["Transaction_ID"], units=600)
    assert waiting(desk) == ("upcoming", 750)
    desk.ledger.void_transaction(more["Transaction_ID"])
    assert waiting(desk) == ("upcoming", 600)
    rate(desk, percent=4)
    assert waiting(desk) == ("upcoming", 480)
    desk.trading.structured_edit_holding(COOP, dividend_withholding_rate=0.1)
    assert waiting(desk) == ("upcoming", 432)
    assert first["Transaction_ID"] and desk.cash == 38000


def test_two_years_wait_side_by_side(desk):
    desk.trade(units=1200, date=FIRST_DAY)
    this_year = month_end_after(LAST, 12)
    rate(desk)
    rate(desk, percent=10, year_end=this_year, pays=month_end_after(this_year, 1))
    assert (waiting(desk), waiting(desk, this_year)) == (("upcoming", 600), ("upcoming", 1200))
    desk.trade(units=1200)  # today: counts for this year only
    assert waiting(desk) == ("upcoming", 600)
    assert waiting(desk, this_year)[1] > 1200
    with pytest.raises(ValueError, match="ปีบัญชีทับกับ"):
        rate(desk, year_end=month_end_after(LAST, 3), pays=month_end_after(LAST, 5))
    desk.cash_flows.remove_coop_dividend_year(COOP, this_year.isoformat())
    assert list(rounds(desk)) == [LAST.isoformat()]


def test_only_cooperative_shares_have_such_years(desk):
    desk.trade(symbol="AAA", asset_type="Stock")
    with pytest.raises(ValueError, match="ไม่พบหุ้นสหกรณ์"):
        desk.cash_flows.set_coop_dividend_year("AAA", LAST.isoformat(), 5, PAYS.isoformat())
    desk.trade(units=1200, date=FIRST_DAY)
    rate(desk)
    desk.trading.structured_edit_holding(COOP, asset_type="Bond")
    assert rounds(desk) == {} and desk.held().upcoming_dividend_thb == 0


def test_an_estimate_is_not_money_owed(desk):
    desk.trade(units=1200, date=FIRST_DAY)
    rate(desk)
    state = desk.repo.load_state("default")
    assert (state.summary.passive_income_ytd, state.summary.total_accumulated_dividend) == (0, 0)
    assert state.summary.total_value_thb == 50000
    owed = build_accrued_dividend_context(state, desk.rows(), TODAY.isoformat(), D("1"))
    assert owed["accrued_receivable_thb"] == 0
    # A declared dividend of a share in the same place would be
    (rnd,) = desk.held().dividend_rounds
    state.holdings[-1].dividend_rounds = [rnd.model_copy(update={"coop_year": None})]
    assert build_accrued_dividend_context(state, desk.rows(), TODAY.isoformat(), D("1"))["accrued_receivable_thb"] > 0


# --- the money comes in --------------------------------------------------------------------------


def due(desk, monkeypatch, day):
    """Move the services' clock to ``day``."""
    from tools.portfolio.services import cash_flow_service

    monkeypatch.setattr(cash_flow_service, "_now_iso", lambda: f"{day}T12:00:00")


def test_confirming_adds_the_real_amount_and_later_changes_leave_it(desk, monkeypatch):
    desk.trade(units=1200, date=FIRST_DAY)
    rate(desk)
    with pytest.raises(ValueError, match="ยังไม่ถึงวันจ่าย"):
        desk.cash_flows.confirm_dividend(COOP, LAST.isoformat())
    due(desk, monkeypatch, PAYS)
    state = desk.cash_flows.confirm_dividend(COOP, LAST.isoformat(), amount=612.5)
    assert (waiting(desk), desk.cash) == (("received", 612.5), 38612.5)
    desk.trade(units=100, date=month_end_after(LAST, -8).isoformat())
    assert waiting(desk) == ("received", 612.5)
    with pytest.raises(ValueError, match="รับแล้ว"):
        rate(desk, percent=9)
    with pytest.raises(ValueError, match="รับแล้ว"):
        desk.cash_flows.remove_coop_dividend_year(COOP, LAST.isoformat())
    # Taken back, it waits again at the estimate of the shares as they are now
    desk.cash_flows.delete_income(state.income_records[-1].income_id)
    assert waiting(desk) == ("upcoming", 633.33)


def test_a_dividend_recorded_by_hand_settles_the_year_even_months_late(desk, monkeypatch):
    desk.trade(units=1200, date=FIRST_DAY)
    rate(desk)
    late = month_end_after(PAYS, 3)
    due(desk, monkeypatch, late)
    state = desk.cash_flows.structured_record_income("Dividend", 590, COOP, date=late.isoformat())
    assert len(state.holdings[-1].dividend_rounds) == 1
    assert (waiting(desk), desk.cash, desk.held().accumulated_dividend_thb) == (("received", 590), 38590, 590)
    assert rounds(desk)[LAST.isoformat()].pay_date == late.isoformat()
    income = state.income_records[-1].income_id
    desk.cash_flows.edit_income(income, amount_thb=595)
    assert (waiting(desk), desk.cash, desk.held().accumulated_dividend_thb) == (("received", 595), 38595, 595)
    desk.cash_flows.delete_income(income)
    assert (waiting(desk), desk.cash, desk.held().accumulated_dividend_thb) == (("upcoming", 600), 38000, 0)
    assert rounds(desk)[LAST.isoformat()].pay_date == PAYS.isoformat()


def test_a_rate_entered_after_the_dividend_was_recorded_does_not_count_it_twice(desk, monkeypatch):
    desk.trade(units=1200, date=FIRST_DAY)
    due(desk, monkeypatch, PAYS)
    state = desk.cash_flows.structured_record_income("Dividend", 590, COOP, date=PAYS.isoformat())
    rate(desk)
    assert waiting(desk) == ("received", 590)
    assert len(desk.held().dividend_rounds) == 1 and desk.held().accumulated_dividend_thb == 590
    desk.cash_flows.delete_income(state.income_records[-1].income_id)
    assert waiting(desk) == ("upcoming", 600)


def test_shares_withdrawn_before_the_dividend_still_wait_for_it(desk, monkeypatch):
    desk.trade(units=1200, date=FIRST_DAY)
    desk.trading.structured_edit_holding(COOP, dividend_withholding_rate=0.1)
    rate(desk)
    desk.trade("sell", units=1200)
    assert desk.held() is None and waiting(desk) == ("upcoming", 540)
    state = desk.repo.load_state("default")
    assert desk.cash_flows._sold_security_markets(state, desk.rows()) == {}
    due(desk, monkeypatch, PAYS)
    desk.cash_flows.structured_record_income("Dividend", 545, COOP, date=PAYS.isoformat())
    assert (waiting(desk), desk.cash) == (("received", 545), 50545)


def test_a_portfolio_without_cooperative_shares_saves_as_before(desk):
    desk.trade(symbol="AAA", asset_type="Stock")
    state = desk.cash_flows.structured_record_income("Dividend", 50, "AAA")
    (rnd,) = state.holdings[-1].dividend_rounds
    assert (rnd.coop_year, rnd.status, rnd.net_thb, rnd.pay_date) == (None, "received", 50, rnd.ex_date)
