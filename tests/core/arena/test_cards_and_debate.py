from dataclasses import replace
from decimal import Decimal as D

import pytest

from core.arena.debate import Draft, overlap, stocks_to_debate
from core.arena.models import Pick
from core.arena.stock_card import CARD_VALUES, NO_DATA, NOT_USED, Research, make_card, wrong_citations, wrong_moat, wrong_numbers


def book(**weights):
    return [Pick(s, D(str(w))) for s, w in weights.items()]


def test_card_says_why_a_value_is_missing():
    found = Research({"roic_pct": D(9), "beta": D("1.2345")}, frozenset({"roic_pct"}))
    card = make_card("T1", "Test", "Banks", {"pe": D("10.006")}, [], found)
    assert list(card.values) == list(CARD_VALUES)
    assert (card.values["pe"], card.values["beta"]) == (D("10.01"), D("1.23"))
    assert (card.values["roic_pct"], card.values["fcf_yield_pct"]) == (NOT_USED, NO_DATA)
    assert "roic_pct" not in card.numbers()
    assert card.numbers()["warnings"] == len(card.warnings)


def test_card_warns_about_values_it_does_not_show():
    found = Research({"accruals_ratio": D("0.2"), "short_interest_pct": D(30), "fcf_margin_pct": D(5)}, warnings=["x"])
    card = make_card("T1", "Test", "Tech", {}, ["from the list"], found)
    assert "accruals_ratio" not in card.values
    assert len(card.warnings) == 4


@pytest.mark.parametrize("statements, is_lender, warned", [({}, False, True), ({"revenue_usd_m_2025": D(9)}, False, False), ({}, True, False)])
def test_a_fair_value_without_accounts_comes_with_a_warning(statements, is_lender, warned):
    found = Research({"fair_value_upside_pct": D(12)}, not_used=frozenset({"roic_pct"} if is_lender else ()), topics={"statements": statements})
    assert ("อ่านงบย้อนหลังไม่ได้ มูลค่าที่ประเมินและเงินสดอิสระจึงเป็นค่าคร่าวๆ" in make_card("T01", "Test", "Tech", {}, [], found).warnings) is warned


def test_a_fair_value_far_from_the_price_comes_with_a_warning():
    def warned(upside):
        return len(make_card("T1", "Test", "Tech", {}, [], Research({"fair_value_upside_pct": D(upside)}, topics={"statements": {"revenue_usd_m_2025": D(9)}})).warnings)

    assert [warned(u) for u in (-100, -70, 20, 100, 1318)] == [1, 0, 0, 0, 1]


@pytest.mark.parametrize("model, analysts, warned", [
    (21, -1, "ถูก"), (20, -1, None), (21, 0, None), (-21, 21, "แพง"), (-21, 20, None), (-20, 21, None),
    (-30, -10, None), (40, 30, None), (None, -30, None), (40, None, None),
])
def test_a_model_against_the_analysts_comes_with_a_warning(model, analysts, warned):
    values = {"fair_value_upside_pct": model, "analyst_upside_pct": analysts}
    found = Research({k: None if v is None else D(v) for k, v in values.items()}, topics={"statements": {"revenue_usd_m_2025": D(9)}})
    warnings = make_card("T1", "Test", "Tech", {}, [], found).warnings
    assert [f"หุ้น{warned}" in w for w in warnings] == ([True] if warned else [])


def test_warnings_leave_out_values_that_mean_nothing_for_a_bank():
    found = Research({"fcf_margin_pct": D(-5)}, frozenset({"fcf_margin_pct"}))
    assert make_card("B", "Bank", "Banks", {}, [], found).warnings == ()


def test_impossible_ratios_count_as_missing():
    card = make_card("T1", "Test", "Tech", {}, [], Research({"interest_coverage": D(1979161572), "pe": D("NaN")}))
    assert (card.values["interest_coverage"], card.values["pe"]) == (NO_DATA, NO_DATA)


def test_stock_without_deep_data_is_shown_as_such():
    card = make_card("T1", "Test", "Tech", {"pe": D(10)}, [], None)
    assert card.values["pe"] == 10 and "Screener" in card.warnings[0]


def test_cited_values_must_be_real():
    known = {"pe": D("10.01"), "beta": D("1.2")}
    assert wrong_citations([("pe", D("10.01")), ("beta", D("1.20"))], known, 2) == []
    assert "not 11" in wrong_citations([("pe", D(11)), ("beta", D("1.2"))], known, 2)[0]
    assert "roe has no number" in wrong_citations([("roe", D(1)), ("pe", D("10.01"))], known, 2)[0]
    opened = {"valuation.base_target_usd": D(50), "pe": D(9)}
    assert wrong_citations([("base_target_usd", D(50)), ("valuation.pe", D(9))], opened, 2) == []
    assert wrong_citations([("T1.valuation.base_target_usd", D(50)), ("table.pe", D(9))], opened, 2) == []
    assert len(wrong_citations([("base_target_usd", D(51)), ("pe", D(9))], opened, 1)) == 1
    assert "at least 2" in wrong_citations([("pe", D(9)), ("valuation.pe", D(9))], opened, 2)[0]
    assert "at least 2" in wrong_citations([("pe", D("10.01")), ("pe", D("10.01"))], known, 2)[0]


def test_debate_takes_favourites_once_then_the_widest_disagreements():
    drafts = {
        "a": Draft(book(X=0.05, P=0.10, Q=0.08), "X"),
        "b": Draft(book(X=0.05, R=0.02), "X", frozenset({"P", "Q"})),
        "c": Draft(book(Y=0.05), "Y", frozenset({"Q"})),
    }
    assert stocks_to_debate(drafts, 6) == ["X", "Y", "Q", "P"]  # Q: 0.08 x 2 against, P: 0.10 x 1; nobody minds R
    assert stocks_to_debate(drafts, 3) == ["X", "Y", "Q"]


def test_overlap_is_the_shared_weight_of_every_pair():
    assert overlap([book(A=0.5, B=0.5), book(A=0.2, C=0.8)]) == 20
    assert overlap([book(A=1), book(A=1), book(B=1)]) == D(100) / 3
    assert overlap([book(A=1)]) is None


def test_numbers_in_a_sentence_must_be_values_of_the_stock():
    known = {"revenue_growth_pct": D("-7.25"), "pe": D("19.5"), "statements.revenue_usd_m_2026": D(12345)}
    fine = "รายได้ลดลง 7.25% หรือราว 7.3% ใน 12 เดือน P/E 19.5 เทียบ S&P 500 รายได้ปี 2026 คือ 12,345 ล้าน ราคาต่ำกว่าเฉลี่ย 200 วัน และขายอุปกรณ์ 5G"
    assert wrong_numbers(fine, known) == []
    assert wrong_numbers("รายได้โต 12% และ P/E 19.4", known) == [
        "12 in the text is not a value of this stock", "19.4 in the text is not a value of this stock",
    ]


def test_a_moat_is_judged_only_where_the_business_is_known():
    values = {"roe_5y_pct": D(20), "operating_margin_low_3y_pct": D(15)}
    cites = [("roe_5y_pct", D(20)), ("operating_margin_low_3y_pct", D(15))]
    card = make_card("T1", "Test", "Tech", {}, [], Research(values, business="Sells goods in 40 countries."))
    assert wrong_moat("wide", ["brand"], "ขายใน 40 ประเทศ และกำไรอย่างน้อย 15%", cites, card) == []
    assert wrong_moat("unclear", [], "", [], card) == []
    assert wrong_moat("none", [], "ใครก็ขายได้", [], card) == []
    assert wrong_moat("none", [], "ใครก็ขายได้", [("roe_5y_pct", D(99))], card)
    assert wrong_moat("narrow", [], "", cites[:1], card) == ["no moat_why", "moat_from must say where the moat comes from", "moat: quote at least 2 different values"]
    parts = replace(card, revenue_parts={"product_pct.Office 365": D("30.7")})
    assert wrong_moat("wide", ["switching"], "Office 365 ทำรายได้ 31%", [*cites, ("product_pct.Office 365", D("30.7"))], parts) == []
    unknown = make_card("T1", "Test", "Tech", {}, [], Research(values))
    assert wrong_moat("wide", ["brand"], "x", cites, unknown) and wrong_moat("unclear", [], "", [], unknown) == []


def test_a_sentence_may_repeat_a_warning_and_the_day_of_the_results():
    card = make_card("AAA", "Test A", "Energy", {"beta": D("1.1")}, ["ผู้บริหารขายหุ้นเกิน 20 ล้านดอลลาร์"], None, "2027-01-28")
    assert wrong_numbers("ขายเกิน 20 ล้าน และประกาศงบวันที่ 28 มกราคม 2027", card.numbers()) == []
    assert wrong_numbers("ขายเกิน 30 ล้าน", card.numbers()) == ["30 in the text is not a value of this stock"]
