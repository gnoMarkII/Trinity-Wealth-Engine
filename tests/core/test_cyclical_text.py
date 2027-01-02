import pytest

from core.equity_analytics.cyclical_text import cyclical_text

FACTS = {
    "profit_now": "above_usual", "times_margin_fell_hard": 4, "pe_now": 6.1, "pe_if_profit_were_average": 27.1, "pe_if_margin_were_usual": 19.1,
    "price_to_book_now": 4.23, "price_to_book_usual": 1.84,
}


def test_everything_that_is_known_is_said():
    assert cyclical_text(FACTS) == (
        "หุ้นวัฏจักร อัตรากำไรเคยลดแรงมาแล้ว 4 ครั้ง | กำไรตอนนี้สูงกว่าปกติ P/E ตอนนี้จึงอาจดูถูกเกินจริง | "
        "ถ้ากำไรอยู่ในระดับปกติ P/E จะเป็น 19.1–27.1 เท่า | P/B 4.23 เท่า เทียบกับค่ากลางของหุ้นเอง 1.84 เท่า"
    )


@pytest.mark.parametrize("profit, said", [("loss", "ขาดทุน"), ("below_usual", "แพงเกินจริง"), ("near_usual", "ใกล้ระดับปกติ"), (None, "ลดแรง")])
def test_what_is_not_known_is_left_out(profit, said):
    text = cyclical_text({"profit_now": profit, "times_margin_fell_hard": 2})
    assert said in text and "เท่า" not in text and "None" not in text
