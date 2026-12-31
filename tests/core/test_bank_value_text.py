"""The value of a made-up bank in words."""
from core.equity_analytics.bank_value_text import VALUES_DISAGREE, bank_value_lines
from schemas.micro_quant_schemas import BankValueBasis

BASIS = BankValueBasis(
    country="สมมติ", country_risk_premium_pct=3.0, risk_free_rate_pct=4.0, equity_risk_premium_pct=5.0, beta=1.2,
    cost_of_equity_pct=13.0, book_value_per_share=1250.0, reported_roe_pct=14.0, used_roe_pct=11.5, average_roe_pct=9.0,
    value_low=1000.0, value_high=1200.5, value_on_average_roe=800.0, values_disagree=True,
)


def test_every_part_of_the_cost_is_named():
    assert bank_value_lines(BASIS.model_dump(), "$") == [
        "ช่วงมูลค่าเมื่อต้นทุนเงินทุนต่างไป ±1 จุด: $1,000.00 – $1,200.50",
        "มูลค่าถ้าใช้กำไรเฉลี่ย 3 ปี (ROE ตามงบ 9.0%): $800.00",
        VALUES_DISAGREE,
        "ต้นทุนเงินทุน 13.0% = พันธบัตรรัฐบาล 10 ปี 4.00% + beta 1.20 × 5.00% + ความเสี่ยงประเทศ (สมมติ) 3.00%",
        "ROE ของผู้ถือหุ้นสามัญตามงบ 14.0% ใช้คำนวณ 11.5% หลังตัดเงินเฟ้อส่วนที่สูงกว่าสหรัฐฯ",
        "ทุนต่อหุ้น $1,250.00",
    ]


def test_a_bank_without_a_value_still_shows_what_was_compared():
    withheld = BASIS.model_copy(update={
        "value_low": None, "value_high": None, "value_on_average_roe": None, "values_disagree": False, "used_roe_pct": 14.0,
    })
    lines = bank_value_lines(withheld.model_dump())
    assert len(lines) == 3 and lines[0].startswith("ต้นทุนเงินทุน 13.0%") and lines[1] == "ROE ที่ใช้คำนวณ 14.0%"


def test_a_country_without_extra_risk_is_not_named():
    lines = bank_value_lines(BASIS.model_copy(update={"country_risk_premium_pct": 0.0, "cost_of_equity_pct": 10.0}).model_dump(), "$")
    assert "ต้นทุนเงินทุน 10.0% = พันธบัตรรัฐบาล 10 ปี 4.00% + beta 1.20 × 5.00%" in lines


def test_other_companies_have_no_such_lines():
    assert bank_value_lines(None) == bank_value_lines({}) == []
    assert bank_value_lines(BASIS.model_copy(update={"cost_of_equity_pct": None}).model_dump()) == []
