"""The value card says why a stock has no target, instead of leaving the place empty."""
import pytest

from core.equity_analytics.no_value import value_card_note
from schemas.micro_quant_schemas import DCFResult, DCFScenario, ReverseDCFResult

DCF = DCFResult(scenarios={"base": DCFScenario(target_price=50.0, upside_pct=5.0)})


@pytest.mark.parametrize("reverse, dcf, note", [
    (ReverseDCFResult(target_price_12m=10.0), None, None),
    (ReverseDCFResult(status="unavailable", exclusion_reason="th_dcf_disabled"), None, "ระบบยังไม่ประเมินมูลค่าหุ้นไทยจากกระแสเงินสด"),
    (ReverseDCFResult(status="unavailable", is_actionable=False, actionability_reason="จำนวนหุ้นไม่ตรงกัน"), None, "จำนวนหุ้นไม่ตรงกัน"),
    (ReverseDCFResult(status="unavailable", exclusion_reason="missing_or_non_positive_ebit_margin"), DCF,
     "ไม่มีกำไรจากการดำเนินงานให้ใช้ประเมินมูลค่า ดูมูลค่าจาก DCF Scenarios ด้านล่างแทน"),
    (ReverseDCFResult(status="not_applicable", alternative_valuation_model="justified_pbv", alternative_intrinsic_value=20.0), None,
     "กลุ่มธุรกิจนี้ไม่ประเมินจากกระแสเงินสด ใช้มูลค่าจากทุนต่อหุ้น (Justified P/BV) แทน"),
    (ReverseDCFResult(status="not_applicable"), None, "กลุ่มธุรกิจนี้ไม่ประเมินจากกระแสเงินสด และข้อมูลไม่พอสำหรับวิธีที่ใช้แทน"),
    (ReverseDCFResult(status="not_applicable", alternative_withheld_reason="กำไรต่อทุนสูงมาก"), None, "กำไรต่อทุนสูงมาก"),
    (None, None, "ข้อมูลไม่พอสำหรับประเมินมูลค่า"),
])
def test_the_note_names_the_reason_and_the_value_to_read_instead(reverse, dcf, note):
    assert value_card_note(reverse, dcf) == note
