"""Does the text an AI wrote about a stock agree with the figures it was given?

Only claims that can be compared are looked at: cash or debt, cheap or expensive, a figure next to
its own name, and any amount that appears nowhere in what the AI was sent. Whatever is worded as a
condition, a denial or another model's opinion is left alone: a wrong alarm costs a rewrite and may
hide a good text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Iterable, Iterator, Mapping, Optional

MISMATCH_CODE = "NARRATIVE_MISMATCH"

_NUMBER = r"[-−+]?\s?\$?\d[\d,]*(?:\.\d+)?"
_FIGURE = re.compile(rf"(?<![\w.,/$-]){_NUMBER}")
_ANY_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_SCALES = (
    (re.compile(r"\s*(?:ล้านล้าน|trillion|T\b)", re.I), 12),
    (re.compile(r"\s*แสนล้าน"), 11),
    (re.compile(r"\s*หมื่นล้าน"), 10),
    (re.compile(r"\s*(?:พันล้าน|billion|bn\b|B\b)", re.I), 9),
    (re.compile(r"\s*(?:ล้าน|million|mn\b|M\b)", re.I), 6),
)
_PER_SHARE = re.compile(r"\s*(?:ดอลลาร์|เหรียญ|บาท|USD|THB)")
_PERCENT = re.compile(r"\s*(?:%|เปอร์เซ็นต์)")
_TIMES = re.compile(r"\s*(?:เท่า|x\b)", re.I)
_OUT_OF_NINE = re.compile(r"\s*(?:/|จาก|out of)\s*9|(?![\d.,%]|\s*(?:%|ปี|ไตรมาส))")


@dataclass(frozen=True)
class _Label:
    name: str
    pattern: str
    keys: tuple[str, ...]
    unit: str  # "percent" | "money" | "times" | "nine"


_LABELS = (
    _Label("ROIC", r"ROIC", ("roic_pct",), "percent"),
    _Label("WACC", r"WACC", ("wacc_pct", "raw_wacc_pct", "effective_wacc_pct", "wacc_spread_pct"), "percent"),
    _Label("F-Score", r"F-?\s?Score", ("f_score",), "nine"),
    _Label("Interest Coverage", r"Interest Coverage(?: Ratio)?", ("interest_coverage", "interest_coverage_ratio"), "times"),
    _Label("Net Debt/EBITDA", r"Net Debt\s*(?:/|to)\s*EBITDA", ("net_debt_ebitda",), "times"),
    _Label(
        "ราคาปัจจุบัน",
        r"ราคา(?:ตลาด|หุ้น)*(?:ใน)?ปัจจุบัน",
        ("raw_analysis_price", "current_stock_price", "current_price", "analysis_price"),
        "money",
    ),
    _Label(
        "มูลค่าที่แท้จริง (Intrinsic Value)",
        r"(?:มูลค่าที่แท้จริง|มูลค่าที่เหมาะสม|มูลค่าพื้นฐาน)(?:\s*\(?Intrinsic Value)?|Intrinsic Value",
        ("intrinsic_value_today", "intrinsic_value_exit_multiple", "alternative_intrinsic_value", "target_price"),
        "money",
    ),
    _Label(
        "ราคาเป้าหมาย 12 เดือน",
        r"(?:ราคาเป้าหมาย|เป้าหมายราคา|Target Price)\s*12\s?(?:เดือน|M\b)",
        (
            "target_price_12m", "target_price_exit_multiple_12m", "alternative_target_price_12m",
            "mos_target_price_12m", "consensus_target_price",
        ),
        "money",
    ),
    _Label("Implied Growth", r"Implied Growth", ("market_implied_growth_pct",), "percent"),
)
# Words between a name and a number that say the number is not the value of that name.
_NOT_ITS_VALUE = re.compile(
    r"กว่า|เหนือ|เกิน|ใต้|ลด|เพิ่ม|ระหว่าง|หาก|ถ้า|เฉลี่ย|เปลี่ยน|ต่าง|ห่าง|ปี|เมื่อ|เทียบ|เกณฑ์|Spread|[A-Za-z]{4,}", re.I
)

_NET_CASH = re.compile(
    r"net[\s-]*cash(?!\s*(?:flow|provided|from|used|generated))|(?<!กระแส)เงินสดสุทธิ(?!\s*(?:จาก|ที่ได้|ใช้ไป))", re.I
)
_NET_DEBT = re.compile(r"net[\s-]*debt(?!\s*(?:/|to|ต่อ))|หนี้(?:สิน)?สุทธิ(?!\s*(?:/|ต่อ))", re.I)
_CHEAP = re.compile(r"undervalued|ต่ำกว่ามูลค่า(?:ที่แท้จริง|ที่เหมาะสม|พื้นฐาน)", re.I)
_DEAR = re.compile(r"overvalued|สูงกว่ามูลค่า(?:ที่แท้จริง|ที่เหมาะสม|พื้นฐาน)", re.I)
_BUY_HARD = re.compile(r"แนะนำซื้ออย่างยิ่ง|strong buy|เข้าสะสมเต็มที่|all-in|ซื้อเต็มพอร์ต", re.I)

_BUY = re.compile(r"(?<!ที่)แนะนำ(?:ให้)?(?:นักลงทุน)?(?:ทยอย)?(?:เข้า)?(?:ซื้อ|สะสม)|(?<!ที่)ควร(?:ทยอย)?เข้า(?:ซื้อ|สะสม)|recommend(?:ed)?\s+(?:to\s+)?buy", re.I)
_ONLY_LATER = re.compile(r"เมื่อ|หาก|ถ้า|กรณี|หลังจาก|ต่อเมื่อ|ในโซน|ในกรอบ|ในช่วงราคา|ที่โซน|บริเวณ|ที่ราคา|\bif\b|\bwhen\b|\bonce\b", re.I)
_HAS_SAFETY = re.compile(r"มีส่วนเผื่อความปลอดภัย[^\d\n]{0,40}\d[\d.]*\s*%")
_ONLY_A_RULE = re.compile(r"จุด|โซน|เกณฑ์|ระดับราคา")
_FINE_DEBT = re.compile(
    r"ไม่มี(?:ภาระ)?หนี้[^.\n]{0,12}น่ากังวล|(?:ภาระ)?หนี้(?:สิน)?[^.\n]{0,20}(?:ไม่น่ากังวล|จัดการได้|อยู่ในระดับต่ำ)", re.I
)

_DENIED = re.compile(r"ไม่|มิ|หาก|ถ้า|กรณี|จนกว่า|รอ|เดิม|ก่อนหน้า|ครั้งก่อน|เปลี่ยนจาก|พลิกจาก|\bnot\b|\bif\b", re.I)
_SOMEONE_ELSE = re.compile(r"นักวิเคราะห์|consensus|analyst|ตลาดมอง|คู่แข่ง|อุตสาหกรรม", re.I)
_OTHER_MODEL = re.compile(
    r"generic|มาตรฐาน|exit multiple|p/e|p/b|gordon|perpetuity|สวนทาง|ขัดแย้ง|แตกต่าง|เห็นต่าง|bull|bear", re.I
)

_DCF_VALUE = re.compile(r"เป้าหมายราคาตาม\s*dcf|dcf\s*target\s*price|ประเมินมูลค่าด้วย\s*dcf\s*ได้|มูลค่าพื้นฐานจาก\s*dcf", re.I)

_INSIDERS = re.compile(r"insider|c-?suite|form\s?4|ผู้บริหาร|คนใน|กรรมการ", re.I)
_NO_TRADES = re.compile(
    r"(?:ไม่|ไร้)(?:มี|พบ|ปรากฏ)?(?:รายการ|ธุรกรรม|การ|กิจกรรม|\s)*(?:ซื้อ\s*(?:/|-|และ|หรือ)?\s*)?ขาย"
    r"|\bno\s+(?:insider\s+)?(?:trad\w+|transactions?|sales?|selling)", re.I
)
_OUTSIDE_PLANS = re.compile(r"นอก|ดุลยพินิจ|สมัครใจ|ล่วงหน้า|10b5|discretionary|unplanned|outside", re.I)

_SALES = re.compile(r"ขาย|\bs(?:old|ales?|elling)\b", re.I)
_THAI, _LATIN = re.compile(r"[ก-๙]"), re.compile(r"[A-Za-z]")
_LEAST_THAI = Decimal("0.4")  # of the letters; the Thai texts of 2026 had 0.72 to 0.83
_ONE_OFF = re.compile(r"ครั้งเดียว|กำไรพิเศษ|รายการพิเศษ|ไม่เกิดซ้ำ|one[\s-]?(?:off|time)|non-?recurring", re.I)
_CYCLE = re.compile(r"วัฏจักร|cycl", re.I)
_CALLED_CYCLICAL = re.compile(r"(?:หุ้น|ธุรกิจ|บริษัท)วัฏจักร|cyclical\s+(?:stock|business|company)", re.I)
_CALLED_A_HIGH = re.compile(r"peak[\s-]*earnings|กับดักกำไร|(?:กำไร|วัฏจักร)(?:(?!ราคา)[^.\n]){0,30}(?:จุดสูงสุด|ช่วงสูงสุด|พีค)", re.I)
_RAW_STATE = re.compile(r"(?:above|below|near)[\s_]usual|values?[\s_]disagree|hard-?coded", re.I)
_CODE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+(?::[A-Za-z_]+)?")  # the name of a field or a flag
_SYSTEM_ASIDE = re.compile(r"\s*\((?=[^()]*(?:(?:above|below|near)[\s_]usual|values?[\s_]disagree|hard-?coded|[A-Z]{3,}_[A-Z]))[^()ก-๙0-9]*\)", re.I)
_OF_THE_SECTOR = re.compile(r"ค่าเฉลี่ย[^\d\n]{0,15}(?:กลุ่ม|อุตสาหกรรม)[^\d\n]{0,40}(\d[\d.]*)\s*%")
_UPSIDE_THEN_VALUE = re.compile(r"(?P<upside>\d[\d.]*)\s*%[^\d\n]{0,20}(?:เทียบ|จากมูลค่า|from|versus|vs)[^\d\n]{0,50}(?P<value>\d[\d,.]*)", re.I)
_VALUE_THEN_UPSIDE = re.compile(
    r"(?P<value>\d[\d,.]*)[^\d\n]{0,20}(?:คิดเป็น|ซึ่งให้|สะท้อน|เท่ากับ)[^\d\n]{0,15}(?:upside|อัพไซด์)[^\d\n]{0,20}(?:12\s*เดือน)?[^\d\n]{0,20}"
    r"(?P<upside>\d[\d.]*)\s*%(?![^\d\n]{0,30}เป้าหมาย)", re.I
)
_MONEY_PER_SHARE = (
    "growth_delta_per_1pct", "margin_delta_per_1pct", "macro_yield_shock_50bps_delta", "macro_yield_shock_100bps_delta",
)
_ABOUT_A_CHANGE = re.compile(r"delta|sensitiv|shock|อ่อนไหว|กระทบ|ส่งผล|bps|พันธบัตร|yield|มูลค่า(?:หุ้น)?(?:จะ)?(?:เปลี่ยน|ลดลง|เพิ่มขึ้น)|(?:ทุก|ต่อ)\S{0,4}\s*1(?:\.0+)?\s*%", re.I)
_LEVELS = (
    "intrinsic_value_today", "target_price_12m", "mos_entry_price_today", "alternative_intrinsic_value",
    "alternative_target_price_12m", "buy_zone_min", "buy_zone_max", "sma_50", "sma_200", "key_support_level",
    "key_resistance_level", "invalidation_stop_loss", "tactical_target_price", "breakout_trigger_price",
)
_LEVEL_NAMES = (
    (re.compile(r"(?:ราคา)?จุดซื้อที่เผื่อ|MOS Entry", re.I), "mos_entry_price_today"),
    (re.compile(r"มูลค่าที่(?:แท้จริง|เหมาะสม)"), "intrinsic_value_today"),
)
_MOVING_AVERAGE = re.compile(r"(?:เส้น)?ค่าเฉลี่ย|SMA", re.I)
_ZONE = r"\s*(?:โซน(?:เข้า)?(?:ซื้อ|สะสม)|(?:Tactical\s+)?Buy\s*Zone)"
_IN_ZONE = re.compile(rf"(?:อยู่ใน|เข้าสู่){_ZONE}", re.I)
_OUTSIDE_ZONE = re.compile(rf"ไม่(?:ได้)?(?:อยู่ใน|เข้าสู่|ถึง){_ZONE}", re.I)
_SAFETY_ZONE = re.compile(r"\s*(?:ที่(?:เผื่อ|ปลอดภัย)|\(Margin)", re.I)  # the entry with a margin of safety is another price
_ABOVE = ("สูงกว่า", "เหนือ")
_PRICE_THEN_SIDE = re.compile(r"(?<!เสื่อม)ราคา(?!เป้าหมาย)(?:ตลาด|หุ้น)?(?:ใน)?(?:ปัจจุบัน|ตอนนี้|วันนี้)?(?:(?!ราคา|แต่|\n)[^\n]){0,45}?(?P<side>สูงกว่า|ต่ำกว่า|เหนือ|ใต้)")
_LEVEL_THEN_SIDE = re.compile(
    rf"(?P<level>{_NUMBER})\s*(?:ดอลลาร์|บาท|USD|THB)?(?:ต่อหุ้น)?\s*(?:ซึ่ง|ที่|โดย|และ)?(?:ยัง|ถือว่า|อยู่|คง)*(?P<side>สูงกว่า|ต่ำกว่า|เหนือ|ใต้)ราคา(?:ตลาด|หุ้น|ปัจจุบัน|ตอนนี้)"
)
_ONLY_IF = re.compile(r"หาก|ถ้า|เมื่อ|ห้าม|ไม่|ปิด|จน|ล้มเหลว|เงื่อนไข|รอ|ควร|อาจ|จะ|ลดลง|หลุด|อัตรากำไร|margin|กำไร", re.I)
_CALLED_PROFIT = re.compile(r"(?:กำไรต่อหุ้น|กำไรสุทธิต่อหุ้น|\bEPS\b)(?:(?!มูลค่า|ราคา)[^\d\n]){0,40}$", re.I)
_CAPITAL = re.compile(r"(?:อัตราส่วน)?เงินกองทุน(?!สำรอง|รวม)|CET-?1|capital adequacy", re.I)
_PROFIT_IN_PERCENT = re.compile(r"(?<!อัตรา)กำไร(?:ปัจจุบัน|ตอนนี้|ล่าสุด)?\s*(?:อยู่)?(?:ที่)?\s*(\d[\d.]*)\s*%")
_AVERAGE = re.compile(r"เฉลี่ย|average|mean", re.I)
_BELOW_ALREADY = re.compile(
    r"(?:หลุด|ต่ำกว่า|ใต้)(?:[^.\n]|\.(?=\d)){0,60}แล้ว|(?:ได้|เพิ่ง)หลุด|(?:ราคา|หุ้น)[^.\n]{0,40}อยู่(?:ต่ำกว่า|ใต้)แนวรับ|already\s+(?:below|broke)", re.I
)
_SUPPORT_BROKEN = re.compile(r"หลุด(?:ต่ำกว่า)?แนวรับ(?:[^.\n]|\.(?=\d)){0,40}แล้ว|(?:ได้|เพิ่ง)หลุด(?:ต่ำกว่า)?แนวรับ")
_WOULD = re.compile("จะ")
_LARGE_SALES = Decimal(10_000_000)  # outside plans made in advance, in 90 days

_NO_DCF_FLAGS = ("negative_fcf_dcf_unavailable:dcf", "beta_unavailable_dcf_unavailable:dcf")
_WEAK_DCF_FLAG = "non_actionable_dcf:valuation"
_NO_DEBT_FLAG = "missing_debt_quality_data:debt_quality"
_WAITING_STANCES = ("HOLD_WAIT", "REDUCE", "INSUFFICIENT_DATA")
_NO_BUY_HINTS = ("WAIT_DO_NOT_ENTER", "TRIM_OVERWEIGHT")


class NarrativeMismatchError(ValueError):
    """The text still contradicts its own figures after the rewrite, so it must not be shown."""

    def __init__(self, reasons: Iterable[str]):
        self.reasons = list(reasons)
        super().__init__("; ".join(self.reasons))


def hidden_narrative(code: Optional[str] = None, reasons: Iterable[str] = ()) -> tuple[str, str]:
    """What stands in place of the analysis and of its summary when there is no text to show."""
    kept = "ตัวเลขในหน้านี้คำนวณโดยระบบและยังใช้ได้ตามปกติ"
    if code == MISMATCH_CODE:
        found = "\n".join(f"- {reason}" for reason in reasons)
        return (
            f"จุดที่ยังไม่ตรง หลังให้เขียนใหม่แล้ว 1 ครั้ง\n{found}",
            f"ซ่อนบทวิเคราะห์ของ AI รอบนี้ เพราะข้อความไม่ตรงกับตัวเลขของระบบ {kept}",
        )
    cause = f" ({code})" if code else ""
    return f"ไม่มีบทวิเคราะห์ของ AI รอบนี้{cause} {kept}", f"ไม่มีบทวิเคราะห์ของ AI รอบนี้ {kept}"


def find_mismatches(text: str, figures: Mapping[str, Any], sources: str = "") -> list[str]:
    """Every claim in ``text`` that ``figures`` contradict, in Thai, without repeats.

    ``sources`` is everything the AI was sent. Amounts are looked up there as well, because the news
    may hold figures of its own.
    """
    if not figures:
        return []
    found = [
        *_cash_or_debt(text, figures),
        *_cheap_or_dear(text, figures),
        *_labelled(text, figures),
        *_upside_sign(text, figures),
        *_money_as_percent(text, figures),
        *_price_on_the_wrong_side(text, figures),
        *_unknown_amounts(text, figures, sources),
        *_buy_against_stance(text, figures),
        *_safety_without_value(text, figures),
        *_no_insider_trades(text, figures),
    ]
    return list(dict.fromkeys(found))


def find_weak_points(text: str, figures: Mapping[str, Any]) -> list[str]:
    """What is worth one rewrite but, unlike a contradiction, does not make the text wrong: it is never hidden for these."""
    found = []
    thai, latin = len(_THAI.findall(text)), len(_LATIN.findall(text))
    if thai + latin and Decimal(thai) / (thai + latin) < _LEAST_THAI:
        found.append("ข้อความส่วนใหญ่ไม่ใช่ภาษาไทย ให้เขียนใหม่เป็นภาษาไทยทั้งหมด (คงไว้เฉพาะศัพท์การเงิน)")
    without_gain = _decimal(_section(figures, "operating_margin_without_one_off_gain").get("value_pct"))
    if without_gain is not None and not _ONE_OFF.search(text):
        found.append(
            f"ไม่ได้บอกว่างบมีกำไรครั้งเดียวรวมอยู่ และระบบหักออกก่อนคิดมูลค่าแล้ว (อัตรากำไรที่ใช้คือ {without_gain:,}%) ให้เพิ่มเข้าไป"
        )
    if _section(figures, "reverse_dcf_result").get("intrinsic_value_at_peak_margin") is not None and not _CYCLE.search(text):
        found.append("ไม่ได้บอกว่าเป็นหุ้นวัฏจักรที่อัตรากำไรตอนนี้สูงกว่าค่ากลางมาก และระบบใช้ค่ากลางคิดมูลค่า ให้เพิ่มเข้าไป")
    if _section(figures, "cyclical_business").get("profit_now") in ("above_usual", "below_usual") and not _CYCLE.search(text):
        found.append("ไม่ได้บอกว่าเป็นหุ้นวัฏจักรและกำไรตอนนี้ต่างจากระดับปกติมาก จึงใช้ P/E ตอนนี้ตัดสินว่าถูกหรือแพงไม่ได้ ให้เพิ่มเข้าไป")
    tactical = _section(figures, "tactical_setup")
    if tactical.get("pullback_entry_status") == "below_stop" and not _BELOW_ALREADY.search(text):
        stop, price = (_decimal(tactical.get(key)) for key in ("invalidation_stop_loss", "current_price"))
        if stop is not None and price is not None:
            found.append(
                f"ราคา {price:,.2f} หลุดแนวรับสำคัญ {stop:,.2f} ไปแล้ว ให้เขียนตรงๆ ว่าหลุดแล้ว ห้ามเขียนเหมือนเป็นเรื่องที่อาจเกิดขึ้น"
            )
    elif tactical.get("pullback_entry_status"):
        price, *supports = (_decimal(tactical.get(key)) for key in ("current_price", "key_support_level", "invalidation_stop_loss"))
        known = [level for level in supports if level is not None]
        if price is not None and known and price >= max(known) and next(_claims(_SUPPORT_BROKEN, text, (_DENIED, 20, 0), (_WOULD, 20, 0)), None):
            found.append(f"ข้อความบอกว่าราคาหลุดแนวรับแล้ว แต่ราคา {price:,.2f} ยังสูงกว่าแนวรับ {max(known):,.2f} ให้เขียนว่ายังไม่หลุด")
    found += _wording(text, figures)
    found += _upside_of_another_value(text, _section(figures, "reverse_dcf_result"))
    insiders = _section(figures, "insider_conviction")
    count, value = (_decimal(insiders.get(key)) or 0 for key in ("unflagged_s_count_90d", "unflagged_s_value_usd"))
    if value >= _LARGE_SALES and not any(
        _SALES.search(_near(text, match, 80, 80)) for match in _INSIDERS.finditer(text)
    ):
        found.append(f"ไม่ได้พูดถึงคนในบริษัทที่ขายหุ้นนอกแผนล่วงหน้า {count} รายการ รวม {_amount(value)}ดอลลาร์ใน 90 วัน ให้เพิ่มเข้าไป")
    basis = _section(_section(figures, "reverse_dcf_result"), "bank_value_basis")
    on_average = _decimal(basis.get("value_on_average_roe"))
    if basis.get("values_disagree") and on_average is not None and f"{on_average:,.2f}" not in text:
        found.append(
            f"ไม่ได้บอกว่าถ้าใช้กำไรเฉลี่ย 3 ปี มูลค่าคือ {on_average:,.2f} ซึ่งอยู่คนละฝั่งของราคา จึงยังสรุปไม่ได้ว่าถูกหรือแพง ให้เพิ่มเข้าไป"
        )
    if _NO_DEBT_FLAG in (figures.get("data_quality_flags") or ()) and next(_claims(_FINE_DEBT, text), None):
        found.append("ข้อความบอกว่าหนี้ไม่น่ากังวล แต่ระบบไม่มีข้อมูลคุณภาพหนี้ของหุ้นนี้ ให้บอกว่าไม่มีข้อมูลแทน")
    counts = {n for n in _values(insiders, (
        "open_market_p_count_90d", "open_market_s_count_90d", "rule_10b5_1_s_count_90d", "unflagged_s_count_90d",
    )) if n > 1}
    for match in re.finditer(r"(\d[\d,]*)\s*ราย(?!การ|ได้|ไตรมาส|ปี|วัน|เดือน)", text):
        if Decimal(match.group(1).replace(",", "")) in counts and _INSIDERS.search(_near(text, match, 60, 40)):
            found.append(f"“{match.group()}” เป็นจำนวนรายการซื้อขาย ไม่ใช่จำนวนคน ให้เขียนว่า {match.group(1)} รายการ")
    return list(dict.fromkeys(found))


def _wording(text: str, figures: Mapping[str, Any]) -> Iterator[str]:
    """A high is known only once it has passed, a margin is no profit, and only the system calls a stock cyclical."""
    if match := next(_claims(_CALLED_A_HIGH, text, (_DENIED, 15, 0)), None):
        yield f"“{match.group()}” ฟังเหมือนรู้ว่ากำไรถึงจุดสูงสุดแล้ว ซึ่งยังไม่มีใครรู้ ให้เขียนว่ากำไรหรืออัตรากำไรสูงกว่าปกติแทน"
    if codes := list(dict.fromkeys(_CODE.findall(without_system_words(text)))):
        yield f"{', '.join(codes)} เป็นรหัสภายในของระบบ ให้ตัดออกและเขียนความหมายเป็นคำไทย"
    if match := _RAW_STATE.search(without_system_words(text)):
        yield f"“{match.group()}” เป็นคำของระบบ ให้เขียนเป็นคำไทยที่คนทั่วไปเข้าใจ"
    for match in _claims(_CAPITAL, text, (_DENIED, 20, 40)):
        if not any(letter.isdigit() for letter in _near(text, match, 0, 50)):  # with a figure it comes from the news
            yield f"“{match.group()}” ไม่มีอยู่ในข้อมูลที่ส่งให้ ห้ามใช้สรุปว่าธนาคารมั่นคง ให้ตัดออกหรือบอกว่าไม่มีข้อมูล"
            break
    kpis = _section(figures, "sector_kpis").get("kpis") or ()
    own = [value for kpi in kpis if (value := _decimal(kpi.get("value"))) is not None]
    for match in _OF_THE_SECTOR.finditer(text):
        if Decimal(match.group(1).rstrip(".")) in own:
            yield f"{match.group(1)}% เป็นค่าของบริษัทนี้เอง ไม่ใช่ค่าเฉลี่ยของกลุ่ม ให้แก้ให้ถูก"
    valuation = _section(figures, "reverse_dcf_result")
    is_known = _section(figures, "cyclical_business") or valuation.get("company_archetype") == "cyclical" or valuation.get("is_mid_cycle_normalized")
    if not is_known and next(_claims(_CALLED_CYCLICAL, text, (_DENIED, 15, 0)), None):
        yield "ข้อความเรียกหุ้นนี้ว่าหุ้นวัฏจักร แต่ระบบไม่มีข้อมูลนั้น ให้เขียนถึงกำไรหรือความเสี่ยงจากตัวเลขที่มีโดยไม่เรียกแบบนี้"
    margin = _decimal(valuation.get("reported_ebit_margin_pct"))
    for match in _PROFIT_IN_PERCENT.finditer(text):
        if margin is not None and abs(Decimal(match.group(1).rstrip(".")) - margin) <= Decimal("0.5"):
            yield f"“{match.group()}” คืออัตรากำไรจากการดำเนินงาน ไม่ใช่กำไร ให้เรียกให้ถูก"


def _upside_of_another_value(text: str, valuation: Mapping[str, Any]) -> Iterator[str]:
    """The upside is to the target in 12 months; beside the value of today it belongs to another figure."""
    for names in (
        ("upside_12m_pct", "intrinsic_value_today", "target_price_12m"),
        ("alternative_upside_12m_pct", "alternative_intrinsic_value", "alternative_target_price_12m"),
    ):
        upside, today, target = (_decimal(valuation.get(name)) for name in names)
        if upside is None or today is None or target is None or f"{today:.2f}" == f"{target:.2f}":
            continue
        for match in (*_UPSIDE_THEN_VALUE.finditer(text), *_VALUE_THEN_UPSIDE.finditer(text)):
            said, value = (Decimal(match.group(name).replace(",", "").rstrip(".")) for name in ("upside", "value"))
            if abs(said - abs(upside)) <= Decimal("0.1") and abs(value - today) <= Decimal("0.01"):
                yield f"{upside:,}% เทียบกับราคาเป้าหมาย 12 เดือนที่ {target:,.2f} ไม่ใช่มูลค่าวันนี้ที่ {today:,.2f} ให้แก้ให้ตรงคู่"
                break


def without_system_words(text: str) -> str:
    """Names of the system in brackets after the Thai words, which the AI keeps adding whatever it is told."""
    return _SYSTEM_ASIDE.sub("", text)


def uses_missing_dcf(text: str, figures: Mapping[str, Any]) -> Optional[str]:
    """"missing" or "weak" when the text leans on a DCF value the system does not have or trust."""
    flags = figures.get("data_quality_flags") or ()
    kind = "missing" if any(f in flags for f in _NO_DCF_FLAGS) else "weak" if _WEAK_DCF_FLAG in flags else None
    return kind if kind and next(_claims(_DCF_VALUE, text, (_DENIED, 30, 0)), None) else None


def _walk(data: Any, key: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(data, Mapping):
        for name, value in data.items():
            yield from _walk(value, str(name))
    elif isinstance(data, (list, tuple)):
        for value in data:
            yield from _walk(value, key)
    else:
        yield key, data


def _decimal(value: Any) -> Optional[Decimal]:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        return None
    number = Decimal(str(value))
    return number if number.is_finite() else None


def _values(figures: Mapping[str, Any], keys: Iterable[str]) -> list[Decimal]:
    wanted = set(keys)
    return [n for k, v in _walk(figures) if k in wanted and (n := _decimal(v)) is not None]


def _section(figures: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = figures.get(name)
    return value if isinstance(value, Mapping) else {}


def _read(written: str) -> tuple[Decimal, Decimal]:
    """The number and the size of one step of its last digit."""
    number = Decimal(re.sub(r"[\s$,+]", "", written).replace("−", "-"))
    return number, Decimal(1).scaleb(int(number.as_tuple().exponent))


def _scale(after: str) -> int:
    return next((power for pattern, power in _SCALES if pattern.match(after)), 0)


def _near(text: str, match: re.Match[str], before: int, after: int = 0) -> str:
    return text[max(0, match.start() - before):match.start()] + " " + text[match.end():match.end() + after]


def _quote(text: str, start: int, end: int) -> str:
    return re.sub(r"\s+", " ", text[max(0, start):end]).strip()


def _amount(value: Decimal) -> str:
    size = abs(value)
    if size >= Decimal(10) ** 9:
        return f"{size / Decimal(10) ** 9:,.2f} พันล้าน"
    return f"{size / Decimal(10) ** 6:,.2f} ล้าน" if size >= Decimal(10) ** 6 else f"{size:,.2f}"


def _claims(pattern: re.Pattern[str], text: str, *exempt: tuple[re.Pattern[str], int, int]) -> Iterator[re.Match[str]]:
    for match in pattern.finditer(text):
        if not any(rule.search(_near(text, match, before, after)) for rule, before, after in exempt):
            yield match


def _cash_or_debt(text: str, figures: Mapping[str, Any]) -> Iterator[str]:
    reverse = _section(figures, "reverse_dcf_result")
    cash, debt = _decimal(reverse.get("net_cash")), _decimal(reverse.get("net_debt"))
    if (cash is None) == (debt is None):
        return
    size = cash if cash is not None else debt
    wrong, said, real = (_NET_DEBT, "หนี้สุทธิ", "เงินสดสุทธิ") if cash is not None else (_NET_CASH, "เงินสดสุทธิ", "หนี้สุทธิ")
    right = _NET_CASH if cash is not None else _NET_DEBT
    if not size:
        return
    # Both words side by side explain the idea; a minus sign after the word turns it around.
    turned = re.compile(r"^\s*\)?\s*(?:ที่)?(?:ติดลบ|เป็นลบ|negative|[-−]\d)", re.I)
    for match in _claims(wrong, text, (_DENIED, 20, 0)):
        after = text[match.end():match.end() + 25]
        if turned.match(after) or right.search(_near(text, match, 25, 25)):
            continue
        yield f"ข้อความเขียนว่ามี{said} แต่ตัวเลขของระบบคือ{real} {_amount(size)}"
        break
    for match in right.finditer(text):
        written = re.match(rf"[^\d\n]{{0,30}}?({_NUMBER})", text[match.end():match.end() + 60])
        if not written:
            continue
        power = _scale(text[match.end() + written.end():])
        if not power or _NOT_ITS_VALUE.search(written.group()[:written.start(1)]):
            continue
        number, step = _read(written.group(1))
        unit = Decimal(10) ** power
        if abs(abs(number) * unit - size) >= step * unit:
            yield f"ข้อความเขียนว่า{real} {_amount(number * unit)} แต่ตัวเลขของระบบคือ {_amount(size)}"


def _cheap_or_dear(text: str, figures: Mapping[str, Any]) -> Iterator[str]:
    reverse, generic = _section(figures, "reverse_dcf_result"), _section(figures, "dcf_result")
    verdict = next(
        (v for v in (reverse.get("valuation_verdict"), generic.get("valuation_verdict")) if v and v != "unavailable"), None
    )
    if verdict == "fairly_valued":
        price, value = _decimal(reverse.get("current_stock_price")), _decimal(reverse.get("intrinsic_value_today"))
        if price is None or value is None or price == value:
            return
        verdict = "overvalued" if price > value else "undervalued"
        real = f"ราคา {price:,.2f} {'สูง' if price > value else 'ต่ำ'}กว่ามูลค่าที่คำนวณได้ {value:,.2f}"
    else:
        real = "ราคาสูงกว่ามูลค่า (Overvalued)" if verdict == "overvalued" else "ราคาต่ำกว่ามูลค่า (Undervalued)"
    wrong = {"overvalued": _CHEAP, "undervalued": _DEAR}.get(str(verdict))
    if wrong is None:
        return
    said = "ถูกกว่า" if wrong is _CHEAP else "แพงกว่า"
    for _ in _claims(wrong, text, (_DENIED, 30, 0), (_SOMEONE_ELSE, 60, 30), (_OTHER_MODEL, 60, 40)):
        yield f"ข้อความเขียนว่าราคาหุ้น{said}มูลค่า แต่ผลของระบบคือ{real}"
        return


def _in_unit(unit: str, written: str, after: str) -> bool:
    if unit == "percent":
        return bool(_PERCENT.match(after))
    if unit == "times":
        return bool(_TIMES.match(after))
    if unit == "nine":
        return bool(_OUT_OF_NINE.match(after))
    return not _scale(after) and ("$" in written or bool(_PER_SHARE.match(after)))


def _labelled(text: str, figures: Mapping[str, Any]) -> Iterator[str]:
    for label in _LABELS:
        known = _values(figures, label.keys)
        if not known:
            continue
        for match in re.finditer(rf"(?:{label.pattern})([^\d\n;]{{0,30}}?)({_NUMBER})", text, re.I):
            after = text[match.end():match.end() + 15]
            if _NOT_ITS_VALUE.search(match.group(1)) or not _in_unit(label.unit, match.group(2), after):
                continue
            number, step = _read(match.group(2))
            if any(abs(abs(value) - abs(number)) < step for value in known):
                continue
            unit = {"percent": "%", "times": " เท่า", "nine": "/9"}.get(label.unit, "")
            yield f"ข้อความเขียน {label.name} เป็น {abs(number):,}{unit} แต่ตัวเลขของระบบคือ {known[0]:,}{unit}"


def _upside_sign(text: str, figures: Mapping[str, Any]) -> Iterator[str]:
    known = [n for k, v in _walk(figures) if "upside" in k and (n := _decimal(v)) is not None]
    for match in re.finditer(rf"Upside([^\d\n;]{{0,30}}?)({_NUMBER})", text, re.I):
        gap = match.group(1)
        if _NOT_ITS_VALUE.search(gap) or not _PERCENT.match(text[match.end():match.end() + 5]):
            continue
        number, step = _read(match.group(2))
        if number < 0 or re.search(r"ลบ|[-−]", gap):
            continue
        same_size = [value for value in known if abs(abs(value) - number) < step]
        if same_size and all(value < 0 for value in same_size):
            yield f"ข้อความเขียน Upside เป็นบวก {number:,}% แต่ตัวเลขของระบบคือ {same_size[0]:,}%"


def _money_as_percent(text: str, figures: Mapping[str, Any]) -> Iterator[str]:
    """How much the value of a share moves is money, although the names of the figures speak of 1 %."""
    known = {abs(value) for value in _values(figures, _MONEY_PER_SHARE)} - {Decimal(0), Decimal(1)}
    for match in re.finditer(_NUMBER, text):
        if "." not in match.group():
            continue
        number, step = _read(match.group())
        same = [value for value in known if abs(value - abs(number)) < step]
        if same and _CALLED_PROFIT.search(_near(text, match, 90)) and _ABOUT_A_CHANGE.search(_near(text, match, 60, 50)):
            yield f"{abs(number):,} เป็นจำนวนที่มูลค่าต่อหุ้นเปลี่ยนไป ไม่ใช่กำไรต่อหุ้น ให้เขียนว่ามูลค่าต่อหุ้น"
        if not _PERCENT.match(text[match.end():match.end() + 5]):
            continue
        if same and _ABOUT_A_CHANGE.search(_near(text, match, 90, 0)):
            yield f"{abs(number):,}% ที่เขียนเป็นจำนวนเงินต่อหุ้นที่มูลค่าเปลี่ยนไป ไม่ใช่เปอร์เซ็นต์ ให้เขียนเป็นสกุลเงินของหุ้น"


def _price_on_the_wrong_side(text: str, figures: Mapping[str, Any]) -> Iterator[str]:
    """Above or below: the price against every level the text names, by the number beside it or by its name."""
    valuation, plan = _section(figures, "reverse_dcf_result"), _section(figures, "tactical_setup")
    price = next((n for key, place in (
        ("raw_analysis_price", figures), ("current_price", plan), ("current_stock_price", valuation),
    ) if (n := _decimal(place.get(key))) is not None), None)
    if price is None:
        return
    levels = {n for place in (valuation, plan) for key in _LEVELS if (n := _decimal(place.get(key))) is not None}
    for match in _PRICE_THEN_SIDE.finditer(text):
        before = re.split(r"\n|แต่|โดย|ซึ่ง|อย่างไรก็ตาม|เนื่องจาก|ทั้งนี้", text[max(0, match.start() - 45):match.start()])[-1]
        claim = before + text[match.start():match.start("side")]
        if _ONLY_IF.search(claim.replace("จะ", "") if "แม้" in claim else claim):  # "although it is", not "it will be"
            continue
        after = re.split(r"\n|สูงกว่า|ต่ำกว่า|แต่|โดย|ขณะ|ซึ่ง|ราคา", text[match.end():match.end() + 110])[0]
        level = next((n for found in _FIGURE.finditer(after) if (n := _level(found, after, levels)) is not None), None)
        if level is None:
            level = next((_decimal({**plan, **valuation}.get(key)) for name, key in _LEVEL_NAMES if name.match(after)), None)
        named = [_decimal(plan.get(f"sma_{days}")) for days in re.findall(r"\b(50|200)\b", after)] if _MOVING_AVERAGE.match(after) else []
        for one in named or [level]:
            yield from _wrong_side(price, one, match.group("side") in _ABOVE)
    for match in _LEVEL_THEN_SIDE.finditer(text):
        if (level := _level(match, text, levels, "level")) is not None:
            yield from _wrong_side(price, level, match.group("side") not in _ABOVE)
    status, zone = plan.get("pullback_entry_status"), [_decimal(plan.get(key)) for key in ("buy_zone_min", "buy_zone_max")]
    if status not in ("below_stop", "in_buy_zone", "between_zone_and_target", "at_or_above_target") or None in zone:
        return
    is_in = status == "in_buy_zone"
    for match in _OUTSIDE_ZONE.finditer(text) if is_in else _claims(_IN_ZONE, text, (_DENIED, 20, 0)):
        if not _SAFETY_ZONE.match(text[match.end():match.end() + 40]):
            yield f"ราคา {price:,.2f} {'อยู่ใน' if is_in else 'ไม่ได้อยู่ใน'}โซนเข้าซื้อ {zone[0]:,.2f} ถึง {zone[1]:,.2f} แต่ข้อความเขียนตรงข้าม ให้แก้ให้ถูก"
            break


def _level(match: re.Match[str], text: str, levels: Iterable[Decimal], group: int | str = 0) -> Optional[Decimal]:
    if _PERCENT.match(text[match.end(group):match.end(group) + 5]):
        return None
    number, step = _read(match.group(group))
    return next((level for level in levels if abs(level - number) < step), None) if "." in match.group(group) else None


def _wrong_side(price: Decimal, level: Optional[Decimal], is_said_above: bool) -> Iterator[str]:
    if level is not None and abs(price - level) > Decimal("0.01") and (price > level) != is_said_above:
        yield f"ราคา {price:,.2f} {'สูง' if price > level else 'ต่ำ'}กว่า {level:,.2f} แต่ข้อความเขียนกลับข้าง ให้แก้ให้ถูก"


def _unknown_amounts(text: str, figures: Mapping[str, Any], sources: str) -> Iterator[str]:
    """Amounts with decimals and a unit that are nowhere in what the AI was sent."""
    known = {abs(n) for _, v in _walk(figures) if (n := _decimal(v)) is not None}
    averages = _averages_of_years(figures)
    written_down = [sources, *(v for _, v in _walk(figures) if isinstance(v, str))]
    for source in written_down:
        for match in _ANY_NUMBER.finditer(source):
            number = Decimal(match.group().replace(",", ""))
            known.add(number)
            if power := _scale(source[match.end():match.end() + 12]):
                known.add(number * Decimal(10) ** power)
    for match in _FIGURE.finditer(text):
        written, after = match.group(), text[match.end():match.end() + 15]
        percent, power = bool(_PERCENT.match(after)), _scale(after)
        if "." not in written:
            continue
        if not (percent or power or "$" in written or _TIMES.match(after) or _PER_SHARE.match(after)):
            continue
        number, step = _read(written)
        number, unit = abs(number), Decimal(10) ** power
        tried = [(number, step), (number * unit, step * unit)]
        if percent:
            tried.append((number / 100, step / 100))
        may_be = known | averages if _AVERAGE.search(_near(text, match, 30, 15)) else known
        if not any(abs(value - size) < gap for size, gap in tried for value in may_be):
            yield f"ตัวเลข “{_quote(text, match.start() - 25, match.end() + 10)}” ไม่มีอยู่ในข้อมูลที่ส่งให้ AI"


def _averages_of_years(figures: Mapping[str, Any]) -> set[Decimal]:
    """An average over the years sent along is worked out by the AI itself, but it can be checked."""
    years = _section(figures, "reverse_dcf_result").get("historical_financials_3y") or ()
    lines = {key for year in years if isinstance(year, Mapping) for key in year}
    values = [[n for year in years if (n := _decimal(year.get(line))) is not None] for line in lines]
    return {abs(sum(line, Decimal(0)) / len(line)) for line in values if len(line) == len(years) > 1}


def _buy_against_stance(text: str, figures: Mapping[str, Any]) -> Iterator[str]:
    stance = _section(figures, "deterministic_scorecard").get("action_stance")
    hint = _section(figures, "portfolio_context").get("position_action_hint")
    held_back = stance if stance in _WAITING_STANCES else hint if hint in _NO_BUY_HINTS else None
    if not held_back:
        return
    if next(_claims(_BUY_HARD, text, (_DENIED, 20, 0), (_SOMEONE_ELSE, 60, 30)), None):
        yield f"ข้อความชวนซื้อเต็มที่ แต่ท่าทีของระบบคือ {held_back}"
    elif next(_claims(_BUY, text, (_DENIED, 20, 0), (_SOMEONE_ELSE, 60, 30), (_ONLY_LATER, 0, 40)), None):
        yield f"ข้อความแนะนำให้ซื้อ แต่ท่าทีของระบบคือ {held_back} ให้เขียนคำแนะนำให้ตรงกัน"


def _safety_without_value(text: str, figures: Mapping[str, Any]) -> Iterator[str]:
    """The 15 % that the system asks for is a rule, not what a share without a value of its own offers."""
    reverse = _section(figures, "reverse_dcf_result")
    if not reverse or any(reverse.get(key) is not None for key in ("current_margin_of_safety_pct", "alternative_intrinsic_value")):
        return
    if next(_claims(_HAS_SAFETY, text, (_DENIED, 20, 0), (_ONLY_A_RULE, 20, 0)), None):
        yield "ข้อความเขียนว่ามีส่วนเผื่อความปลอดภัย แต่ระบบไม่มีมูลค่าของหุ้นนี้ให้เทียบ"


def _no_insider_trades(text: str, figures: Mapping[str, Any]) -> Iterator[str]:
    """Sales under a plan made in advance say little about the company, but they are sales."""
    insiders = _section(figures, "insider_conviction")
    sold, planned = (_decimal(insiders.get(key)) or 0 for key in ("open_market_s_count_90d", "rule_10b5_1_s_count_90d"))
    if not sold:
        return
    for match in _claims(_NO_TRADES, text, (_OUTSIDE_PLANS, 0, 40)):
        if _INSIDERS.search(match.group() + _near(text, match, 60, 40)):
            of_them = f" โดย {planned} รายการเป็นการขายตามแผนที่ตั้งไว้ล่วงหน้า" if planned else ""
            yield f"ข้อความเขียนว่าคนในบริษัทไม่มีการขายหุ้น แต่ใน 90 วันมีการขาย {sold} รายการ{of_them}"
            return
