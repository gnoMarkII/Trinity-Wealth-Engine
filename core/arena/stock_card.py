"""One stock as every AI contestant sees it: the same values in the same order, and what stands out."""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_EVEN, Decimal
import re
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

NO_DATA = "ไม่มีข้อมูล"
NOT_USED = "ไม่ใช้กับธุรกิจนี้"
TOPICS = ("valuation", "statements", "estimates", "insiders", "peers")

# In the order they are shown. Names carry the unit, so a cited value cannot be misread.
CARD_VALUES: Tuple[str, ...] = (
    "price_usd", "pe", "earnings_yield_5y_pct", "dividend_yield_pct", "momentum_12_1_pct",
    "value_score", "quality_score", "growth_score", "momentum_score", "dividend_score", "solvency_score",
    "revenue_growth_pct", "net_income_growth_pct", "recent_revenue_growth_pct", "recent_net_income_growth_pct",
    "operating_margin_pct", "roic_pct", "roe_pct",
    "fcf_yield_pct", "fcf_margin_pct", "cash_flow_to_net_income", "interest_coverage", "net_debt_to_ebitda",
    "fair_value_upside_pct", "growth_in_price_pct", "analyst_upside_pct", "pe_vs_peers_pct",
    "eps_estimate_change_30d_pct", "insider_net_buying_usd_m", "price_vs_200d_avg_pct", "beta",
    # What an advantage over competitors would show in: high and steady for years, and above the rest of the sector
    "roe_5y_pct", "operating_profitability_5y_pct", "profitability_5y_vs_sector_pts",
    "operating_margin_low_3y_pct", "operating_margin_spread_3y_pts", "gross_margin_change_3y_pts",
)
# Enough to choose from; the notes and the opened topics hold the rest.
SHORT_VALUES: Tuple[str, ...] = (
    "pe", "revenue_growth_pct", "net_income_growth_pct", "recent_revenue_growth_pct", "operating_margin_pct", "roic_pct", "fcf_yield_pct",
    "net_debt_to_ebitda", "fair_value_upside_pct", "analyst_upside_pct", "eps_estimate_change_30d_pct",
    "momentum_12_1_pct", "beta",
)
# Yahoo and the models put a ceiling where a ratio has no meaning, such as interest cover without interest.
LARGEST_RATIO = {"interest_coverage": Decimal(1000), "cash_flow_to_net_income": Decimal(100)}

Value = Optional[Decimal]
# Need three years of accounts, so a young company has none of them
OF_PAST_YEARS = frozenset({"operating_margin_low_3y_pct", "operating_margin_spread_3y_pts", "gross_margin_change_3y_pts"})
# Many companies report too few quarters for them, so without them a company is not sparse
OF_QUARTERS = frozenset({"recent_revenue_growth_pct", "recent_net_income_growth_pct"})
SPARSE = 7  # empty values; a company that lacks this many was often answered only in part


@dataclass(frozen=True)
class Research:
    """Full data of one stock, already without anything from the user's own notes."""

    values: Mapping[str, Value]
    not_used: FrozenSet[str] = frozenset()  # values that mean nothing for this business
    topics: Mapping[str, Mapping[str, Value]] = field(default_factory=dict)
    warnings: Sequence[str] = ()
    as_of: str = ""
    industry: str = ""
    business: str = ""  # what the company does, in its own words
    revenue_parts: Mapping[str, Decimal] = field(default_factory=dict)  # percent of the revenue of the last full year
    revenue_year: str = ""  # its last day
    headlines: Optional[Sequence[Mapping[str, str]]] = None  # date and title, latest first; None when they could not be read
    data_ids: Sequence[str] = ()  # the kept answers of the source that this was worked out from; only for looking back

    @property
    def is_sparse(self) -> bool:
        return not self.business or sum(value is None and name not in self.not_used | OF_PAST_YEARS | OF_QUARTERS for name, value in self.values.items()) >= SPARSE


def filled(first: Research, second: Research) -> Research:
    """The fuller of two answers with its gaps closed from the other. Without the accounts a source falls back on rough
    figures, so what the thinner answer says must not stand where the fuller one has a value."""
    def size(numbers: Mapping[str, Value]) -> int:
        return sum(v is not None for v in numbers.values())

    if size(second.values) > size(first.values):
        first, second = second, first
    return Research(
        values={name: second.values.get(name) if value is None else value for name, value in first.values.items()},
        # A bank is only told from another company when its accounts were read
        not_used=first.not_used | second.not_used,
        topics={t: max(first.topics[t], second.topics.get(t, {}), key=size) for t in first.topics},
        warnings=list(dict.fromkeys([*first.warnings, *second.warnings])),
        as_of=first.as_of or second.as_of,
        industry=first.industry or second.industry,
        business=first.business or second.business,
        revenue_parts=first.revenue_parts or second.revenue_parts,
        revenue_year=first.revenue_year or second.revenue_year,
        headlines=second.headlines if first.headlines is None else first.headlines,
        data_ids=sorted({*first.data_ids, *second.data_ids}),
    )


def shown(value: Decimal) -> Decimal:
    """What is printed, and what a cited value is compared with."""
    places = Decimal("0.01") if abs(value) >= 1 else Decimal("0.0001")
    rounded = value.quantize(places, ROUND_HALF_EVEN).normalize()
    return rounded.quantize(Decimal(1)) + 0 if rounded == rounded.to_integral() else rounded


def tidy(values: Mapping[str, Value]) -> Dict[str, Value]:
    return {
        name: None if v is None or not v.is_finite() or abs(v) > LARGEST_RATIO.get(name, abs(v)) else shown(v)
        for name, v in values.items()
    }


def _over(limit: str, message: str):
    return lambda v: message if v is not None and v > Decimal(limit) else None


def _under(limit: str, message: str):
    return lambda v: message if v is not None and v < Decimal(limit) else None


# Checked on all the data of a stock, whether or not the value is on the card.
_CHECKS = (
    ("net_debt_to_ebitda", _over("4", "หนี้สุทธิเกิน 4 เท่าของกำไรก่อนดอกเบี้ย ภาษี และค่าเสื่อม")),
    ("interest_coverage", _under("2", "กำไรจ่ายดอกเบี้ยได้ไม่ถึง 2 เท่า")),
    ("current_ratio", _under("1", "สินทรัพย์หมุนเวียนน้อยกว่าหนี้ระยะสั้น")),
    ("cash_flow_to_net_income", _under("0.6", "กำไรไม่ค่อยกลายเป็นเงินสด")),
    ("accruals_ratio", _over("0.1", "กำไรมาจากรายการค้างรับมากผิดปกติ")),
    ("fcf_margin_pct", _under("0", "กระแสเงินสดอิสระติดลบ")),
    ("f_score", _under("4", "คะแนนความแข็งแรงของงบ (Piotroski) ต่ำ")),
    ("payout_ratio_pct", _over("100", "จ่ายปันผลเกินกำไร")),
    ("eps_estimate_change_30d_pct", _under("-10", "นักวิเคราะห์ลดประมาณการกำไรเกิน 10% ใน 30 วัน")),
    ("operating_margin_change_pts", _under("-5", "อัตรากำไรจากการดำเนินงานลดเกิน 5 จุดจากปีก่อน")),
    ("insider_net_buying_usd_m", _under("-20", "ผู้บริหารขายหุ้นสุทธิเกิน 20 ล้านดอลลาร์ใน 90 วัน")),
    ("short_interest_pct", _over("15", "มีคนขายชอร์ตเกิน 15% ของหุ้นที่ซื้อขายได้")),
    ("terminal_value_pct", _over("85", "มูลค่าที่ประเมินพึ่งพาอนาคตไกลเกิน 85%")),
    ("fair_value_upside_pct", _over("100", "มูลค่าที่ประเมินสูงกว่าราคาเกินเท่าตัว มักเป็นเพราะแบบจำลองไม่เข้ากับบริษัทนี้ อย่าใช้เป็นเหตุผลหลัก")),
    ("fair_value_upside_pct", _under("-70", "มูลค่าที่ประเมินต่ำกว่าราคาเกิน 70% มักเป็นเพราะแบบจำลองไม่เข้ากับบริษัทนี้ อย่าใช้เป็นเหตุผลหลัก")),
    ("share_count_change_pct", _over("5", "จำนวนหุ้นเพิ่มเกิน 5% จากปีก่อน")),
)


def _model_against_analysts(values: Mapping[str, Value]) -> List[str]:
    """Analysts nearly always expect a rise, so any fall they expect counts, but a rise only when it is large."""
    model, analysts = values.get("fair_value_upside_pct"), values.get("analyst_upside_pct")
    if model is None or analysts is None:
        return []
    if model > 20 and analysts < 0:
        return ["แบบจำลองบอกว่าหุ้นถูก แต่นักวิเคราะห์คาดว่าราคาจะลง ต้องบอกว่าเชื่อฝ่ายไหนเพราะอะไร"]
    if model < -20 and analysts > 20:
        return ["แบบจำลองบอกว่าหุ้นแพง แต่นักวิเคราะห์คาดว่าราคาจะขึ้นมาก ต้องบอกว่าเชื่อฝ่ายไหนเพราะอะไร"]
    return []


def oddities(values: Mapping[str, Value]) -> List[str]:
    return [*_model_against_analysts(values), *(message for name, check in _CHECKS if (message := check(values.get(name))))]


@dataclass(frozen=True)
class Card:
    symbol: str
    name: str
    sector: str
    as_of: str
    values: Mapping[str, Any]  # Decimal, or why there is none
    warnings: Sequence[str]
    topics: Mapping[str, Mapping[str, Decimal]]
    industry: str = ""
    business: str = ""
    revenue_parts: Mapping[str, Decimal] = field(default_factory=dict)
    revenue_year: str = ""
    headlines: Optional[Sequence[Mapping[str, str]]] = None
    next_earnings: str = ""  # expected day of the next results

    def numbers(self) -> Dict[str, Decimal]:
        found = {name: v for name, v in self.values.items() if isinstance(v, Decimal)}
        if self.next_earnings:  # so that the day may be written in a sentence
            _, month, day = self.next_earnings.split("-")
            found.update({"next_earnings.month": Decimal(month), "next_earnings.day": Decimal(day)})
        # The table shows how many there are, so it may be quoted like any other value
        # A sentence may repeat what a warning says, such as "sold more than 20 million"
        said = _written(" ".join(self.warnings))
        found.update({f"in_warnings.{i}": Decimal(n.replace(",", "")) for i, n in enumerate(said, 1)})
        return {**found, **self.revenue_parts, "warnings": Decimal(len(self.warnings))}


def make_card(
    symbol: str, name: str, sector: str, screened: Mapping[str, Value], flags: Sequence[str], found: Optional[Research],
    next_earnings: str = "",
) -> Card:
    """`screened` comes from the stock list; without `found` it is all there is."""
    research = found or Research({})
    known = {k: v for k, v in tidy(screened).items() if v is not None}
    everything = {**known, **{k: v for k, v in tidy(research.values).items() if v is not None}}
    values: Dict[str, Any] = {}
    for key in CARD_VALUES:
        values[key] = NOT_USED if key in research.not_used else everything.get(key, NO_DATA)
    usable = {k: v for k, v in everything.items() if k not in research.not_used}
    warnings = [*oddities(usable), *flags, *research.warnings]
    if found is None:
        warnings.append("ดึงข้อมูลเชิงลึกไม่ได้ มีแค่ตัวเลขจาก Screener")
    elif isinstance(values["fair_value_upside_pct"], Decimal) and not research.not_used and not research.topics.get("statements"):
        warnings.append("อ่านงบย้อนหลังไม่ได้ มูลค่าที่ประเมินและเงินสดอิสระจึงเป็นค่าคร่าวๆ")
    topics = {
        topic: numbers
        for topic in TOPICS
        if (numbers := {k: v for k, v in tidy(research.topics.get(topic, {})).items() if v is not None})
    }
    return Card(
        symbol, name, sector, research.as_of, values, tuple(dict.fromkeys(warnings)), topics, research.industry, research.business,
        {name: shown(share) for name, share in research.revenue_parts.items()}, research.revenue_year,
        research.headlines, next_earnings,
    )


def _without_topic(name: str) -> str:
    topic, _, rest = name.partition(".")
    return rest if topic in TOPICS else name


def wrong_citations(cited: Sequence[Tuple[str, Decimal]], known: Mapping[str, Decimal], at_least: int) -> List[str]:
    """What is wrong with the values an answer quotes; empty when all of them are real.

    What stands before the name, such as a topic or the ticker, may be wrong or missing. Name and number may not.
    """
    found = []
    different = set()
    for name, value in cited:
        bare = next((b for b in map(_without_topic, known) if name == b or name.endswith(f".{b}")), name)
        different.add(bare)
        if any(_without_topic(other) == bare and shown(value) == number for other, number in known.items()):
            continue
        if name not in known:
            found.append(f"{name} has no number here, use a value that has one")
        else:
            found.append(f"{name} is {known[name]:f}, not {value:f}")
    if len(different) < at_least:
        found.append(f"quote at least {at_least} different values")
    return found


# Lengths of time, years and names such as S&P 500, 5G or 10-K are no claims about a company.
_NOT_A_CLAIM = re.compile(r"S&P\s*500|\b\d+-?[A-Z]+\b|\b(?:19|20)\d\d\b(?![.,]\d)|\d+\s*(?:-\s*\d+\s*)?(?:วัน|เดือน|ปี|ไตรมาส|สัปดาห์)")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _written(text: str) -> List[str]:
    return _NUMBER.findall(_NOT_A_CLAIM.sub(" ", text))


def wrong_numbers(text: str, known: Mapping[str, Decimal], source: str = "") -> List[str]:
    """Numbers in a sentence that are none of the values shown, rounded or not, nor written in the `source`. The
    sentence gives the direction in words, so the sign is left out."""
    # The name of a product may hold a number itself
    names = " ".join(name.partition("_pct.")[2] for name in known)
    sizes = [*(abs(v) for v in known.values()), *(Decimal(n.replace(",", "")) for n in _written(f"{source} {names}"))]
    found = []
    for written in _written(text):
        number = Decimal(written.replace(",", ""))
        step = Decimal(1).scaleb(-len(written.partition(".")[2]))
        # Half a step either way: a last digit of 5 may have been rounded up or down
        if not any(abs(size - number) <= step / 2 for size in sizes):
            found.append(f"{written} in the text is not a value of this stock")
    return found


NO_MOAT = {"moat": "unclear", "moat_from": [], "moat_why": "", "moat_cites": []}


def wrong_moat(size: str, sources: Sequence[str], why: str, cited: Sequence[Tuple[str, Decimal]], card: Card) -> List[str]:
    """What is wrong with a judgement on the advantage of a company over its competitors. It is an opinion, but it
    has to say where the advantage comes from and rest on values of the card. That there is none needs no proof."""
    if size == "unclear":
        return []
    if not card.business:
        return ["moat must be unclear, because nothing is known about the business"]
    known = card.numbers()
    found = [] if why.strip() else ["no moat_why"]
    if size != "none" and not sources:
        found.append("moat_from must say where the moat comes from")
    return [*found, *(f"moat: {p}" for p in (*wrong_citations(cited, known, 0 if size == "none" else 2), *wrong_numbers(why, known, card.business)))]
