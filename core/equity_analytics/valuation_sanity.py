"""Valuation sanity checks: flag model outputs that disagree with the company's own cash flows,
the solver's bounds, the analyst consensus or the second DCF engine, and say which root cause
each disagreement points to.

Architecture Layer: core/equity_analytics (pure domain).
Strict Pure Python — no numpy, pandas, pydantic, sqlite3, or API imports.

The checks are review signals, not verdicts: each finding carries the measured value and the
threshold so a reader can judge it. Thresholds live in ``SanityThresholds`` and can be tuned in
one place.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from typing import List, Literal, Optional, Tuple

RootCause = Literal["model_fit", "cash_conversion", "dual_model", "policy", "data", "review"]
Severity = Literal["high", "medium", "low"]

ROOT_CAUSE_LABELS_TH = {
    "model_fit": "โมเดลไม่เหมาะกับธุรกิจ",
    "cash_conversion": "กำไรไม่ตรงเงินสด",
    "dual_model": "DCF สองตัวขัดกัน",
    "policy": "นโยบาย (terminal growth / ERP)",
    "data": "ข้อมูลหรือการจัดกลุ่ม",
    "review": "ควรตรวจเอง",
}

_ONE = Decimal("1")
_HUNDRED = Decimal("100")
_Q2 = Decimal("0.01")


@dataclass(frozen=True)
class SanityThresholds:
    """Review thresholds; a value outside the band raises a finding."""

    fcf_anchor_low: Decimal = Decimal("0.6")      # C1: projected year-1 FCF / actual TTM FCF
    fcf_anchor_high: Decimal = Decimal("1.5")
    solver_ceiling_pct: Decimal = Decimal("59.5")  # C2: implied growth at the +60 % bound
    solver_floor_pct: Decimal = Decimal("-19.5")   # C2: implied growth at the -20 % bound
    cash_conversion_high: Decimal = Decimal("1.3")  # C3: sum FCF / sum NOPAT over reported years
    consensus_gap_pct: Decimal = Decimal("40")      # C4: |12M target / consensus - 1|
    consensus_min_analysts: int = 5
    dual_model_gap_pct: Decimal = Decimal("50")     # C5: |generic base / reverse today - 1|
    terminal_value_share_pct: Decimal = Decimal("85")  # C6
    extreme_upside_pct: Decimal = Decimal("60")     # C7: |12M upside|


DEFAULT_THRESHOLDS = SanityThresholds()


@dataclass(frozen=True)
class HistoricalYear:
    ebit: Decimal
    fcf: Decimal


@dataclass(frozen=True)
class ValuationSnapshot:
    """Model outputs and the actuals they are checked against, for one ticker."""

    ticker: str
    is_lender: bool = False
    archetype: Optional[str] = None
    price: Optional[Decimal] = None
    reverse_status: Optional[str] = None
    solver_status: Optional[str] = None
    implied_growth_pct: Optional[Decimal] = None
    intrinsic_today: Optional[Decimal] = None
    target_12m: Optional[Decimal] = None
    upside_12m_pct: Optional[Decimal] = None
    projected_fcf_year1: Optional[Decimal] = None
    actual_ttm_fcf: Optional[Decimal] = None
    tax_rate: Optional[Decimal] = None
    history: Tuple[HistoricalYear, ...] = ()
    model_nopat_ttm: Optional[Decimal] = None  # NOPAT on the margin basis the model projects from
    consensus_target: Optional[Decimal] = None
    analyst_count: Optional[int] = None
    generic_base_target: Optional[Decimal] = None
    terminal_value_share_pct: Optional[Decimal] = None


@dataclass(frozen=True)
class SanityFinding:
    check_id: str
    severity: Severity
    root_cause: RootCause
    value: Optional[Decimal]
    threshold: str
    message: str


@dataclass(frozen=True)
class ValuationSanityReport:
    ticker: str
    findings: Tuple[SanityFinding, ...] = field(default_factory=tuple)

    @property
    def root_causes(self) -> Tuple[RootCause, ...]:
        seen: List[RootCause] = []
        for f in self.findings:
            if f.root_cause not in seen:
                seen.append(f.root_cause)
        return tuple(seen)

    @property
    def check_ids(self) -> Tuple[str, ...]:
        return tuple(f.check_id for f in self.findings)


def _ratio(numerator: Optional[Decimal], denominator: Optional[Decimal]) -> Optional[Decimal]:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def _gap_pct(value: Optional[Decimal], anchor: Optional[Decimal]) -> Optional[Decimal]:
    """|value / anchor - 1| in percent, or None when either side is missing or the anchor is not positive."""
    if value is None or anchor is None or anchor <= 0:
        return None
    return (abs(value / anchor - _ONE) * _HUNDRED).quantize(_Q2, rounding=ROUND_HALF_UP)


def historical_cash_conversion(history: Tuple[HistoricalYear, ...], tax_rate: Optional[Decimal]) -> Optional[Decimal]:
    """sum(FCF) / sum(NOPAT) over the reported years; None with fewer than two years or NOPAT <= 0."""
    if len(history) < 2 or tax_rate is None:
        return None
    nopat = sum((h.ebit * (_ONE - tax_rate) for h in history), Decimal("0"))
    if nopat <= 0:
        return None
    fcf = sum((h.fcf for h in history), Decimal("0"))
    return (fcf / nopat).quantize(_Q2, rounding=ROUND_HALF_UP)


def evaluate_valuation(snapshot: ValuationSnapshot, thresholds: SanityThresholds = DEFAULT_THRESHOLDS) -> ValuationSanityReport:
    """Run checks C1-C8 on one snapshot."""
    t = thresholds
    findings: List[SanityFinding] = []
    has_model = snapshot.reverse_status == "available" and snapshot.intrinsic_today is not None

    # C8: no valuation for a business the FCFF model should cover.
    if not has_model:
        if not snapshot.is_lender:
            findings.append(SanityFinding(
                "C8", "high", "data", None, "reverse DCF available",
                f"ไม่มี Reverse DCF (status={snapshot.reverse_status}) ทั้งที่ไม่ใช่ธุรกิจปล่อยกู้",
            ))
        return ValuationSanityReport(snapshot.ticker, tuple(findings))

    # C1: year-1 projected FCF vs what the company generates today.
    fcf_ratio = _ratio(snapshot.projected_fcf_year1, snapshot.actual_ttm_fcf)
    if fcf_ratio is not None and snapshot.actual_ttm_fcf is not None and snapshot.actual_ttm_fcf > 0:
        fcf_ratio = fcf_ratio.quantize(_Q2, rounding=ROUND_HALF_UP)
        if fcf_ratio < t.fcf_anchor_low or fcf_ratio > t.fcf_anchor_high:
            findings.append(SanityFinding(
                "C1", "high", "cash_conversion", fcf_ratio, f"{t.fcf_anchor_low}-{t.fcf_anchor_high}x",
                f"FCF ปีแรกที่ประมาณได้เป็น {fcf_ratio} เท่าของ FCF จริง (TTM)",
            ))
    elif (
        snapshot.actual_ttm_fcf is not None and snapshot.actual_ttm_fcf <= 0
        and snapshot.projected_fcf_year1 is not None and snapshot.projected_fcf_year1 > 0
    ):
        # No ratio exists, but a positive year-1 FCF against negative cash today is the same gap.
        findings.append(SanityFinding(
            "C1", "high", "cash_conversion", None, "FCF จริง > 0 หรือ FCF ปีแรก <= 0",
            "FCF จริง (TTM) ติดลบหรือเป็นศูนย์ แต่โมเดลประมาณ FCF ปีแรกเป็นบวก",
        ))

    # C2: the implied-growth solver hit its search bound, so no growth level explains the price.
    g = snapshot.implied_growth_pct
    at_bound = snapshot.solver_status == "bounded_extreme" or (
        g is not None and (g >= t.solver_ceiling_pct or g <= t.solver_floor_pct)
    )
    if at_bound:
        findings.append(SanityFinding(
            "C2", "high", "model_fit", g, f"{t.solver_floor_pct}% < g < {t.solver_ceiling_pct}%",
            f"Implied growth ชนกรอบ solver ({g}%): โมเดลอธิบายราคาตลาดไม่ได้",
        ))

    # C3: free cash flow well above the NOPAT the model projects from means its earnings base
    # understates cash earnings (acquired-intangible amortisation, deferred revenue, SBC). With the
    # model's own TTM NOPAT this compares like for like; older captures fall back to reported years.
    conversion = None
    if snapshot.model_nopat_ttm is not None and snapshot.model_nopat_ttm > 0 and snapshot.actual_ttm_fcf is not None:
        conversion = (snapshot.actual_ttm_fcf / snapshot.model_nopat_ttm).quantize(_Q2, rounding=ROUND_HALF_UP)
        basis = "TTM ของโมเดล"
    else:
        conversion = historical_cash_conversion(snapshot.history, snapshot.tax_rate)
        basis = "ย้อนหลัง"
    if conversion is not None and conversion > t.cash_conversion_high:
        findings.append(SanityFinding(
            "C3", "medium", "cash_conversion", conversion, f"<= {t.cash_conversion_high}x",
            f"FCF เป็น {conversion} เท่าของ NOPAT ({basis}): ฐานกำไรต่ำกว่าเงินสดที่ทำได้จริง",
        ))

    # C4: far from a well-covered consensus target.
    if (snapshot.analyst_count or 0) >= t.consensus_min_analysts:
        gap = _gap_pct(snapshot.target_12m, snapshot.consensus_target)
        if gap is not None and gap > t.consensus_gap_pct:
            findings.append(SanityFinding(
                "C4", "medium", "review", gap, f"<= {t.consensus_gap_pct}%",
                f"เป้า 12M ห่างจาก consensus ({snapshot.analyst_count} คน) {gap}%",
            ))

    # C5: the two DCF engines disagree.
    dual_gap = _gap_pct(snapshot.generic_base_target, snapshot.intrinsic_today)
    if dual_gap is not None and dual_gap > t.dual_model_gap_pct:
        findings.append(SanityFinding(
            "C5", "medium", "dual_model", dual_gap, f"<= {t.dual_model_gap_pct}%",
            f"Generic DCF ต่างจาก Reverse DCF {dual_gap}%",
        ))

    # C6: value rests almost entirely on the terminal year.
    tv = snapshot.terminal_value_share_pct
    if tv is not None and tv > t.terminal_value_share_pct:
        findings.append(SanityFinding(
            "C6", "low", "policy", tv, f"<= {t.terminal_value_share_pct}%",
            f"Terminal value คิดเป็น {tv}% ของ EV",
        ))

    # C7: an extreme call deserves a manual look whatever caused it.
    up = snapshot.upside_12m_pct
    if up is not None and abs(up) > t.extreme_upside_pct:
        findings.append(SanityFinding(
            "C7", "low", "review", up, f"|upside| <= {t.extreme_upside_pct}%",
            f"Upside 12M {up}% สุดโต่ง",
        ))

    return ValuationSanityReport(snapshot.ticker, tuple(findings))
