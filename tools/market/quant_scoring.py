"""Deterministic Value/Quality/Momentum scoring — normalize ตัวเลขดิบเป็นคะแนน 0-100 ด้วยสูตรตายตัว

ห้าม LLM คำนวณคะแนนพวกนี้เองเด็ดขาด (กฎ 4.2/4.6/Final Doctrine ข้อ 3) — ทุกฟังก์ชันในไฟล์นี้
รับตัวเลขดิบจาก yfinance/financial_autopsy แล้ว Return คะแนนที่ deterministic 100%
"""
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Tuple

from langsmith import traceable


def _linear_score(value: Optional[float], best: float, worst: float) -> Optional[float]:
    """แปลง value เป็นคะแนน 0-100 เชิงเส้น — value เท่ากับ best = 100, worst = 0, ค่ากลาง interpolate

    ถ้า best < worst แปลว่า 'ค่ายิ่งต่ำยิ่งดี' (เช่น P/E, Volatility)
    ถ้า best > worst แปลว่า 'ค่ายิ่งสูงยิ่งดี' (เช่น ROE, Profit Margin)
    """
    if value is None:
        return None
    if best <= worst:
        if value <= best:
            return 100.0
        if value >= worst:
            return 0.0
        return 100.0 * (worst - value) / (worst - best)
    else:
        if value >= best:
            return 100.0
        if value <= worst:
            return 0.0
        return 100.0 * (value - worst) / (best - worst)


def _avg_sub_scores(sub_scores: list[float]) -> Optional[float]:
    if not sub_scores:
        return None
    return round(sum(sub_scores) / len(sub_scores), 1)


# SET trades on ~14x forward earnings vs ~22x for the S&P 500 (book ~1.3x vs ~4x), so US bands
# make every Thai stock look cheap. Thai bands are the US bands scaled to the local market level.
TH_EARNINGS_MULTIPLE_SCALE = 0.65  # P/E and EV/EBITDA
TH_BOOK_MULTIPLE_SCALE = 0.60  # P/B


@traceable(run_type="parser")
def compute_value_score(
    pe: Optional[float],
    pb: Optional[float] = None,
    ev_ebitda: Optional[float] = None,
    sector: Optional[str] = None,
    market: str = "US",
) -> Tuple[Optional[float], Optional[str]]:
    """Normalize P/E (หลัก) + P/B + EV/EBITDA (เสริม) เป็นคะแนน 0-100 — P/E ต่ำ = ถูก = คะแนนสูง
    
    รองรับการปรับเกณฑ์ตามธรรมชาติอุตสาหกรรม (sector-adjusted valuation bands):
    - Tech / Semi / Software / Healthcare: P/E: 15..50, P/B: 2..10, EV/EBITDA: 12..30
    - Financial Services / Banks / Insurance: P/E: 7..18, P/B: 0.7..2.2 (ข้าม EV/EBITDA)
    - Energy / Basic Materials / Cyclicals: P/E: 6..18, P/B: 0.8..2.5, EV/EBITDA: 4..10
    - Default / General: P/E: 10..40, P/B: 1..5, EV/EBITDA: 8..20
    - market="TH" (เฉพาะช่วง General และ Tech/Health): คูณ TH_EARNINGS_MULTIPLE_SCALE (P/E, EV/EBITDA) / TH_BOOK_MULTIPLE_SCALE (P/B)

    Returns:
        (score, flag) — flag ไม่ใช่ None เมื่อข้อมูลไม่พอ/ผิดปกติ เช่น
        'negative_earnings:pe_undefined' ถ้า P/E<=0 (บริษัทขาดทุน — ห้ามตีความว่า 'ถูก')
    """
    if pe is not None and pe <= 0:
        return None, "negative_earnings:pe_undefined"

    san_sec = (sector or "").strip().lower()
    sub_scores = []

    # Financial and energy/cyclical bands are already set at low, value-sector multiples that SET
    # names trade near; only the general and growth bands carry the US market premium.
    scale_for_th = True
    if any(k in san_sec for k in ("tech", "software", "semi", "hardware", "health")):
        pe_best, pe_worst = 15.0, 50.0
        pb_best, pb_worst = 2.0, 10.0
        ev_best, ev_worst = 12.0, 30.0
        use_ev = True
    elif any(k in san_sec for k in ("financial", "bank", "insurance")):
        pe_best, pe_worst = 7.0, 18.0
        pb_best, pb_worst = 0.7, 2.2
        ev_best, ev_worst = 0.0, 0.0
        use_ev = False
        scale_for_th = False
    elif any(k in san_sec for k in ("energy", "oil", "gas", "basic material", "cyclical", "mining")):
        pe_best, pe_worst = 6.0, 18.0
        pb_best, pb_worst = 0.8, 2.5
        ev_best, ev_worst = 4.0, 10.0
        use_ev = True
        scale_for_th = False
    else:
        pe_best, pe_worst = 10.0, 40.0
        pb_best, pb_worst = 1.0, 5.0
        ev_best, ev_worst = 8.0, 20.0
        use_ev = True

    if market == "TH" and scale_for_th:
        pe_best, pe_worst = pe_best * TH_EARNINGS_MULTIPLE_SCALE, pe_worst * TH_EARNINGS_MULTIPLE_SCALE
        ev_best, ev_worst = ev_best * TH_EARNINGS_MULTIPLE_SCALE, ev_worst * TH_EARNINGS_MULTIPLE_SCALE
        pb_best, pb_worst = pb_best * TH_BOOK_MULTIPLE_SCALE, pb_worst * TH_BOOK_MULTIPLE_SCALE

    if pe is not None:
        s = _linear_score(pe, best=pe_best, worst=pe_worst)
        if s is not None:
            sub_scores.append(s)
    if pb is not None and pb > 0:
        s = _linear_score(pb, best=pb_best, worst=pb_worst)
        if s is not None:
            sub_scores.append(s)
    if use_ev and ev_ebitda is not None and ev_ebitda > 0:
        s = _linear_score(ev_ebitda, best=ev_best, worst=ev_worst)
        if s is not None:
            sub_scores.append(s)

    score = _avg_sub_scores(sub_scores)
    if score is None:
        return None, "missing_valuation_metrics"
    return score, None


@traceable(run_type="parser")
def compute_net_shareholder_yield(
    dividend_yield_pct: Optional[float],
    latest_shares: Optional[float],
    prev_shares: Optional[float],
) -> Tuple[Optional[float], Optional[float], Optional[str]]:
    """Calculates Net Shareholder Yield = Dividend Yield + Net Buyback Yield (reduction in shares).

    Formula:
        net_buyback_yield_pct = round(((prev_shares - latest_shares) / prev_shares) * 100.0, 2)
        net_shareholder_yield_pct = round((dividend_yield_pct or 0.0) + (net_buyback_yield_pct or 0.0), 2)

    If dilution exceeds 3% (net_buyback_yield_pct < -3.0), flags 'share_dilution_risk:capital_allocation'.
    """
    flag: Optional[str] = None
    net_buyback: Optional[float] = None
    if latest_shares is not None and prev_shares is not None and prev_shares > 0 and latest_shares > 0:
        net_buyback = round(((prev_shares - latest_shares) / prev_shares) * 100.0, 2)
        if net_buyback < -3.0:
            flag = "share_dilution_risk:capital_allocation"

    if dividend_yield_pct is None and net_buyback is None:
        return None, None, None

    div_component = dividend_yield_pct if dividend_yield_pct is not None else 0.0
    buyback_component = net_buyback if net_buyback is not None else 0.0
    net_shareholder_yield = round(div_component + buyback_component, 2)
    return net_buyback, net_shareholder_yield, flag


@traceable(run_type="parser")
def compute_quality_score(
    roe_pct: Optional[float],
    profit_margin_pct: Optional[float] = None,
    fcf_debt_ratio: Optional[float] = None,
) -> Tuple[Optional[float], Optional[str]]:
    """Normalize ROE + Profit Margin + FCF/Debt เป็นคะแนน 0-100 — ยิ่งสูงยิ่งมีคุณภาพดี

    Threshold: ROE>=20% → 100, <=5% → 0 | Profit Margin>=20% → 100, <=0% → 0 | FCF/Debt>=0.5x → 100, <=0 → 0
    """
    sub_scores = []
    if roe_pct is not None:
        s = _linear_score(roe_pct, best=20, worst=5)
        if s is not None:
            sub_scores.append(s)
    if profit_margin_pct is not None:
        s = _linear_score(profit_margin_pct, best=20, worst=0)
        if s is not None:
            sub_scores.append(s)
    if fcf_debt_ratio is not None:
        s = _linear_score(fcf_debt_ratio, best=0.5, worst=0.0)
        if s is not None:
            sub_scores.append(s)

    score = _avg_sub_scores(sub_scores)
    if score is None:
        return None, "missing_quality_metrics"
    return score, None


def _rsi_momentum_score(rsi: float) -> float:
    """Trend strength from RSI that peaks at 55-65 and fades in overbought territory."""
    if rsi <= 30.0:
        return 0.0
    if rsi < 55.0:
        return round((rsi - 30.0) / 25.0 * 100.0, 2)
    if rsi <= 65.0:
        return 100.0
    if rsi < 80.0:
        return round(100.0 - (rsi - 65.0) / 15.0 * 50.0, 2)
    return 50.0


@traceable(run_type="parser")
def compute_momentum_score(
    rsi_14: Optional[float],
    macd_signal: Optional[str] = None,
    ma50_vs_ma200: Optional[str] = None,
) -> Tuple[Optional[float], Optional[str]]:
    """Normalize RSI(14) + MACD signal + MA50/MA200 cross เป็นคะแนน 0-100

    หมายเหตุสำคัญ (ต้องส่งต่อให้ narrative LLM ทราบเสมอ): คะแนนนี้วัด 'ความแรงของโมเมนตัม
    ขาขึ้นเชิงเทคนิค' (momentum-chasing view) ไม่ใช่คำแนะนำซื้อ/ขาย — RSI>70 ตาม technical
    analysis convention ทั่วไปหมายถึง Overbought (ราคาขึ้นเร็ว เสี่ยงปรับฐาน) ไม่ใช่ 'สัญญาณซื้อ'
    momentum_score สูงจึงอาจหมายถึงทั้ง 'ขาขึ้นแข็งแกร่ง' และ 'เสี่ยง overbought' พร้อมกัน

    RSI: <=30 → 0, ขึ้นเชิงเส้นถึง 100 ที่ 55-65 (โมเมนตัมแข็งแต่ยังไม่ overbought), แล้วลดลงเหลือ
    50 ที่ RSI >= 80 — ไม่ให้รางวัลเต็มกับภาวะ overbought | MACD bullish → 100, bearish → 0
    | MA50/MA200: ma50_above_ma200 (หรือ golden_cross เดิม) → 100, ma50_below_ma200 (death_cross) → 0, อื่นๆ → 50
    """
    # Guard: หากไม่มีทั้ง RSI และ MACD (มีเพียง MA Cross โดดๆ จาก summary info ซึ่งไม่พอสะท้อน technical momentum)
    # ให้ถือว่าข้อมูลไม่เพียงพอ เพื่อไม่ให้เกิดคะแนน false 100.0 หรือ false 0.0
    if rsi_14 is None and macd_signal is None:
        return None, "insufficient_technical_data:momentum"

    sub_scores = []
    if rsi_14 is not None:
        sub_scores.append(_rsi_momentum_score(rsi_14))
    if macd_signal is not None:
        sub_scores.append(100.0 if macd_signal == "bullish" else 0.0)
    if ma50_vs_ma200 is not None:
        if ma50_vs_ma200 in ("ma50_above_ma200", "golden_cross"):
            sub_scores.append(100.0)
        elif ma50_vs_ma200 in ("ma50_below_ma200", "death_cross"):
            sub_scores.append(0.0)
        else:
            sub_scores.append(50.0)

    score = _avg_sub_scores(sub_scores)
    if score is None:
        return None, "missing_momentum_inputs"
    return score, None


@traceable(run_type="parser")
def compute_price_target_outlook(
    current_price: Optional[float],
    target_mean: Optional[float] = None,
    target_high: Optional[float] = None,
    target_low: Optional[float] = None,
) -> Tuple[Optional[float], Optional[float]]:
    """คำนวณ upside_pct จากราคาเป้าเฉลี่ย (target_mean) และ downside_pct จากเป้าต่ำสุด (target_low)

    ไม่ใช้ target_high เป็น upside: เป้าสูงสุดมาจากนักวิเคราะห์คนเดียวที่มองบวกที่สุด
    ไม่ใช่ความเห็นรวมของตลาด (target_high คงไว้ใน signature เพื่อความเข้ากันได้ของผู้เรียก)

    คืน (None, None) ถ้าไม่มี current_price หรือไม่มี target price เลย (พบบ่อยกับหุ้นไทยใน yfinance)
    """
    if current_price is None or current_price <= 0:
        return None, None

    upside_pct = None
    if target_mean is not None:
        upside_pct = round((target_mean - current_price) / current_price * 100, 2)

    downside_pct = None
    if target_low is not None:
        downside_pct = round((target_low - current_price) / current_price * 100, 2)

    return upside_pct, downside_pct


@traceable(run_type="parser")
def compute_growth_score(
    revenue_growth_yoy_pct: Optional[float],
    net_income_growth_yoy_pct: Optional[float] = None,
) -> Tuple[Optional[float], Optional[str]]:
    """Normalize Revenue Growth YoY (หลัก) + Net Income Growth YoY (เสริม, weight 2:1) เป็นคะแนน 0-100

    Threshold: Revenue Growth >=20% → 100, <=-10% → 0 (เชิงเส้น) — Net Income ใช้ threshold เดียวกัน
    ถ้ามีทั้งคู่ ให้น้ำหนัก Revenue:NetIncome = 2:1 (Revenue เป็นตัวชี้วัดหลักที่ Volatile น้อยกว่า)
    """
    if revenue_growth_yoy_pct is None:
        return None, "missing_growth_data:growth"

    rev_score = _linear_score(revenue_growth_yoy_pct, best=20, worst=-10)
    if net_income_growth_yoy_pct is not None:
        ni_score = _linear_score(net_income_growth_yoy_pct, best=20, worst=-10)
        score = round((rev_score * 2 + ni_score) / 3, 1)
    else:
        score = round(rev_score, 1)
    return score, None


@traceable(run_type="parser")
def compute_dividend_score(
    dividend_yield_pct: Optional[float],
    payout_ratio_pct: Optional[float] = None,
) -> Tuple[Optional[float], Optional[str]]:
    """Normalize Dividend Yield เป็นคะแนน 0-100 — Threshold: Yield>=5% → 100, 0% → 0 (เชิงเส้น)

    หมายเหตุสำคัญ (ต้องส่งต่อให้ narrative LLM ทราบเสมอ): Yield สูงผิดปกติอาจเป็น 'Value Trap' —
    ราคาหุ้นร่วงหนักทำให้ yield (=dividend/price) พุ่งสูงลวงตา ไม่ใช่สัญญาณบวกเสมอไป ต้องพิจารณา
    ร่วมกับ payout_ratio และ momentum/value score เสมอ ห้ามตีความ yield สูง = น่าลงทุน โดยลำพัง

    Payout Ratio >=100% (จ่ายเกินกำไร) หรือ <0% (ผิดปกติ) → แนบ flag เตือนแต่ยังคำนวณคะแนนจาก yield
    ตามปกติ (ไม่ null คะแนนทิ้ง) เพื่อให้ downstream เห็นทั้งตัวเลขและคำเตือนพร้อมกัน
    """
    if dividend_yield_pct is None:
        return None, "missing_dividend_data:dividend"

    score = round(_linear_score(dividend_yield_pct, best=5, worst=0), 1)
    if payout_ratio_pct is not None and (payout_ratio_pct >= 100 or payout_ratio_pct < 0):
        return score, "unsustainable_payout:dividend"
    return score, None


@traceable(run_type="parser")
def compute_solvency_score(
    de_ratio_pct: Optional[float],
    current_ratio: Optional[float] = None,
) -> Tuple[Optional[float], Optional[str]]:
    """Normalize D/E Ratio + Current Ratio เป็นคะแนน 0-100 — Risk Gate แยกต่างหาก ไม่รวมใน Composite Score

    de_ratio_pct: ต้องเป็นค่าที่มาจาก yfinance `debtToEquity` ตรงๆ (สเกล % แบบเดียวกับที่
    tools/market/fundamentals.py ใช้แสดงผล เช่น 150.0 = หนี้ 1.5 เท่าของทุน) — ห้ามหาร/คูณ 100 เพิ่ม

    Threshold: D/E<=50% → 100, >=300% → 0 (เชิงเส้น) | Current Ratio>=2.0x → 100, <=0.5x → 0

    คะแนนต่ำกว่า 30 จะแนบ flag 'high_leverage_risk:solvency' เพื่อเตือนความเสี่ยง leverage ชัดเจน
    ถึงแม้คะแนนนี้จะไม่ถูกรวมเข้า Composite Score (เป็น risk indicator แยก ไม่ใช่ return driver)
    """
    sub_scores = []
    if de_ratio_pct is not None:
        s = _linear_score(de_ratio_pct, best=50, worst=300)
        if s is not None:
            sub_scores.append(s)
    if current_ratio is not None:
        s = _linear_score(current_ratio, best=2.0, worst=0.5)
        if s is not None:
            sub_scores.append(s)

    score = _avg_sub_scores(sub_scores)
    if score is None:
        return None, "missing_solvency_data:solvency"
    if score < 30:
        return score, "high_leverage_risk:solvency"
    return score, None


@traceable(run_type="parser")
def compute_trading_liquidity(
    avg_volume: Optional[float],
    avg_volume_10d: Optional[float],
    current_price: Optional[float],
    market: str,
) -> Tuple[Optional[float], Optional[str]]:
    """คำนวณ ADTV (Average Daily Trading Value) สกุลเงินท้องถิ่น — ไม่ใช่คะแนน 0-100

    ใช้ avg_volume_10d (สดกว่า) ก่อน fallback ไป avg_volume (เฉลี่ย 3 เดือน) ถ้าไม่มี
    ผลลัพธ์เป็นสกุลท้องถิ่นตาม market (THB สำหรับ TH, USD สำหรับ US) — ไม่ได้แปลงข้ามสกุล
    ห้ามเปรียบเทียบ ADTV ข้าม market โดยตรงโดยไม่แปลง FX ก่อน

    Threshold low_liquidity: US < 1,000,000 USD | TH < 5,000,000 THB
    """
    volume = avg_volume_10d if avg_volume_10d is not None else avg_volume
    if volume is None or current_price is None or current_price <= 0:
        return None, "missing_liquidity_data:liquidity"

    adtv = round(volume * current_price, 2)
    threshold = 5_000_000 if market == "TH" else 1_000_000
    if adtv < threshold:
        return adtv, "low_liquidity:liquidity"
    return adtv, None


_COMPOSITE_WEIGHTS_DEC: Dict[str, Decimal] = {
    "value": Decimal("0.25"),
    "quality": Decimal("0.25"),
    "growth": Decimal("0.25"),
    "momentum": Decimal("0.15"),
    "dividend": Decimal("0.10"),
}
_COMPOSITE_WEIGHTS = {k: float(v) for k, v in _COMPOSITE_WEIGHTS_DEC.items()}


def _to_finite_decimal(val: Optional[float], label: str) -> Optional[Decimal]:
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError(f"{label} must be numeric, not bool")
    try:
        dec = val if isinstance(val, Decimal) else Decimal(str(val))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError(f"invalid decimal for {label}: {val!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"{label} must be finite, got {val!r}")
    return dec


def _compute_composite_canonical(
    value_score: Optional[float],
    quality_score: Optional[float],
    growth_score: Optional[float],
    momentum_score: Optional[float],
    dividend_score: Optional[float],
) -> Tuple[Optional[Decimal], Dict[str, Decimal], Dict[str, Decimal], int]:
    """Canonical Decimal composite & waterfall math (rounds only at output boundaries)."""
    raw_scores = {
        "value": value_score,
        "quality": quality_score,
        "growth": growth_score,
        "momentum": momentum_score,
        "dividend": dividend_score,
    }
    available: Dict[str, Decimal] = {}
    for k, v in raw_scores.items():
        dec = _to_finite_decimal(v, f"{k}_score")
        if dec is not None:
            available[k] = dec

    if len(available) < 2:
        return None, {}, {}, len(available)

    total_weight = sum((_COMPOSITE_WEIGHTS_DEC[k] for k in available), Decimal("0"))
    exact_composite = sum(
        (v * _COMPOSITE_WEIGHTS_DEC[k] for k, v in available.items()),
        Decimal("0"),
    ) / total_weight
    composite_rounded = exact_composite.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)

    norm_weights = {
        k: ((_COMPOSITE_WEIGHTS_DEC[k] / total_weight) * Decimal("100")).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
        for k in available
    }
    contributions = {
        k: ((v * _COMPOSITE_WEIGHTS_DEC[k]) / total_weight).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
        for k, v in available.items()
    }
    return composite_rounded, norm_weights, contributions, len(available)


@traceable(run_type="parser")
def compute_composite_score(
    value_score: Optional[float],
    quality_score: Optional[float],
    growth_score: Optional[float],
    momentum_score: Optional[float],
    dividend_score: Optional[float],
) -> Tuple[Optional[float], Optional[str]]:
    """Weighted Composite Score (0-100) — Value 25% / Quality 25% / Growth 25% / Momentum 15% / Dividend 10%

    Solvency ไม่รวมในสูตรนี้โดยตั้งใจ — ดู compute_solvency_score docstring (เป็น Risk Gate แยก
    ไม่ใช่ Return Driver การผสมรวมกับคะแนนบวกจะบดบังความเสี่ยง leverage ที่ควรเห็นชัดแยกต่างหาก)

    ข้ามมิติที่เป็น None แล้ว re-normalize weight ที่เหลือ (ไม่บังคับให้มีครบทุกมิติ)
    ถ้ามีข้อมูลไม่ถึง 2 มิติ → None พร้อม flag (ไม่น่าเชื่อถือพอจะสรุปเป็นคะแนนเดียว)
    """
    composite_rounded, _, _, available_count = _compute_composite_canonical(
        value_score=value_score,
        quality_score=quality_score,
        growth_score=growth_score,
        momentum_score=momentum_score,
        dividend_score=dividend_score,
    )
    if composite_rounded is None or available_count < 2:
        return None, "insufficient_dimensions:composite"

    return float(composite_rounded), None


@traceable(run_type="parser")
def compute_composite_score_waterfall(
    value_score: Optional[float],
    quality_score: Optional[float],
    growth_score: Optional[float],
    momentum_score: Optional[float],
    dividend_score: Optional[float],
) -> Dict[str, Any]:
    """Calculates deterministic sub-pillar point contributions to the composite score.

    Uses the identical canonical Decimal calculation as compute_composite_score(), rounding
    only at output and returning explicit rounding reconciliation metadata.
    """
    composite_rounded, norm_weights, contributions_dec, available_count = _compute_composite_canonical(
        value_score=value_score,
        quality_score=quality_score,
        growth_score=growth_score,
        momentum_score=momentum_score,
        dividend_score=dividend_score,
    )
    if composite_rounded is None or available_count < 2:
        return {
            "composite_score": None,
            "base_weight_normalized_pct": {},
            "pillar_contributions": {},
            "pillar_contributions_sum": None,
            "rounding_reconciliation_delta": None,
            "available_dimensions_count": available_count,
        }

    contrib_sum_dec = sum(contributions_dec.values(), Decimal("0.00"))
    reconciliation_delta_dec = (composite_rounded - contrib_sum_dec).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )

    return {
        "composite_score": float(composite_rounded),
        "base_weight_normalized_pct": {k: float(v) for k, v in norm_weights.items()},
        "pillar_contributions": {k: float(v) for k, v in contributions_dec.items()},
        "pillar_contributions_sum": float(contrib_sum_dec),
        "rounding_reconciliation_delta": float(reconciliation_delta_dec),
        "available_dimensions_count": available_count,
    }


@traceable(run_type="parser")
def compute_fcf_quality_score(
    fcf_yield_pct: Optional[float],
    ocf_to_net_income: Optional[float] = None,
) -> Tuple[Optional[float], Optional[str]]:
    """Normalize FCF Yield % (หลัก) + OCF/NetIncome (คุณภาพกำไร) เป็นคะแนน 0-100
    Threshold: FCF Yield >= 6% -> 100, <= 0% -> 0 | OCF/NI >= 1.2 -> 100, <= 0.5 -> 0
    """
    sub_scores = []
    if fcf_yield_pct is not None:
        s = _linear_score(fcf_yield_pct, best=6.0, worst=0.0)
        if s is not None:
            sub_scores.append(s)
    if ocf_to_net_income is not None:
        s = _linear_score(ocf_to_net_income, best=1.2, worst=0.5)
        if s is not None:
            sub_scores.append(s)

    score = _avg_sub_scores(sub_scores)
    if score is None:
        return None, "missing_fcf_quality_data:fcf_quality"
    return score, None


@traceable(run_type="parser")
def compute_debt_quality_score(
    interest_coverage: Optional[float],
    net_debt_ebitda: Optional[float] = None,
) -> Tuple[Optional[float], Optional[str]]:
    """Normalize Interest Coverage + Net Debt / EBITDA เป็น Risk Score 0-100
    Threshold: Interest Coverage >= 5.0x -> 100, <= 1.5x -> 0 | Net Debt/EBITDA <= 1.5x -> 100, >= 4.0x -> 0
    """
    sub_scores = []
    if interest_coverage is not None:
        s = _linear_score(interest_coverage, best=5.0, worst=1.5)
        if s is not None:
            sub_scores.append(s)
    if net_debt_ebitda is not None:
        s = _linear_score(net_debt_ebitda, best=1.5, worst=4.0)
        if s is not None:
            sub_scores.append(s)

    score = _avg_sub_scores(sub_scores)
    if score is None:
        return None, "missing_debt_quality_data:debt_quality"
    flag = "high_debt_risk:debt_quality" if score < 30 else None
    return score, flag
