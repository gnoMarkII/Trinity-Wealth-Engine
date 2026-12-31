"""The three pillars of a region: growth, inflation and monetary conditions, and the regime they make together."""
from dataclasses import dataclass, field
from typing import Optional

from schemas.macro_schemas import EconomicState


@dataclass
class Pillars:
    """Scores of one region; None means there was not enough data, and data_gaps says of what."""
    growth: Optional[float] = None
    inflation: Optional[float] = None
    monetary: Optional[float] = None
    data_gaps: list[str] = field(default_factory=list)


def _determine_economic_state(growth_score: Optional[float], inflation_score: Optional[float]) -> str:
    """Determine economic regime based on Growth and Inflation momentum scores.

    Fail-closed policy: If either growth or inflation score is missing (None),
    the state is strictly UNKNOWN.
    Growth == 0 or Inflation Score == 0 => TRANSITION (mixed signals pick no quadrant)
    Growth > 0 => Expansion, Growth < 0 => Contraction
    Inflation Score > 0 => Low inflation, Inflation Score < 0 => High inflation
    """
    if growth_score is None or inflation_score is None:
        return EconomicState.UNKNOWN.value

    # Weighted blends can land a float hair off zero.
    if abs(growth_score) < 1e-9 or abs(inflation_score) < 1e-9:
        return EconomicState.TRANSITION.value
    if growth_score > 0 and inflation_score > 0:
        return EconomicState.GOLDILOCKS.value
    elif growth_score > 0:
        return EconomicState.REFLATION.value
    elif inflation_score < 0:
        return EconomicState.STAGFLATION.value
    else:
        return EconomicState.RECESSION.value


def score_momentum(metric: dict, is_inverse: bool = False) -> Optional[float]:
    """Half a point against the moving average, half against the last reading."""
    val = metric.get("val")
    ma = metric.get("ma")
    prev = metric.get("prev")
    if val is None or ma is None or prev is None:
        return None  # Insufficient history for momentum calculation

    score = 0.0
    if val > ma:
        score += 0.5 if not is_inverse else -0.5
    elif val < ma:
        score -= 0.5 if not is_inverse else -0.5

    if val > prev:
        score += 0.5 if not is_inverse else -0.5
    elif val < prev:
        score -= 0.5 if not is_inverse else -0.5
    return score


def thailand_pillars(gdp: dict | None, mpi: dict | None, cpi: dict | None, policy_rate: dict | None) -> Pillars:
    data_gaps: list[str] = []
    # 1. Growth: Real GDP YoY required, corroborated by OIE MPI YoY if present
    m_gdp = score_momentum(gdp) if gdp else None
    m_mpi = score_momentum(mpi) if mpi else None

    if m_gdp is not None and m_mpi is not None:
        final_growth = (m_gdp * 0.4) + (m_mpi * 0.6)
    elif m_gdp is not None:
        final_growth = m_gdp
    else:
        final_growth = None
        data_gaps.append("Thailand Growth (สศช. Real GDP)")

    # 2. Inflation: Headline CPI YoY required, Core CPI diagnostic
    m_cpi = score_momentum(cpi, is_inverse=True) if cpi else None
    final_inflation = m_cpi
    if final_inflation is None:
        data_gaps.append("Thailand Inflation (สนค. Headline CPI)")

    # 3. Monetary: real-rate proxy, Policy Rate - Headline CPI YoY
    if policy_rate is not None:
        if cpi is not None and cpi["val"] < 30.0:
            real_rate = policy_rate["val"] - cpi["val"]
            if real_rate > 1.0:
                monetary_score = -1.0
            elif real_rate <= 0.0:
                monetary_score = 1.0
            else:
                monetary_score = 0.0
        else:
            monetary_score = None
            data_gaps.append(
                f"Thailand Monetary: อัตราดอกเบี้ยนโยบายพร้อมใช้งาน ({policy_rate['val']:.2f}%) แต่ขาด Headline CPI เพื่อคำนวณอัตราดอกเบี้ยจริง (Real Policy Rate)"
            )
    else:
        monetary_score = None
        data_gaps.append("Thailand Monetary (ธปท. Policy Rate / Yield Curve)")
    return Pillars(final_growth, final_inflation, monetary_score, data_gaps)


def _growth(indpro: dict | None, lagging: tuple[tuple[dict | None, bool], ...]) -> Optional[float]:
    """Production leads (60%); GDP, retail sales and unemployment follow (40%)."""
    growth_pmi_score = score_momentum(indpro) if indpro is not None else None
    lag_score = 0.0
    lag_count = 0
    for metric, is_inverse in lagging:
        if metric is not None:
            s = score_momentum(metric, is_inverse=is_inverse)
            if s is not None:
                lag_score += s
                lag_count += 1

    if growth_pmi_score is None and lag_count == 0:
        return None
    if growth_pmi_score is not None and lag_count == 0:
        return growth_pmi_score
    if growth_pmi_score is None and lag_count > 0:
        return lag_score / lag_count
    return (growth_pmi_score * 0.6) + ((lag_score / lag_count) * 0.4)


def _inflation(cpi: dict | None, pce: dict | None) -> Optional[float]:
    inf_score = 0.0
    inf_count = 0
    for inf_metric in [cpi, pce]:
        if inf_metric is not None:
            s = score_momentum(inf_metric, is_inverse=True)
            if s is not None:
                inf_score += s
                inf_count += 1
    return inf_score / inf_count if inf_count else None


def _monetary(fed: dict | None, spread: dict | None, inf_candidate: dict | None) -> Optional[float]:
    monetary_score = 0.0
    mon_count = 0
    if fed is not None and inf_candidate is not None:
        if inf_candidate["val"] < 30.0:
            real_rate = fed["val"] - inf_candidate["val"]
            if real_rate > 1.0:
                monetary_score -= 1.0
            elif real_rate <= 0.0:
                monetary_score += 1.0
            mon_count += 1
    if spread is not None:
        if spread["val"] < 0:
            monetary_score -= 1.0
        else:
            monetary_score += 1.0
        mon_count += 1
    return monetary_score / mon_count if mon_count else None


def general_pillars(
    region: str, *, indpro: dict | None, gdp: dict | None, retail: dict | None, unemp: dict | None,
    cpi: dict | None, pce: dict | None, fed: dict | None, spread: dict | None,
) -> Pillars:
    """United States, Euro Area and every other region."""
    data_gaps: list[str] = []
    final_growth = _growth(indpro, ((gdp, False), (retail, False), (unemp, True)))
    final_inflation = _inflation(cpi, pce)
    monetary_score = _monetary(fed, spread, pce or cpi)
    if final_growth is None:
        data_gaps.append(f"{region} Growth (GDP/IP/Retail/Unemployment)")
    if final_inflation is None:
        data_gaps.append(f"{region} Inflation (CPI/PCE)")
    if monetary_score is None:
        data_gaps.append(f"{region} Monetary (Policy Rate/Yield Curve)")
    return Pillars(final_growth, final_inflation, monetary_score, data_gaps)


def coverage_and_confidence(pillars: Pillars) -> tuple[str, float, float]:
    """Regime, share of pillars that have data, and how far to trust it."""
    coverage = round((3 - len(pillars.data_gaps)) / 3.0, 2)
    state = _determine_economic_state(pillars.growth, pillars.inflation)
    if state == EconomicState.UNKNOWN.value or coverage < 0.5:
        confidence = 0.0
    else:
        confidence = round(0.5 + (coverage * 0.4), 2)
    return state, coverage, confidence
