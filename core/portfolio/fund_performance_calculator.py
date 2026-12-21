"""Deterministic Decimal calculator for mutual fund performance and risk metrics.

Architecture Layer: core/portfolio/ (Pure Domain — zero framework/adapter/I/O imports).
"""
from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, localcontext
from typing import Dict, List, Optional, Sequence, Tuple

from core.portfolio.fund_performance_models import (
    CurrencySource,
    DataQuality,
    DividendPolicy,
    FundBenchmarkPoint,
    FundCompareDomain,
    FundCompareItemDomain,
    FundNavPoint,
    FundNormalizedPoint,
    FundOverlapItem,
    FundPairwiseCorrelation,
    FundPerformanceDomain,
    FundReturnMetrics,
    FundRiskMetrics,
    FundTimeframe,
    MasterBenchmarkOverlayDomain,
    NavHistoryStatus,
    NavResolutionSource,
)

DEFAULT_RISK_FREE_RATE_PCT = Decimal("2.0")
_ZERO = Decimal("0")
_ONE = Decimal("1")
_HUNDRED = Decimal("100")
_DAYS_PER_YEAR = Decimal("365.25")
_TWO_DP = Decimal("0.01")
_FOUR_DP = Decimal("0.0001")

_DIVIDEND_SUFFIX_RE = re.compile(
    r"(?:-(?:ID|DIV|RD|LD|D)|\((?:ID|DIV|RD|LD|D)\))+$",
    re.IGNORECASE,
)
_USD_SUFFIX_RE = re.compile(r"(?:-USD|\(USD\))$", re.IGNORECASE)

# (lookback_days, tolerance_days)
_TIMEFRAME_CONFIG: Dict[str, Tuple[Optional[int], int]] = {
    "3M": (90, 10),
    "6M": (180, 10),
    "YTD": (None, 31),
    "1Y": (365, 45),
    "3Y": (1095, 45),
    "5Y": (1826, 60),
    "MAX": (None, 0),
}


def _q2(value: Decimal) -> Decimal:
    return value.quantize(_TWO_DP, rounding=ROUND_HALF_UP)


def _q4(value: Decimal) -> Decimal:
    return value.quantize(_FOUR_DP, rounding=ROUND_HALF_UP)


def _pow_decimal(base: Decimal, exponent: Decimal) -> Decimal:
    """Compute base ** exponent in high-precision Decimal (base must be > 0)."""
    with localcontext() as ctx:
        ctx.prec = 34
        return (exponent * base.ln()).exp()


def _normalize_series(raw_series: Sequence[Tuple[str, Decimal]]) -> List[Tuple[date, str, Decimal]]:
    """Deduplicate by YYYY-MM-DD, drop non-positive/invalid values, sort ascending."""
    by_date: Dict[str, Decimal] = {}
    for raw_date, raw_val in raw_series:
        if not raw_date:
            continue
        d_str = str(raw_date).strip()[:10]
        try:
            date.fromisoformat(d_str)
            val = raw_val if isinstance(raw_val, Decimal) else Decimal(str(raw_val))
        except (ValueError, InvalidOperation):
            continue
        if val > _ZERO and val.is_finite():
            by_date[d_str] = val
    return [(date.fromisoformat(d_str), d_str, by_date[d_str]) for d_str in sorted(by_date.keys())]


def classify_dividend_policy(symbol: str, name_th: Optional[str] = None) -> DividendPolicy:
    """Classify dividend policy strictly from fund name first, avoiding bare 'ปันผล' false positives."""
    clean_name = (name_th or "").strip()
    clean_sym = (symbol or "").strip().upper()

    if clean_name:
        if "ไม่จ่ายเงินปันผล" in clean_name or "ไม่จ่ายปันผล" in clean_name:
            return "NON_PAYING"
        if "จ่ายเงินปันผล" in clean_name or "จ่ายปันผล" in clean_name:
            return "PAYING"

    # Strip trailing share-class tags like -A / (A) before checking dividend suffix?
    # Keep direct suffix match per spec (e.g. -D, (D), -ID, -DIV, -RD, -LD).
    has_div_suffix = bool(_DIVIDEND_SUFFIX_RE.search(clean_sym))
    if not clean_name or has_div_suffix or ("ปันผล" in clean_name):
        return "UNKNOWN"
    return "NOT_INDICATED"


def _build_dividend_caveat(policy: DividendPolicy) -> Optional[str]:
    if policy == "PAYING":
        return "กองทุนนี้มีนโยบายจ่ายเงินปันผล ผลตอบแทนที่แสดงคำนวณจากส่วนต่าง NAV เท่านั้น (ไม่รวมเงินปันผล)"
    if policy == "UNKNOWN":
        return "ไม่ทราบนโยบายจ่ายเงินปันผลที่แน่ชัด ผลตอบแทนคำนวณจากส่วนต่าง NAV เท่านั้น (ไม่รวมเงินปันผล)"
    return None


def infer_fund_currency(symbol: str, name_th: Optional[str] = None) -> Tuple[str, CurrencySource]:
    """Infer fund share-class currency from symbol suffix or Thai/English fund name."""
    clean_sym = (symbol or "").strip().upper()
    clean_name = (name_th or "").strip()
    upper_name = clean_name.upper()
    if _USD_SUFFIX_RE.search(clean_sym) or "ดอลลาร์" in clean_name or "USD" in upper_name:
        return "USD", "INFERRED"
    return "THB", "DEFAULT"


def _find_anchor_index(
    series: Sequence[Tuple[date, str, Decimal]],
    target_date: date,
    tolerance_days: int,
) -> Optional[int]:
    """Return index whose date is closest to target_date within tolerance_days (excluding latest point)."""
    if len(series) < 2:
        return None
    target_ord = target_date.toordinal()
    best_idx: Optional[int] = None
    best_diff = tolerance_days + 1
    for idx in range(len(series) - 1):
        diff = abs(series[idx][0].toordinal() - target_ord)
        if diff <= tolerance_days and diff < best_diff:
            best_diff = diff
            best_idx = idx
    return best_idx


def _compute_trailing_return_pct(
    series: Sequence[Tuple[date, str, Decimal]],
    lookback_days: int,
    tolerance_days: int,
    annualize: bool = False,
) -> Optional[Decimal]:
    if len(series) < 2:
        return None
    latest_d, _, latest_v = series[-1]
    target_d = date.fromordinal(latest_d.toordinal() - lookback_days)
    anchor_idx = _find_anchor_index(series, target_d, tolerance_days)
    if anchor_idx is None:
        return None
    anchor_d, _, anchor_v = series[anchor_idx]
    if anchor_v <= _ZERO:
        return None
    span_days = (latest_d - anchor_d).days
    if span_days <= 0:
        return None
    ratio = latest_v / anchor_v
    if annualize:
        exponent = _DAYS_PER_YEAR / Decimal(span_days)
        pct = (_pow_decimal(ratio, exponent) - _ONE) * _HUNDRED
    else:
        pct = (ratio - _ONE) * _HUNDRED
    return _q2(pct)


def _compute_ytd_return_pct(series: Sequence[Tuple[date, str, Decimal]]) -> Optional[Decimal]:
    if len(series) < 2:
        return None
    latest_d, _, latest_v = series[-1]
    prev_year = latest_d.year - 1
    prev_year_end = date(prev_year, 12, 31)
    # Last trading day of the prior year within 31 days of Dec 31.
    best_idx: Optional[int] = None
    for idx in range(len(series) - 2, -1, -1):
        d = series[idx][0]
        if d.year < latest_d.year:
            if (prev_year_end - d).days <= 31:
                best_idx = idx
            break
    if best_idx is None:
        return None
    anchor_v = series[best_idx][2]
    if anchor_v <= _ZERO:
        return None
    return _q2(((latest_v / anchor_v) - _ONE) * _HUNDRED)


def _compute_cagr_pct(
    start_date: date,
    start_val: Decimal,
    end_date: date,
    end_val: Decimal,
    min_span_days: int = 365,
) -> Optional[Decimal]:
    span_days = (end_date - start_date).days
    if span_days < min_span_days or start_val <= _ZERO or end_val <= _ZERO:
        return None
    exponent = _DAYS_PER_YEAR / Decimal(span_days)
    return _q2((_pow_decimal(end_val / start_val, exponent) - _ONE) * _HUNDRED)


def _compute_fixed_horizon_returns(
    full_series: Sequence[Tuple[date, str, Decimal]],
) -> FundReturnMetrics:
    if len(full_series) < 2:
        return FundReturnMetrics()
    first_d, _, first_v = full_series[0]
    last_d, _, last_v = full_series[-1]
    return FundReturnMetrics(
        return_1m_pct=_compute_trailing_return_pct(full_series, 30, 10, annualize=False),
        return_3m_pct=_compute_trailing_return_pct(full_series, 90, 10, annualize=False),
        return_6m_pct=_compute_trailing_return_pct(full_series, 180, 10, annualize=False),
        return_ytd_pct=_compute_ytd_return_pct(full_series),
        return_1y_pct=_compute_trailing_return_pct(full_series, 365, 45, annualize=False),
        cagr_3y_pct=_compute_trailing_return_pct(full_series, 1095, 45, annualize=True),
        cagr_5y_pct=_compute_trailing_return_pct(full_series, 1826, 60, annualize=True),
        since_inception_cagr_pct=_compute_cagr_pct(first_d, first_v, last_d, last_v, min_span_days=365),
    )


def _slice_series_for_timeframe(
    full_series: Sequence[Tuple[date, str, Decimal]],
    timeframe: FundTimeframe,
) -> List[Tuple[date, str, Decimal]]:
    if not full_series or timeframe == "MAX":
        return list(full_series)
    latest_d = full_series[-1][0]
    if timeframe == "YTD":
        # Prefer last trading day of prior year as base; else first day of current year.
        prior_idx: Optional[int] = None
        for idx in range(len(full_series) - 1, -1, -1):
            if full_series[idx][0].year < latest_d.year:
                prior_idx = idx
                break
        if prior_idx is not None:
            return list(full_series[prior_idx:])
        return [item for item in full_series if item[0].year == latest_d.year]

    lookback_days, _ = _TIMEFRAME_CONFIG[timeframe]
    assert lookback_days is not None
    cutoff_ord = latest_d.toordinal() - lookback_days
    cutoff_date = date.fromordinal(cutoff_ord)
    sliced = [item for item in full_series if item[0] >= cutoff_date]
    return sliced if sliced else list(full_series)


def _evaluate_data_quality(
    window_series: Sequence[Tuple[date, str, Decimal]],
    full_series: Sequence[Tuple[date, str, Decimal]],
    timeframe: FundTimeframe,
    min_observations: int,
) -> DataQuality:
    if len(window_series) < min_observations:
        return "INSUFFICIENT"
    if timeframe == "MAX":
        return "FULL"
    latest_d = full_series[-1][0]
    first_d = window_series[0][0]
    if timeframe == "YTD":
        prev_year_end = date(latest_d.year - 1, 12, 31)
        if first_d.year < latest_d.year and (prev_year_end - first_d).days <= 31:
            return "FULL"
        return "LIMITED"

    lookback_days, tolerance_days = _TIMEFRAME_CONFIG[timeframe]
    assert lookback_days is not None
    target_ord = latest_d.toordinal() - lookback_days
    if abs(first_d.toordinal() - target_ord) <= tolerance_days:
        return "FULL"
    return "LIMITED"


def _compute_drawdown_series(
    window_series: Sequence[Tuple[date, str, Decimal]],
) -> Tuple[List[FundNavPoint], Decimal, Optional[str], Optional[str], Optional[int], int, int]:
    """Build full-resolution NAV+drawdown points and extract MDD peak/trough/recovery."""
    if not window_series:
        return [], _ZERO, None, None, None, 0, 0

    points: List[FundNavPoint] = []
    running_peak_val = window_series[0][2]
    running_peak_date = window_series[0][0]
    running_peak_str = window_series[0][1]
    running_peak_idx = 0

    max_dd = _ZERO
    mdd_peak_date: Optional[date] = window_series[0][0]
    mdd_peak_str: Optional[str] = window_series[0][1]
    mdd_peak_idx = 0
    mdd_trough_date: Optional[date] = window_series[0][0]
    mdd_trough_str: Optional[str] = window_series[0][1]
    mdd_trough_idx = 0
    mdd_peak_val = running_peak_val

    for idx, (cur_d, cur_str, cur_v) in enumerate(window_series):
        if cur_v > running_peak_val:
            running_peak_val = cur_v
            running_peak_date = cur_d
            running_peak_str = cur_str
            running_peak_idx = idx
        dd = ((cur_v / running_peak_val) - _ONE) * _HUNDRED if running_peak_val > _ZERO else _ZERO
        points.append(FundNavPoint(date=cur_str, nav=_q4(cur_v), drawdown_pct=_q2(dd)))
        if dd < max_dd:
            max_dd = dd
            mdd_peak_date = running_peak_date
            mdd_peak_str = running_peak_str
            mdd_peak_idx = running_peak_idx
            mdd_trough_date = cur_d
            mdd_trough_str = cur_str
            mdd_trough_idx = idx
            mdd_peak_val = running_peak_val

    recovery_days: Optional[int] = None
    if max_dd < _ZERO and mdd_trough_date is not None:
        for idx in range(mdd_trough_idx + 1, len(window_series)):
            if window_series[idx][2] >= mdd_peak_val:
                recovery_days = (window_series[idx][0] - mdd_trough_date).days
                break
    elif mdd_peak_date is not None:
        recovery_days = 0

    return (
        points,
        _q2(max_dd),
        mdd_peak_str,
        mdd_trough_str,
        recovery_days,
        mdd_peak_idx,
        mdd_trough_idx,
    )


def _compute_annualized_vol_pct(
    window_series: Sequence[Tuple[date, str, Decimal]],
) -> Optional[Decimal]:
    if len(window_series) < 2:
        return None
    returns: List[Decimal] = []
    for idx in range(1, len(window_series)):
        prev_v = window_series[idx - 1][2]
        cur_v = window_series[idx][2]
        if prev_v > _ZERO and cur_v > _ZERO:
            returns.append((cur_v / prev_v) - _ONE)
    n_rets = len(returns)
    if n_rets < 2:
        return None
    with localcontext() as ctx:
        ctx.prec = 34
        mean_r = sum(returns, _ZERO) / Decimal(n_rets)
        var_r = sum(((r - mean_r) ** 2 for r in returns), _ZERO) / Decimal(n_rets - 1)
        span_days = max(1, (window_series[-1][0] - window_series[0][0]).days)
        periods_per_year = (Decimal(n_rets) * _DAYS_PER_YEAR) / Decimal(span_days)
        if periods_per_year < Decimal("12"):
            periods_per_year = Decimal("12")
        elif periods_per_year > Decimal("252"):
            periods_per_year = Decimal("252")
        ann_vol_pct = var_r.sqrt() * periods_per_year.sqrt() * _HUNDRED
    return _q2(ann_vol_pct)


def filter_and_downsample_series(
    points: Sequence[FundNavPoint],
    timeframe: FundTimeframe,
    max_points: int = 260,
    preserve_indices: Sequence[int] = (),
) -> Tuple[FundNavPoint, ...]:
    """Downsample NAV points evenly while keeping first, last, and MDD peak/trough indices."""
    n = len(points)
    if n == 0:
        return ()
    if timeframe in ("3M", "6M", "YTD", "1Y") and n <= max_points:
        return tuple(points)
    if n <= max_points or max_points < 2:
        return tuple(points)

    required = {0, n - 1}
    for idx in preserve_indices:
        if 0 <= idx < n:
            required.add(idx)

    # Sample evenly across the series and union with required indices.
    step = Decimal(n - 1) / Decimal(max_points - 1)
    selected = set(required)
    for k in range(max_points):
        pos = int((step * Decimal(k)).to_integral_value(rounding=ROUND_HALF_UP))
        if 0 <= pos < n:
            selected.add(pos)

    ordered = sorted(selected)
    # If required indices pushed us slightly over max_points, trim non-required interior points.
    if len(ordered) > max_points:
        removable = [idx for idx in ordered if idx not in required]
        excess = len(ordered) - max_points
        if removable and excess > 0:
            drop_set = set()
            drop_step = len(removable) / excess
            for j in range(excess):
                drop_set.add(removable[min(len(removable) - 1, int(j * drop_step))])
            ordered = [idx for idx in ordered if idx not in drop_set]

    return tuple(points[idx] for idx in ordered)


def compute_single_fund_performance(
    symbol: str,
    nav_series: Sequence[Tuple[str, Decimal]],
    *,
    timeframe: FundTimeframe = "3Y",
    name_th: Optional[str] = None,
    resolved_proxy_symbol: Optional[str] = None,
    resolution_source: Optional[NavResolutionSource] = None,
    is_stale: bool = False,
    fetched_at: Optional[str] = None,
    risk_free_rate_pct: Decimal = DEFAULT_RISK_FREE_RATE_PCT,
    min_observations: int = 20,
    max_chart_points: int = 260,
) -> FundPerformanceDomain:
    """Compute complete single-fund performance and risk domain summary."""
    full_series = _normalize_series(nav_series)
    currency, currency_source = infer_fund_currency(symbol, name_th)
    dividend_policy = classify_dividend_policy(symbol, name_th)
    caveat_message_th = _build_dividend_caveat(dividend_policy)

    if not full_series:
        return FundPerformanceDomain(
            symbol=symbol,
            name_th=name_th,
            resolved_proxy_symbol=resolved_proxy_symbol,
            resolution_source=resolution_source,
            latest_nav=None,
            latest_nav_date=None,
            daily_percent_change=None,
            currency=currency,
            currency_source=currency_source,
            timeframe=timeframe,
            effective_start_date=None,
            effective_end_date=None,
            observations=0,
            data_quality="INSUFFICIENT",
            is_stale=is_stale,
            fetched_at=fetched_at,
            return_basis="NAV_PRICE_ONLY",
            dividend_policy=dividend_policy,
            caveat_message_th=caveat_message_th,
            returns=FundReturnMetrics(),
            risk=FundRiskMetrics(risk_free_rate_pct=risk_free_rate_pct),
            nav_series=(),
        )

    latest_d, latest_str, latest_v = full_series[-1]
    daily_pct: Optional[Decimal] = None
    if len(full_series) >= 2 and full_series[-2][2] > _ZERO:
        daily_pct = _q2(((latest_v / full_series[-2][2]) - _ONE) * _HUNDRED)

    # Fixed-horizon trailing returns always computed on the full series.
    returns = _compute_fixed_horizon_returns(full_series)

    # Selected-timeframe window for risk metrics and chart series.
    window_series = _slice_series_for_timeframe(full_series, timeframe)
    observations = len(window_series)
    effective_start_date = window_series[0][1]
    effective_end_date = window_series[-1][1]
    data_quality = _evaluate_data_quality(window_series, full_series, timeframe, min_observations)

    (
        full_points,
        max_dd,
        mdd_peak_str,
        mdd_trough_str,
        recovery_days,
        mdd_peak_idx,
        mdd_trough_idx,
    ) = _compute_drawdown_series(window_series)

    if data_quality == "INSUFFICIENT":
        risk = FundRiskMetrics(risk_free_rate_pct=risk_free_rate_pct)
    else:
        ann_vol_pct = _compute_annualized_vol_pct(window_series)
        sharpe_proxy: Optional[Decimal] = None
        window_span_days = (window_series[-1][0] - window_series[0][0]).days
        if (
            timeframe not in ("3M", "6M", "YTD")
            and window_span_days >= 350
            and ann_vol_pct is not None
            and ann_vol_pct > _ZERO
        ):
            window_cagr = _compute_cagr_pct(
                window_series[0][0],
                window_series[0][2],
                window_series[-1][0],
                window_series[-1][2],
                min_span_days=350,
            )
            if window_cagr is not None:
                sharpe_proxy = _q2((window_cagr - risk_free_rate_pct) / ann_vol_pct)

        risk = FundRiskMetrics(
            annualized_vol_pct=ann_vol_pct,
            max_drawdown_pct=max_dd,
            max_drawdown_peak_date=mdd_peak_str,
            max_drawdown_trough_date=mdd_trough_str,
            recovery_days=recovery_days,
            sharpe_proxy=sharpe_proxy,
            risk_free_rate_pct=risk_free_rate_pct,
        )

    chart_series = filter_and_downsample_series(
        full_points,
        timeframe=timeframe,
        max_points=max_chart_points,
        preserve_indices=(mdd_peak_idx, mdd_trough_idx),
    )

    return FundPerformanceDomain(
        symbol=symbol,
        name_th=name_th,
        resolved_proxy_symbol=resolved_proxy_symbol,
        resolution_source=resolution_source,
        latest_nav=_q4(latest_v),
        latest_nav_date=latest_str,
        daily_percent_change=daily_pct,
        currency=currency,
        currency_source=currency_source,
        timeframe=timeframe,
        effective_start_date=effective_start_date,
        effective_end_date=effective_end_date,
        observations=observations,
        data_quality=data_quality,
        is_stale=is_stale,
        fetched_at=fetched_at,
        return_basis="NAV_PRICE_ONLY",
        dividend_policy=dividend_policy,
        caveat_message_th=caveat_message_th,
        returns=returns,
        risk=risk,
        nav_series=chart_series,
    )


def _resolve_correlation_window(timeframe: FundTimeframe) -> FundTimeframe:
    if timeframe in ("3M", "6M", "YTD"):
        return "1Y"
    return timeframe


def _compute_pearson_decimal(xs: Sequence[Decimal], ys: Sequence[Decimal]) -> Optional[Decimal]:
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    with localcontext() as ctx:
        ctx.prec = 34
        mx = sum(xs, _ZERO) / Decimal(n)
        my = sum(ys, _ZERO) / Decimal(n)
        cov = sum(((x - mx) * (y - my) for x, y in zip(xs, ys)), _ZERO)
        vx = sum(((x - mx) ** 2 for x in xs), _ZERO)
        vy = sum(((y - my) ** 2 for y in ys), _ZERO)
        if vx <= _ZERO or vy <= _ZERO:
            return None
        corr = cov / (vx * vy).sqrt()
        if corr > _ONE:
            corr = _ONE
        elif corr < -_ONE:
            corr = -_ONE
        return _q2(corr)


def compute_weekly_pairwise_correlation(
    series_a: Sequence[Tuple[str, Decimal]],
    series_b: Sequence[Tuple[str, Decimal]],
    *,
    symbol_a: str = "A",
    symbol_b: str = "B",
    window_timeframe: FundTimeframe = "3Y",
    min_weeks: int = 26,
) -> FundPairwiseCorrelation:
    """Compute ISO-week Pearson correlation between two funds using common dates."""
    corr_tf = _resolve_correlation_window(window_timeframe)
    norm_a = _slice_series_for_timeframe(_normalize_series(series_a), corr_tf)
    norm_b = _slice_series_for_timeframe(_normalize_series(series_b), corr_tf)

    map_a = {d_str: val for _, d_str, val in norm_a}
    map_b = {d_str: val for _, d_str, val in norm_b}
    common_dates = sorted(set(map_a.keys()).intersection(map_b.keys()))

    # Keep the last common trading date of each ISO (year, week).
    week_last: Dict[Tuple[int, int], str] = {}
    for d_str in common_dates:
        iso = date.fromisoformat(d_str).isocalendar()
        week_last[(iso[0], iso[1])] = d_str
    weekly_dates = [week_last[k] for k in sorted(week_last.keys())]

    if len(weekly_dates) < 2:
        return FundPairwiseCorrelation(
            symbol_a=symbol_a,
            symbol_b=symbol_b,
            correlation=None,
            common_weeks=0,
            warning_th=f"ข้อมูลรายสัปดาห์ร่วมกันไม่เพียงพอ (มี {len(weekly_dates)} สัปดาห์, ต้องการอย่างน้อย {min_weeks})",
        )

    rets_a: List[Decimal] = []
    rets_b: List[Decimal] = []
    for idx in range(1, len(weekly_dates)):
        prev_d, cur_d = weekly_dates[idx - 1], weekly_dates[idx]
        pa, ca = map_a[prev_d], map_a[cur_d]
        pb, cb = map_b[prev_d], map_b[cur_d]
        if pa > _ZERO and pb > _ZERO:
            rets_a.append((ca / pa) - _ONE)
            rets_b.append((cb / pb) - _ONE)

    common_weeks = len(rets_a)
    if common_weeks < min_weeks:
        return FundPairwiseCorrelation(
            symbol_a=symbol_a,
            symbol_b=symbol_b,
            correlation=None,
            common_weeks=common_weeks,
            warning_th=f"ข้อมูลรายสัปดาห์ร่วมกันไม่เพียงพอ ({common_weeks}/{min_weeks} สัปดาห์)",
        )

    corr = _compute_pearson_decimal(rets_a, rets_b)
    if corr is None:
        return FundPairwiseCorrelation(
            symbol_a=symbol_a,
            symbol_b=symbol_b,
            correlation=None,
            common_weeks=common_weeks,
            warning_th="ไม่สามารถคำนวณสหสัมพันธ์ได้ (ความแปรปรวนเป็นศูนย์)",
        )

    return FundPairwiseCorrelation(
        symbol_a=symbol_a,
        symbol_b=symbol_b,
        correlation=corr,
        common_weeks=common_weeks,
        warning_th=None,
    )


def compute_holdings_overlap(
    constituents_by_symbol: Dict[str, Sequence[Dict[str, object]]],
) -> Tuple[FundOverlapItem, ...]:
    """Identify underlying holdings present in 2+ compared funds and compute min-weight overlap."""
    by_key: Dict[str, Dict[str, object]] = {}
    for sym, holdings in constituents_by_symbol.items():
        for item in holdings:
            raw_ticker = str(item.get("ticker") or "").strip().upper()
            raw_name = str(item.get("name") or "").strip()
            raw_pct = item.get("percent")
            if not raw_name and not raw_ticker:
                continue
            try:
                pct = raw_pct if isinstance(raw_pct, Decimal) else Decimal(str(raw_pct or 0))
            except (InvalidOperation, ValueError):
                continue
            if pct <= _ZERO:
                continue
            key = f"TK:{raw_ticker}" if raw_ticker else f"NM:{raw_name.upper()}"
            bucket = by_key.setdefault(
                key,
                {
                    "name": raw_name or raw_ticker,
                    "ticker": raw_ticker or None,
                    "weights": {},
                },
            )
            weights_dict: Dict[str, Decimal] = bucket["weights"]  # type: ignore[assignment]
            weights_dict[sym] = weights_dict.get(sym, _ZERO) + pct

    overlaps: List[FundOverlapItem] = []
    for bucket in by_key.values():
        weights_dict = bucket["weights"]  # type: ignore[assignment]
        if len(weights_dict) < 2:
            continue
        min_w = min(weights_dict.values())
        overlaps.append(
            FundOverlapItem(
                name=str(bucket["name"]),
                ticker=str(bucket["ticker"]) if bucket["ticker"] else None,
                weights_by_symbol=tuple(sorted((s, _q2(w)) for s, w in weights_dict.items())),
                overlap_weight_pct=_q2(min_w),
            )
        )

    overlaps.sort(key=lambda x: (-x.overlap_weight_pct, x.name))
    return tuple(overlaps)


def _downsample_indices(n: int, max_points: int) -> List[int]:
    if n <= max_points or max_points < 2:
        return list(range(n))
    step = Decimal(n - 1) / Decimal(max_points - 1)
    selected = {0, n - 1}
    for k in range(max_points):
        pos = int((step * Decimal(k)).to_integral_value(rounding=ROUND_HALF_UP))
        if 0 <= pos < n:
            selected.add(pos)
    return sorted(selected)


def compute_multi_fund_comparison(
    fund_inputs: Sequence[Dict[str, object]],
    *,
    timeframe: FundTimeframe = "3Y",
    constituents_by_symbol: Optional[Dict[str, Sequence[Dict[str, object]]]] = None,
    risk_free_rate_pct: Decimal = DEFAULT_RISK_FREE_RATE_PCT,
    min_observations: int = 20,
    min_weeks: int = 26,
    max_chart_points: int = 260,
) -> FundCompareDomain:
    """Compare 2-4 funds using aligned Base-100 series, weekly correlations, and overlap."""
    corr_window = _resolve_correlation_window(timeframe)
    normalized_by_sym: Dict[str, List[Tuple[date, str, Decimal]]] = {}
    usable_syms: List[str] = []
    currencies: set[str] = set()

    for entry in fund_inputs:
        sym = str(entry["symbol"])
        status: NavHistoryStatus = entry["status"]  # type: ignore[assignment]
        name_th = entry.get("name_th") if isinstance(entry.get("name_th"), str) else None
        raw_series: Sequence[Tuple[str, Decimal]] = entry.get("series", ())  # type: ignore[assignment]
        norm = _normalize_series(raw_series)
        normalized_by_sym[sym] = norm
        if status in ("OK", "STALE") and norm:
            usable_syms.append(sym)
            cur, _ = infer_fund_currency(sym, name_th)
            currencies.add(cur)

    # Determine aligned window across usable funds within selected timeframe.
    aligned_start_str: Optional[str] = None
    aligned_end_str: Optional[str] = None
    sliced_by_sym: Dict[str, List[Tuple[date, str, Decimal]]] = {}
    for sym in usable_syms:
        sliced_by_sym[sym] = _slice_series_for_timeframe(normalized_by_sym[sym], timeframe)

    if len(usable_syms) >= 2:
        start_max = max(sliced_by_sym[s][0][0] for s in usable_syms)
        end_min = min(sliced_by_sym[s][-1][0] for s in usable_syms)
        if start_max <= end_min:
            aligned_start_str = start_max.isoformat()
            aligned_end_str = end_min.isoformat()

    # Build aligned Base-100 series (using union of dates in aligned range with forward-fill).
    normalized_points: List[FundNormalizedPoint] = []
    if aligned_start_str and aligned_end_str and len(usable_syms) >= 2:
        start_d = date.fromisoformat(aligned_start_str)
        end_d = date.fromisoformat(aligned_end_str)
        aligned_maps: Dict[str, Dict[str, Decimal]] = {}
        all_dates_set: set[str] = set()
        for sym in usable_syms:
            in_range = [item for item in sliced_by_sym[sym] if start_d <= item[0] <= end_d]
            if not in_range:
                aligned_maps = {}
                break
            m = {d_s: val for _, d_s, val in in_range}
            aligned_maps[sym] = m
            all_dates_set.update(m.keys())

        if aligned_maps and all_dates_set:
            ordered_dates = sorted(all_dates_set)
            last_known: Dict[str, Decimal] = {}
            base_vals: Dict[str, Decimal] = {}
            # Seed base_vals with the first date that has a value on or after aligned start.
            raw_rows: List[Tuple[str, Dict[str, Decimal]]] = []
            for d_s in ordered_dates:
                for sym in usable_syms:
                    val = aligned_maps[sym].get(d_s)
                    if val is not None:
                        last_known[sym] = val
                        if sym not in base_vals and val > _ZERO:
                            base_vals[sym] = val
                if len(last_known) == len(usable_syms) and len(base_vals) == len(usable_syms):
                    raw_rows.append(
                        (
                            d_s,
                            {
                                sym: _q2((last_known[sym] / base_vals[sym]) * _HUNDRED)
                                for sym in usable_syms
                            },
                        )
                    )
            if raw_rows:
                idxs = _downsample_indices(len(raw_rows), max_chart_points)
                for idx in idxs:
                    d_s, val_map = raw_rows[idx]
                    normalized_points.append(
                        FundNormalizedPoint(
                            date=d_s,
                            values=tuple(sorted(val_map.items())),
                        )
                    )

    # Compute per-fund compare items (fixed-horizon returns from full series; risk on aligned window).
    compare_items: List[FundCompareItemDomain] = []
    for entry in fund_inputs:
        sym = str(entry["symbol"])
        status = entry["status"]  # type: ignore[assignment]
        name_th = entry.get("name_th") if isinstance(entry.get("name_th"), str) else None
        resolved_proxy = entry.get("resolved_proxy_symbol")
        resolution_source = entry.get("resolution_source")
        is_stale = bool(entry.get("is_stale", False))
        master_ticker = entry.get("master_fund_ticker")

        cur, _ = infer_fund_currency(sym, name_th)
        policy = classify_dividend_policy(sym, name_th)
        full_norm = normalized_by_sym[sym]

        if status not in ("OK", "STALE") or not full_norm:
            compare_items.append(
                FundCompareItemDomain(
                    symbol=sym,
                    status=status,
                    name_th=name_th,
                    resolved_proxy_symbol=str(resolved_proxy) if resolved_proxy else None,
                    resolution_source=resolution_source,  # type: ignore[arg-type]
                    currency=cur,
                    is_stale=is_stale,
                    dividend_policy=policy,
                    data_quality="INSUFFICIENT",
                    returns=FundReturnMetrics(),
                    risk=FundRiskMetrics(risk_free_rate_pct=risk_free_rate_pct),
                    master_fund_ticker=str(master_ticker) if master_ticker else None,
                )
            )
            continue

        returns = _compute_fixed_horizon_returns(full_norm)
        if aligned_start_str and aligned_end_str:
            sd = date.fromisoformat(aligned_start_str)
            ed = date.fromisoformat(aligned_end_str)
            risk_window = [item for item in full_norm if sd <= item[0] <= ed]
        else:
            risk_window = sliced_by_sym[sym]

        dq = _evaluate_data_quality(risk_window, full_norm, timeframe, min_observations)
        if dq == "INSUFFICIENT":
            risk = FundRiskMetrics(risk_free_rate_pct=risk_free_rate_pct)
        else:
            _, max_dd, mdd_peak, mdd_trough, recovery_days, _, _ = _compute_drawdown_series(risk_window)
            ann_vol = _compute_annualized_vol_pct(risk_window)
            sharpe: Optional[Decimal] = None
            w_span = (risk_window[-1][0] - risk_window[0][0]).days
            if timeframe not in ("3M", "6M", "YTD") and w_span >= 350 and ann_vol and ann_vol > _ZERO:
                w_cagr = _compute_cagr_pct(
                    risk_window[0][0],
                    risk_window[0][2],
                    risk_window[-1][0],
                    risk_window[-1][2],
                    min_span_days=350,
                )
                if w_cagr is not None:
                    sharpe = _q2((w_cagr - risk_free_rate_pct) / ann_vol)
            risk = FundRiskMetrics(
                annualized_vol_pct=ann_vol,
                max_drawdown_pct=max_dd,
                max_drawdown_peak_date=mdd_peak,
                max_drawdown_trough_date=mdd_trough,
                recovery_days=recovery_days,
                sharpe_proxy=sharpe,
                risk_free_rate_pct=risk_free_rate_pct,
            )

        compare_items.append(
            FundCompareItemDomain(
                symbol=sym,
                status=status,
                name_th=name_th,
                resolved_proxy_symbol=str(resolved_proxy) if resolved_proxy else None,
                resolution_source=resolution_source,  # type: ignore[arg-type]
                currency=cur,
                is_stale=is_stale,
                dividend_policy=policy,
                data_quality=dq,
                returns=returns,
                risk=risk,
                master_fund_ticker=str(master_ticker) if master_ticker else None,
            )
        )

    # Weekly pairwise correlations across usable funds.
    correlations: List[FundPairwiseCorrelation] = []
    for i in range(len(usable_syms)):
        for j in range(i + 1, len(usable_syms)):
            sa, sb = usable_syms[i], usable_syms[j]
            raw_a = [(d, v) for _, d, v in normalized_by_sym[sa]]
            raw_b = [(d, v) for _, d, v in normalized_by_sym[sb]]
            correlations.append(
                compute_weekly_pairwise_correlation(
                    raw_a,
                    raw_b,
                    symbol_a=sa,
                    symbol_b=sb,
                    window_timeframe=corr_window,
                    min_weeks=min_weeks,
                )
            )

    overlaps = compute_holdings_overlap(constituents_by_symbol or {})
    currency_warning = (
        "เปรียบเทียบข้ามสกุลเงินในสกุลเดิมของแต่ละกองทุน (ไม่ได้แปลงอัตราแลกเปลี่ยน FX)"
        if len(currencies) > 1
        else None
    )

    return FundCompareDomain(
        timeframe=timeframe,
        correlation_window=corr_window,
        aligned_start_date=aligned_start_str,
        aligned_end_date=aligned_end_str,
        currency_warning_th=currency_warning,
        funds=tuple(compare_items),
        normalized_series=tuple(normalized_points),
        correlations=tuple(correlations),
        overlapping_holdings=overlaps,
    )


def compute_master_benchmark_overlay(
    fund_series: Sequence[Tuple[str, Decimal]],
    master_ticker: str,
    master_series: Sequence[Tuple[str, Decimal]],
    fx_usd_thb_series: Sequence[Tuple[str, Decimal]] = (),
    *,
    fund_currency: str = "THB",
    timeframe: FundTimeframe = "3Y",
    master_name: Optional[str] = None,
    max_fx_lag_days: int = 5,
    min_aligned_points: int = 10,
    max_chart_points: int = 260,
) -> MasterBenchmarkOverlayDomain:
    """Build FX-converted, dividend-adjusted Base-100 overlay comparing a fund vs its master ETF."""
    clean_ticker = (master_ticker or "").strip().upper()
    target_cur = (fund_currency or "THB").strip().upper()
    norm_fund = _normalize_series(fund_series)
    norm_master = _normalize_series(master_series)

    if not norm_fund or not norm_master:
        return MasterBenchmarkOverlayDomain(
            master_ticker=clean_ticker,
            master_name=master_name,
            status="UNAVAILABLE_NO_DATA",
            target_currency=target_cur,
            fx_converted=False,
            price_basis="DIVIDEND_ADJUSTED_CLOSE",
            aligned_start_date=None,
            aligned_end_date=None,
            fund_window_return_pct=None,
            benchmark_window_return_pct=None,
            tracking_difference_pct=None,
            note_th=f"ซ่อนเส้นเทียบกองแม่ {clean_ticker} เนื่องจากไม่มีข้อมูลราคาย้อนหลังเพียงพอ",
            aligned_series=(),
        )

    converted_master: List[Tuple[date, str, Decimal]] = []
    fx_converted = False
    if target_cur == "THB":
        norm_fx = _normalize_series(fx_usd_thb_series)
        if not norm_fx:
            return MasterBenchmarkOverlayDomain(
                master_ticker=clean_ticker,
                master_name=master_name,
                status="UNAVAILABLE_NO_FX",
                target_currency=target_cur,
                fx_converted=False,
                price_basis="DIVIDEND_ADJUSTED_CLOSE",
                aligned_start_date=None,
                aligned_end_date=None,
                fund_window_return_pct=None,
                benchmark_window_return_pct=None,
                tracking_difference_pct=None,
                note_th="ซ่อนเส้นเทียบกองแม่เนื่องจากไม่มีข้อมูลอัตราแลกเปลี่ยน USD/THB รายวัน",
                aligned_series=(),
            )
        fx_idx = 0
        n_fx = len(norm_fx)
        for m_date, m_str, m_price in norm_master:
            while fx_idx + 1 < n_fx and norm_fx[fx_idx + 1][0] <= m_date:
                fx_idx += 1
            fx_date, _, fx_rate = norm_fx[fx_idx]
            if fx_date <= m_date and (m_date - fx_date).days <= max_fx_lag_days and fx_rate > _ZERO:
                converted_master.append((m_date, m_str, m_price * fx_rate))
        if not converted_master:
            return MasterBenchmarkOverlayDomain(
                master_ticker=clean_ticker,
                master_name=master_name,
                status="UNAVAILABLE_NO_FX",
                target_currency=target_cur,
                fx_converted=False,
                price_basis="DIVIDEND_ADJUSTED_CLOSE",
                aligned_start_date=None,
                aligned_end_date=None,
                fund_window_return_pct=None,
                benchmark_window_return_pct=None,
                tracking_difference_pct=None,
                note_th="ซ่อนเส้นเทียบกองแม่เนื่องจากข้อมูลอัตราแลกเปลี่ยน USD/THB รายวันไม่ครอบคลุมช่วงราคา",
                aligned_series=(),
            )
        fx_converted = True
    else:
        converted_master = list(norm_master)

    fund_slice = _slice_series_for_timeframe(norm_fund, timeframe)
    bench_slice = _slice_series_for_timeframe(converted_master, timeframe)

    start_d = max(fund_slice[0][0], bench_slice[0][0])
    end_d = min(fund_slice[-1][0], bench_slice[-1][0])
    if start_d > end_d:
        return MasterBenchmarkOverlayDomain(
            master_ticker=clean_ticker,
            master_name=master_name,
            status="UNAVAILABLE_NO_DATA",
            target_currency=target_cur,
            fx_converted=fx_converted,
            price_basis="DIVIDEND_ADJUSTED_CLOSE",
            aligned_start_date=None,
            aligned_end_date=None,
            fund_window_return_pct=None,
            benchmark_window_return_pct=None,
            tracking_difference_pct=None,
            note_th=f"ซ่อนเส้นเทียบกองแม่ {clean_ticker} เนื่องจากไม่มีช่วงวันที่ทับซ้อนกัน",
            aligned_series=(),
        )

    fund_map = {d_s: v for d_obj, d_s, v in fund_slice if start_d <= d_obj <= end_d}
    bench_map = {d_s: v for d_obj, d_s, v in bench_slice if start_d <= d_obj <= end_d}
    all_dates = sorted(set(fund_map.keys()).union(bench_map.keys()))

    last_f: Optional[Decimal] = None
    last_b: Optional[Decimal] = None
    base_f: Optional[Decimal] = None
    base_b: Optional[Decimal] = None
    raw_rows: List[Tuple[str, Decimal, Decimal]] = []

    for d_s in all_dates:
        fv = fund_map.get(d_s)
        bv = bench_map.get(d_s)
        if fv is not None and fv > _ZERO:
            last_f = fv
            if base_f is None:
                base_f = fv
        if bv is not None and bv > _ZERO:
            last_b = bv
            if base_b is None:
                base_b = bv
        if last_f is not None and last_b is not None and base_f is not None and base_b is not None:
            raw_rows.append(
                (
                    d_s,
                    _q2((last_f / base_f) * _HUNDRED),
                    _q2((last_b / base_b) * _HUNDRED),
                )
            )

    if len(raw_rows) < min_aligned_points or base_f is None or base_b is None:
        return MasterBenchmarkOverlayDomain(
            master_ticker=clean_ticker,
            master_name=master_name,
            status="UNAVAILABLE_NO_DATA",
            target_currency=target_cur,
            fx_converted=fx_converted,
            price_basis="DIVIDEND_ADJUSTED_CLOSE",
            aligned_start_date=None,
            aligned_end_date=None,
            fund_window_return_pct=None,
            benchmark_window_return_pct=None,
            tracking_difference_pct=None,
            note_th=f"ซ่อนเส้นเทียบกองแม่ {clean_ticker} เนื่องจากจำนวนวันที่ทับซ้อนกันน้อยเกินไป",
            aligned_series=(),
        )

    fund_ret = _q2(raw_rows[-1][1] - _HUNDRED)
    bench_ret = _q2(raw_rows[-1][2] - _HUNDRED)
    tracking_diff = _q2(fund_ret - bench_ret)
    idxs = _downsample_indices(len(raw_rows), max_chart_points)
    aligned_pts = tuple(
        FundBenchmarkPoint(date=raw_rows[i][0], fund_base100=raw_rows[i][1], benchmark_base100=raw_rows[i][2])
        for i in idxs
    )

    note = (
        f"เทียบกับ {clean_ticker} (ราคาปรับปันผลแล้ว และแปลงเป็น {target_cur} ด้วยอัตราแลกเปลี่ยน USD/THB รายวัน) "
        "— ส่วนต่างรวมผลค่าธรรมเนียม, FX hedging และเวลาบันทึก NAV ที่เหลื่อมกัน"
        if fx_converted
        else f"เทียบกับ {clean_ticker} (ราคาปรับปันผลแล้ว สกุล {target_cur})"
    )

    return MasterBenchmarkOverlayDomain(
        master_ticker=clean_ticker,
        master_name=master_name,
        status="AVAILABLE",
        target_currency=target_cur,
        fx_converted=fx_converted,
        price_basis="DIVIDEND_ADJUSTED_CLOSE",
        aligned_start_date=raw_rows[0][0],
        aligned_end_date=raw_rows[-1][0],
        fund_window_return_pct=fund_ret,
        benchmark_window_return_pct=bench_ret,
        tracking_difference_pct=tracking_diff,
        note_th=note,
        aligned_series=aligned_pts,
    )

