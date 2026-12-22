"""Deterministic Decimal calculator for mutual fund performance and risk metrics.

Architecture Layer: core/portfolio/ (Pure Domain — zero framework/adapter/I/O imports).
"""
from __future__ import annotations

import re
from calendar import monthrange
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, localcontext
from typing import Dict, List, Optional, Sequence, Tuple

from core.portfolio.fund_performance_models import (
    CurrencySource,
    DataQuality,
    DividendDataQuality,
    DividendPolicy,
    FundBenchmarkPoint,
    FundCompareDomain,
    FundCompareItemDomain,
    FundFacts,
    FundNavPoint,
    FundNormalizedPoint,
    FundOverlapItem,
    FundPairwiseCorrelation,
    FundPerformanceDomain,
    FundReturnMetrics,
    FundReturnSeries,
    FundRiskMetrics,
    FundTimeframe,
    FxHedgingPolicy,
    MasterBenchmarkOverlayDomain,
    NavHistoryStatus,
    NavResolutionSource,
    ReturnBasis,
)

DEFAULT_RISK_FREE_RATE_PCT = Decimal("2.0")
_ZERO = Decimal("0")
_ONE = Decimal("1")
_HUNDRED = Decimal("100")
_DAYS_PER_YEAR = Decimal("365.25")
_TWO_DP = Decimal("0.01")
_FOUR_DP = Decimal("0.0001")

_USD_SUFFIX_RE = re.compile(r"(?:-USD|\(USD\))$", re.IGNORECASE)

# Calendar-month lookback per timeframe (YTD and MAX are resolved separately).
_TIMEFRAME_MONTHS: Dict[str, int] = {"3M": 3, "6M": 6, "1Y": 12, "3Y": 36, "5Y": 60}
# How old the last NAV on or before a target date may be (covers long public holidays).
_MAX_ANCHOR_AGE_DAYS = 14

_DUPLICATE_DIVIDEND_WINDOW_DAYS = 7
_ANNUAL_RETURN_TOLERANCE_PCT = Decimal("0.5")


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
    """Classify dividend policy from an explicit statement in the fund name, else UNKNOWN."""
    clean_name = (name_th or "").strip()
    if "ไม่จ่ายเงินปันผล" in clean_name or "ไม่จ่ายปันผล" in clean_name:
        return "NON_PAYING"
    if "จ่ายเงินปันผล" in clean_name or "จ่ายปันผล" in clean_name:
        return "PAYING"
    return "UNKNOWN"


def _resolve_dividend_policy(
    symbol: str, name_th: Optional[str], facts: Optional[FundFacts]
) -> DividendPolicy:
    """Prefer actual distributions, then the provider's stated policy, then the fund name."""
    if facts is not None:
        if facts.dividends:
            return "PAYING"
        if facts.dividend_policy is not None:
            return facts.dividend_policy
    return classify_dividend_policy(symbol, name_th)


def _resolve_currency(
    symbol: str, name_th: Optional[str], facts: Optional[FundFacts]
) -> Tuple[str, CurrencySource]:
    if facts is not None and facts.currency:
        return facts.currency.strip().upper(), "PROVIDER"
    return infer_fund_currency(symbol, name_th)


def _build_dividend_caveat(policy: DividendPolicy, returns: FundReturnSeries) -> Optional[str]:
    if returns.return_basis == "NAV_PRICE_ONLY":
        if policy == "NON_PAYING":
            return None
        return "ไม่สามารถดึงประวัติเงินปันผลได้ ผลตอบแทนคำนวณจากส่วนต่าง NAV เท่านั้น (ไม่รวมเงินปันผล)"
    if returns.dividend_data_quality == "PARTIAL":
        reasons: List[str] = []
        if returns.mismatched_years:
            years = ", ".join(str(y) for y in returns.mismatched_years)
            reasons.append(f"ผลตอบแทนปี {years} ไม่ตรงกับแหล่งอ้างอิง")
        if returns.removed_duplicate_dates:
            dates = ", ".join(returns.removed_duplicate_dates)
            reasons.append(f"ตัดรายการปันผลที่น่าจะซ้ำ ({dates})")
        return "ข้อมูลเงินปันผลอาจไม่ครบหรือคลาดเคลื่อน: " + "; ".join(reasons)
    if policy == "PAYING":
        return "ผลตอบแทนรวมเงินปันผลแล้ว โดยสมมติว่านำปันผลก่อนหักภาษีไปลงทุนต่อที่ NAV วัน XD"
    return None


def _remove_duplicate_dividends(
    nav: Sequence[Tuple[date, str, Decimal]],
    dividends: Sequence[Tuple[date, str, Decimal]],
) -> Tuple[List[Tuple[date, str, Decimal]], Tuple[str, ...]]:
    """Drop a repeated distribution only when NAV went ex-dividend on exactly one of the two dates."""

    def went_ex(xd: date, cash: Decimal) -> bool:
        for idx in range(1, len(nav)):
            if nav[idx][0] >= xd:
                prev_v = nav[idx - 1][2]
                return nav[idx][2] - prev_v <= -cash / Decimal("2")
        return False

    kept: List[Tuple[date, str, Decimal]] = []
    removed: List[str] = []
    for item in dividends:
        prev = kept[-1] if kept else None
        if (
            prev is not None
            and prev[2] == item[2]
            and (item[0] - prev[0]).days <= _DUPLICATE_DIVIDEND_WINDOW_DAYS
        ):
            prev_ex, item_ex = went_ex(prev[0], prev[2]), went_ex(item[0], item[2])
            if prev_ex and not item_ex:
                removed.append(item[1])
                continue
            if item_ex and not prev_ex:
                removed.append(prev[1])
                kept[-1] = item
                continue
        kept.append(item)
    return kept, tuple(removed)


def _find_mismatched_years(
    series: Sequence[Tuple[date, str, Decimal]],
    annual_returns_pct: Sequence[Tuple[int, Decimal]],
) -> Tuple[int, ...]:
    """List completed calendar years whose return disagrees with the provider's published figure."""
    year_end: Dict[int, Decimal] = {}
    for d, _, val in series:
        year_end[d.year] = val
    last_year = series[-1][0].year
    out: List[int] = []
    for year, reference in annual_returns_pct:
        if year >= last_year or year not in year_end or year - 1 not in year_end:
            continue
        actual = ((year_end[year] / year_end[year - 1]) - _ONE) * _HUNDRED
        if abs(actual - reference) > _ANNUAL_RETURN_TOLERANCE_PCT:
            out.append(year)
    return tuple(sorted(out))


def build_fund_return_series(
    nav_series: Sequence[Tuple[str, Decimal]],
    facts: Optional[FundFacts] = None,
) -> FundReturnSeries:
    """Build a total-return series by reinvesting distributions at the ex-date NAV.

    Falls back to the plain NAV series, labelled NAV_PRICE_ONLY, when distributions are unknown.
    """
    nav = _normalize_series(nav_series)
    plain = tuple((d_str, val) for _, d_str, val in nav)
    if not nav or facts is None or facts.dividends is None:
        return FundReturnSeries(
            series=plain, return_basis="NAV_PRICE_ONLY", dividend_data_quality="UNAVAILABLE"
        )

    cash_by_date = [
        (d, d_str, cash)
        for d, d_str, cash in sorted(
            (date.fromisoformat(xd[:10]), xd[:10], cash) for xd, cash in facts.dividends if cash > _ZERO
        )
        if d > nav[0][0]
    ]
    kept, removed = _remove_duplicate_dividends(nav, cash_by_date)

    units = _ONE
    pending = 0
    total: List[Tuple[date, str, Decimal]] = []
    for d, d_str, val in nav:
        while pending < len(kept) and kept[pending][0] <= d:
            units *= _ONE + kept[pending][2] / val
            pending += 1
        total.append((d, d_str, val * units))

    mismatched = _find_mismatched_years(total, facts.annual_returns_pct)
    quality: DividendDataQuality = "PARTIAL" if (mismatched or removed) else "COMPLETE"
    return FundReturnSeries(
        series=tuple((d_str, val) for _, d_str, val in total),
        return_basis="TOTAL_RETURN",
        dividend_data_quality=quality,
        removed_duplicate_dates=removed,
        mismatched_years=mismatched,
    )


def infer_fund_currency(symbol: str, name_th: Optional[str] = None) -> Tuple[str, CurrencySource]:
    """Infer fund share-class currency from symbol suffix or Thai/English fund name."""
    clean_sym = (symbol or "").strip().upper()
    clean_name = (name_th or "").strip()
    upper_name = clean_name.upper()
    if _USD_SUFFIX_RE.search(clean_sym) or "ดอลลาร์" in clean_name or "USD" in upper_name:
        return "USD", "INFERRED"
    return "THB", "DEFAULT"


def _shift_months(anchor: date, months: int) -> date:
    """Return the same calendar day ``months`` earlier, clamped to that month's last day."""
    year, month0 = divmod(anchor.year * 12 + anchor.month - 1 - months, 12)
    month = month0 + 1
    return date(year, month, min(anchor.day, monthrange(year, month)[1]))


def _window_target(latest: date, timeframe: FundTimeframe) -> Optional[date]:
    """Return the calendar start date of a timeframe (None for MAX)."""
    if timeframe == "MAX":
        return None
    if timeframe == "YTD":
        return date(latest.year - 1, 12, 31)
    return _shift_months(latest, _TIMEFRAME_MONTHS[timeframe])


def _find_anchor_index(
    series: Sequence[Tuple[date, str, Decimal]],
    target_date: date,
) -> Optional[int]:
    """Return the last index on or before target_date, or None when history does not reach it."""
    best_idx: Optional[int] = None
    for idx, item in enumerate(series):
        if item[0] > target_date:
            break
        best_idx = idx
    if best_idx is None or (target_date - series[best_idx][0]).days > _MAX_ANCHOR_AGE_DAYS:
        return None
    return best_idx


def _compute_return_since_pct(
    series: Sequence[Tuple[date, str, Decimal]],
    target_date: date,
    annualize_years: Optional[int] = None,
) -> Optional[Decimal]:
    anchor_idx = _find_anchor_index(series, target_date)
    if anchor_idx is None or anchor_idx >= len(series) - 1:
        return None
    ratio = series[-1][2] / series[anchor_idx][2]
    if annualize_years is not None:
        ratio = _pow_decimal(ratio, _ONE / Decimal(annualize_years))
    return _q2((ratio - _ONE) * _HUNDRED)


def compute_trailing_1y_return_pct(raw_series: Sequence[Tuple[str, Decimal]]) -> Optional[Decimal]:
    """Return the 1Y return of a (YYYY-MM-DD, value) series.

    The window opens at the last value on or before the same calendar day one year earlier;
    None when history does not reach that day.
    """
    series = _normalize_series(raw_series)
    if not series:
        return None
    return _compute_return_since_pct(series, _shift_months(series[-1][0], 12))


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

    def since(months: int, years: Optional[int] = None) -> Optional[Decimal]:
        return _compute_return_since_pct(full_series, _shift_months(last_d, months), years)

    return FundReturnMetrics(
        return_1m_pct=since(1),
        return_3m_pct=since(3),
        return_6m_pct=since(6),
        return_ytd_pct=_compute_return_since_pct(full_series, date(last_d.year - 1, 12, 31)),
        return_1y_pct=since(12),
        cagr_3y_pct=since(36, years=3),
        cagr_5y_pct=since(60, years=5),
        since_inception_cagr_pct=_compute_cagr_pct(first_d, first_v, last_d, last_v, min_span_days=365),
    )


def _slice_series_for_timeframe(
    full_series: Sequence[Tuple[date, str, Decimal]],
    timeframe: FundTimeframe,
) -> List[Tuple[date, str, Decimal]]:
    """Slice from the last point on or before the timeframe start (same base as trailing returns)."""
    if not full_series:
        return []
    target = _window_target(full_series[-1][0], timeframe)
    if target is None:
        return list(full_series)
    anchor_idx = _find_anchor_index(full_series, target)
    if anchor_idx is not None:
        return list(full_series[anchor_idx:])
    return [item for item in full_series if item[0] >= target]


def _slice_between(
    series: Sequence[Tuple[date, str, Decimal]],
    start: date,
    end: date,
) -> List[Tuple[date, str, Decimal]]:
    """Slice [start, end], keeping the last earlier point when the series has none on start."""
    in_range = [item for item in series if start <= item[0] <= end]
    if not in_range or in_range[0][0] > start:
        anchor_idx = _find_anchor_index(series, start)
        if anchor_idx is not None:
            in_range.insert(0, series[anchor_idx])
    return in_range


def _align_series(
    series_by_key: Dict[str, Sequence[Tuple[date, str, Decimal]]],
    timeframe: FundTimeframe,
) -> Dict[str, List[Tuple[date, str, Decimal]]]:
    """Cut every series to one common end and start date; empty when they never overlap."""
    common_end = min(items[-1][0] for items in series_by_key.values())
    sliced: Dict[str, List[Tuple[date, str, Decimal]]] = {}
    for key, items in series_by_key.items():
        window = _slice_series_for_timeframe([i for i in items if i[0] <= common_end], timeframe)
        if not window:
            return {}
        sliced[key] = window
    common_start = max(window[0][0] for window in sliced.values())
    aligned = {key: _slice_between(window, common_start, common_end) for key, window in sliced.items()}
    return aligned if all(aligned.values()) else {}


def _build_base100_rows(
    aligned: Dict[str, List[Tuple[date, str, Decimal]]],
) -> List[Tuple[str, Dict[str, Decimal]]]:
    """Forward-fill aligned windows onto their union of dates, rebased to 100 at the common start."""
    common_start = max(window[0][0] for window in aligned.values())
    maps = {key: {d_str: val for _, d_str, val in window} for key, window in aligned.items()}
    base = {key: window[0][2] for key, window in aligned.items()}
    last_known = dict(base)
    rows: List[Tuple[str, Dict[str, Decimal]]] = []
    for d_str in sorted({d_s for window in aligned.values() for d, d_s, _ in window if d >= common_start}):
        for key, by_date in maps.items():
            if d_str in by_date:
                last_known[key] = by_date[d_str]
        rows.append((d_str, {key: _q2(last_known[key] / base[key] * _HUNDRED) for key in aligned}))
    return rows


def _evaluate_data_quality(
    window_series: Sequence[Tuple[date, str, Decimal]],
    timeframe: FundTimeframe,
    min_observations: int,
) -> DataQuality:
    if len(window_series) < min_observations:
        return "INSUFFICIENT"
    target = _window_target(window_series[-1][0], timeframe)
    if target is None or window_series[0][0] <= target:
        return "FULL"
    return "LIMITED"


def _compute_drawdown_series(
    window_series: Sequence[Tuple[date, str, Decimal]],
    nav_by_date: Dict[str, Decimal],
) -> Tuple[List[FundNavPoint], Decimal, Optional[str], Optional[str], Optional[int], int, int]:
    """Build NAV points with return-series drawdown and extract MDD peak/trough/recovery."""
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
        points.append(FundNavPoint(date=cur_str, nav=_q4(nav_by_date[cur_str]), drawdown_pct=_q2(dd)))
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
    facts: Optional[FundFacts] = None,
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
    full_nav = _normalize_series(nav_series)
    return_series = build_fund_return_series(nav_series, facts)
    currency, currency_source = _resolve_currency(symbol, name_th, facts)
    dividend_policy = _resolve_dividend_policy(symbol, name_th, facts)
    caveat_message_th = _build_dividend_caveat(dividend_policy, return_series)

    if not full_nav:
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
            return_basis=return_series.return_basis,
            dividend_data_quality=return_series.dividend_data_quality,
            dividend_policy=dividend_policy,
            caveat_message_th=caveat_message_th,
            returns=FundReturnMetrics(),
            risk=FundRiskMetrics(risk_free_rate_pct=risk_free_rate_pct),
            nav_series=(),
        )

    _, latest_str, latest_v = full_nav[-1]
    daily_pct: Optional[Decimal] = None
    if len(full_nav) >= 2:
        daily_pct = _q2(((latest_v / full_nav[-2][2]) - _ONE) * _HUNDRED)
    full_series = _normalize_series(return_series.series)

    # Fixed-horizon trailing returns always computed on the full series.
    returns = _compute_fixed_horizon_returns(full_series)

    # Selected-timeframe window for risk metrics and chart series.
    window_series = _slice_series_for_timeframe(full_series, timeframe)
    observations = len(window_series)
    effective_start_date = window_series[0][1]
    effective_end_date = window_series[-1][1]
    data_quality = _evaluate_data_quality(window_series, timeframe, min_observations)

    (
        full_points,
        max_dd,
        mdd_peak_str,
        mdd_trough_str,
        recovery_days,
        mdd_peak_idx,
        mdd_trough_idx,
    ) = _compute_drawdown_series(
        window_series, {d_str: val for _, d_str, val in full_nav}
    )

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
        return_basis=return_series.return_basis,
        dividend_data_quality=return_series.dividend_data_quality,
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
    norm_a, norm_b = _normalize_series(series_a), _normalize_series(series_b)
    aligned = _align_series({"a": norm_a, "b": norm_b}, corr_tf) if norm_a and norm_b else {}
    map_a = {d_str: val for _, d_str, val in aligned.get("a", [])}
    map_b = {d_str: val for _, d_str, val in aligned.get("b", [])}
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
    returns_by_sym: Dict[str, FundReturnSeries] = {}
    normalized_by_sym: Dict[str, List[Tuple[date, str, Decimal]]] = {}
    usable_syms: List[str] = []
    currencies: set[str] = set()

    for entry in fund_inputs:
        sym = str(entry["symbol"])
        status: NavHistoryStatus = entry["status"]  # type: ignore[assignment]
        name_th = entry.get("name_th") if isinstance(entry.get("name_th"), str) else None
        raw_series: Sequence[Tuple[str, Decimal]] = entry.get("series", ())  # type: ignore[assignment]
        facts: Optional[FundFacts] = entry.get("facts")  # type: ignore[assignment]
        returns_by_sym[sym] = build_fund_return_series(raw_series, facts)
        norm = _normalize_series(returns_by_sym[sym].series)
        normalized_by_sym[sym] = norm
        if status in ("OK", "STALE") and norm:
            usable_syms.append(sym)
            cur, _ = _resolve_currency(sym, name_th, facts)
            currencies.add(cur)

    # One shared start/end window for the chart and risk metrics of all usable funds.
    aligned_start_str: Optional[str] = None
    aligned_end_str: Optional[str] = None
    normalized_points: List[FundNormalizedPoint] = []
    aligned = (
        _align_series({sym: normalized_by_sym[sym] for sym in usable_syms}, timeframe)
        if len(usable_syms) >= 2
        else {}
    )
    if aligned:
        rows = _build_base100_rows(aligned)
        aligned_start_str, aligned_end_str = rows[0][0], rows[-1][0]
        normalized_points = [
            FundNormalizedPoint(date=rows[idx][0], values=tuple(sorted(rows[idx][1].items())))
            for idx in _downsample_indices(len(rows), max_chart_points)
        ]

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

        facts = entry.get("facts")  # type: ignore[assignment]
        cur, _ = _resolve_currency(sym, name_th, facts)
        policy = _resolve_dividend_policy(sym, name_th, facts)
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
        risk_window = aligned.get(sym) or _slice_series_for_timeframe(full_norm, timeframe)
        dq = _evaluate_data_quality(risk_window, timeframe, min_observations)
        if dq == "INSUFFICIENT":
            risk = FundRiskMetrics(risk_free_rate_pct=risk_free_rate_pct)
        else:
            _, max_dd, mdd_peak, mdd_trough, recovery_days, _, _ = _compute_drawdown_series(
                risk_window, {d_str: val for _, d_str, val in risk_window}
            )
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
                return_basis=returns_by_sym[sym].return_basis,
                dividend_data_quality=returns_by_sym[sym].dividend_data_quality,
                caveat_message_th=_build_dividend_caveat(policy, returns_by_sym[sym]),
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
    fx_hedging: FxHedgingPolicy = "UNKNOWN",
    fund_return_basis: ReturnBasis = "NAV_PRICE_ONLY",
    timeframe: FundTimeframe = "3Y",
    master_name: Optional[str] = None,
    max_fx_lag_days: int = 5,
    min_aligned_points: int = 10,
    max_chart_points: int = 260,
) -> MasterBenchmarkOverlayDomain:
    """Build a dividend-adjusted Base-100 overlay comparing a fund vs its USD master ETF.

    A fully hedged THB fund is compared with the master's USD return; otherwise USD is converted to
    THB. The tracking difference is withheld when the hedge ratio or distributions are unknown.
    """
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
    is_hedged = target_cur != "USD" and fx_hedging == "HEDGED"
    if target_cur != "USD" and not is_hedged:
        norm_fx = _normalize_series(fx_usd_thb_series) if target_cur == "THB" else []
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
                note_th=f"ซ่อนเส้นเทียบกองแม่เนื่องจากไม่มีข้อมูลอัตราแลกเปลี่ยน USD/{target_cur} รายวัน",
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

    aligned = _align_series({"fund": norm_fund, "master": converted_master}, timeframe)
    raw_rows = _build_base100_rows(aligned) if aligned else []

    if len(raw_rows) < min_aligned_points:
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

    fund_ret = _q2(raw_rows[-1][1]["fund"] - _HUNDRED)
    bench_ret = _q2(raw_rows[-1][1]["master"] - _HUNDRED)
    hedge_known = target_cur == "USD" or fx_hedging in ("HEDGED", "UNHEDGED")
    is_comparable = hedge_known and fund_return_basis == "TOTAL_RETURN"
    aligned_pts = tuple(
        FundBenchmarkPoint(
            date=raw_rows[i][0],
            fund_base100=raw_rows[i][1]["fund"],
            benchmark_base100=raw_rows[i][1]["master"],
        )
        for i in _downsample_indices(len(raw_rows), max_chart_points)
    )

    if is_hedged:
        note = (
            f"เทียบกับ {clean_ticker} เป็นผลตอบแทนสกุล USD (รวมปันผล) เพราะกองทุนป้องกันความเสี่ยงค่าเงินเกือบทั้งหมด "
            "— ส่วนต่างรวมผลค่าธรรมเนียม, ต้นทุน hedging และเวลาบันทึก NAV ที่เหลื่อมกัน"
        )
    elif fx_converted:
        note = (
            f"เทียบกับ {clean_ticker} (รวมปันผล และแปลงเป็น {target_cur} ด้วยอัตราแลกเปลี่ยน USD/THB รายวัน) "
            "— ส่วนต่างรวมผลค่าธรรมเนียม, FX hedging และเวลาบันทึก NAV ที่เหลื่อมกัน"
        )
    else:
        note = f"เทียบกับ {clean_ticker} (รวมปันผล สกุล {target_cur})"
    if not hedge_known:
        note += " — ไม่แสดงตัวเลขส่วนต่าง เพราะไม่ทราบสัดส่วนการป้องกันค่าเงินที่แน่ชัด"
    elif not is_comparable:
        note += " — ไม่แสดงตัวเลขส่วนต่าง เพราะผลตอบแทนกองทุนไม่รวมเงินปันผล"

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
        tracking_difference_pct=_q2(fund_ret - bench_ret) if is_comparable else None,
        note_th=note,
        aligned_series=aligned_pts,
    )

