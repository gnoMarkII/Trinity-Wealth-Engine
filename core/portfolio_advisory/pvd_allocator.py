"""Deterministic PVD Allocation Optimizer (Tier 1 Pure Domain).

Architecture Layer: core/portfolio_advisory/ (Pure Domain)
Strict Pure Python — Decimal precision, zero LLM math, zero I/O or frameworks.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation, ROUND_FLOOR, ROUND_HALF_UP
import hashlib
import json
import math
from typing import Dict, List, Optional, Tuple

from core.portfolio.fund_performance_calculator import compute_trailing_1y_return_pct
from core.portfolio.fund_performance_models import DividendPolicy, FundReturnSeries
from core.portfolio_advisory.pvd_models import (
    AiFundSignal,
    PvdActionCode,
    PvdExposureSnapshot,
    PvdFundMetrics,
    PvdFundRecommendation,
    PvdFundSpec,
    PvdOptimizationInput,
    PvdOptimizationResult,
    PvdWeightAttribution,
)
from core.portfolio_advisory.pvd_presets import (
    DEFAULT_ASSET_CLASS_EXPENSE_RATIO_PCT,
    DEFAULT_ASSET_CLASS_SECTORS,
    DEFAULT_ASSET_CLASS_VOL_PCT,
    KNOWN_PVD_EXPENSE_RATIO_PCT,
    FxHedgeMode,
    PvdAssetClass,
    asset_class_bucket,
)
from core.portfolio_advisory.risk_parity import (
    compute_bucket_active_share_pct,
    compute_risk_contributions_and_parity,
    solve_equal_risk_contribution_weights,
)
from core.portfolio_advisory.sector_mapping import normalize_to_canonical_sector

_ZERO = Decimal("0")
_ONE = Decimal("1")
_HUNDRED = Decimal("100")
_TWO_DP = Decimal("0.01")
_FOUR_DP = Decimal("0.0001")
_MAX_AI_TILT_PCT = Decimal("5")
_CROWDED_SECTOR_PCT = Decimal("30")
_EXTERNAL_CROWDED_SECTOR_PCT = Decimal("28")
_EXTERNAL_OVERLAP_STOCK_PCT = Decimal("4")

_RISK_PROFILE_BUDGETS: Dict[str, Dict[str, Decimal]] = {
    "conservative": {"equity": Decimal("35"), "fixed": Decimal("55"), "gold": Decimal("10")},
    "balanced": {"equity": Decimal("55"), "fixed": Decimal("35"), "gold": Decimal("10")},
    "growth": {"equity": Decimal("75"), "fixed": Decimal("15"), "gold": Decimal("10")},
    "aggressive": {"equity": Decimal("88"), "fixed": Decimal("4"), "gold": Decimal("8")},
}

_CORE_EQUITY_CLASSES = frozenset(
    {
        PvdAssetClass.EQUITY_GLOBAL,
        PvdAssetClass.EQUITY_US,
    }
)

_REGION_ALIASES: Dict[str, Tuple[str, ...]] = {
    "USA": ("USA", "US", "U.S.", "UNITED STATES", "AMERICA", "US EQUITY"),
    "THAILAND": ("THAILAND", "TH", "THA", "SET", "ไทย", "หุ้นไทย"),
    "CHINA": ("CHINA", "CN", "CHN", "HK", "HONG KONG", "CHINA EQUITY"),
    "JAPAN": ("JAPAN", "JP", "JPN", "NIKKEI", "TOPIX"),
    "INDIA": ("INDIA", "IN", "IND"),
    "EUROPE": ("EUROPE", "EU", "EUR", "EUROZONE", "UK", "EUROPE EX-UK"),
    "ASIA": ("ASIA", "ASIA EX-JAPAN", "ASEAN", "APAC", "EM", "EMERGING", "ASIA/EM"),
    "GLOBAL": ("GLOBAL", "WORLD", "ACWI", "DEVELOPED", "GLOBAL EQUITY"),
}

_REGION_CANONICAL_BY_TOKEN: Dict[str, str] = {
    alias: canon
    for canon, aliases in _REGION_ALIASES.items()
    for alias in aliases
}

# Neutral MSCI ACWI-style reference weights (%) for relative sector tilt scoring
_BENCHMARK_SECTOR_WEIGHTS_PCT: Dict[str, Decimal] = {
    "Technology": Decimal("22"),
    "Financials": Decimal("15"),
    "Health Care": Decimal("12"),
    "Industrials": Decimal("11"),
    "Consumer Discretionary": Decimal("10"),
    "Communication Services": Decimal("8"),
    "Consumer Staples": Decimal("6"),
    "Energy": Decimal("5"),
    "Materials": Decimal("4"),
    "Utilities": Decimal("3.5"),
    "Real Estate": Decimal("3.5"),
}


def _is_core_equity(spec: PvdFundSpec) -> bool:
    """Return True if the fund serves as a diversified Core equity holding rather than a Satellite."""
    if spec.asset_class == PvdAssetClass.EQUITY_US:
        return True
    if spec.asset_class == PvdAssetClass.EQUITY_GLOBAL:
        return (spec.region or "").strip().upper() in ("", "GLOBAL", "WORLD")
    return False


def _canonical_macro_region(raw_region: str, asset_class: str = "") -> str:
    """Normalize ISO codes and regional labels into canonical macro region keys."""
    clean = (raw_region or "").strip().upper()
    if clean in _REGION_CANONICAL_BY_TOKEN:
        return _REGION_CANONICAL_BY_TOKEN[clean]
    if clean:
        return clean
    if asset_class == PvdAssetClass.EQUITY_US:
        return "USA"
    if asset_class == PvdAssetClass.EQUITY_TH:
        return "THAILAND"
    if asset_class == PvdAssetClass.EQUITY_ASIA_EM:
        return "ASIA"
    return "GLOBAL"


def _lookup_macro_region_score(spec: PvdFundSpec, macro_region_scores: Dict[str, Decimal]) -> Decimal:
    """Look up macro regional score using exact match first, then normalized canonical alias match."""
    if not macro_region_scores:
        return _ZERO
    raw_reg = (spec.region or "").strip()
    if raw_reg in macro_region_scores:
        return _d(macro_region_scores[raw_reg], _ZERO)
    upper_scores = {k.strip().upper(): _d(v, _ZERO) for k, v in macro_region_scores.items() if k}
    raw_up = raw_reg.upper()
    if raw_up in upper_scores:
        return upper_scores[raw_up]
    spec_canon = _canonical_macro_region(raw_reg, spec.asset_class)
    for k, val in upper_scores.items():
        if _canonical_macro_region(k) == spec_canon:
            return val
    return _ZERO


def _lookup_pair_correlation(
    code_a: str,
    code_b: str,
    specs_by_code: Dict[str, PvdFundSpec],
    pairwise_correlations: Dict[Tuple[str, str], Decimal],
) -> Decimal:
    """Look up empirical correlation or fall back to institutional asset-bucket priors."""
    if code_a == code_b:
        return _ONE
    c_val = pairwise_correlations.get((code_a, code_b))
    if c_val is None:
        c_val = pairwise_correlations.get((code_b, code_a))
    if c_val is not None:
        return _clamp_decimal(c_val, Decimal("-0.95"), Decimal("0.95"))
    spec_a = specs_by_code.get(code_a)
    spec_b = specs_by_code.get(code_b)
    ba = asset_class_bucket(spec_a.asset_class) if spec_a else "equity"
    bb = asset_class_bucket(spec_b.asset_class) if spec_b else "equity"
    if ba == bb:
        return Decimal("0.55")
    if "gold" in (ba, bb):
        return Decimal("0.05")
    if "fixed" in (ba, bb):
        return Decimal("0.10")
    return Decimal("0.35")


def _d(val: object, default: Decimal = _ZERO) -> Decimal:
    if isinstance(val, bool) or val is None:
        return default
    if isinstance(val, Decimal):
        return val if val.is_finite() else default
    try:
        dec = Decimal(str(val).strip())
        return dec if dec.is_finite() else default
    except (InvalidOperation, ValueError, TypeError):
        return default


def _clamp_decimal(val: Decimal, low: Decimal, high: Decimal) -> Decimal:
    if val < low:
        return low
    if val > high:
        return high
    return val


def _canonical_sector(raw_sector: str) -> str:
    norm = normalize_to_canonical_sector(raw_sector)
    if norm:
        return norm
    clean = (raw_sector or "").strip()
    upper = clean.upper()
    if upper in ("GOLD", "COMMODITIES", "ทองคำ"):
        return "Gold"
    if upper in ("FIXED INCOME", "FIXED_INCOME", "BOND", "BONDS", "ตราสารหนี้"):
        return "Fixed Income"
    if upper in ("CASH", "MONEY MARKET", "เงินสด"):
        return "Cash"
    return clean or "Other"


def _compute_input_state_hash(inp: PvdOptimizationInput) -> str:
    payload = {
        "portfolio_id": inp.portfolio_id,
        "scope": inp.scope,
        "strategy": inp.strategy,
        "risk_profile": inp.risk_profile,
        "step_size_pct": str(inp.step_size_pct),
        "min_active_weight_pct": str(inp.min_active_weight_pct),
        "max_active_funds": inp.max_active_funds,
        "use_macro_tilt": inp.use_macro_tilt,
        "external_nav_thb": str(inp.external_nav_thb.quantize(_TWO_DP)),
        "external_asset_classes": {
            k: str(_d(v).quantize(_TWO_DP))
            for k, v in sorted(inp.external_asset_class_weights_pct.items())
        },
        "external_sectors": {
            k: str(_d(v).quantize(_TWO_DP))
            for k, v in sorted(inp.external_sector_weights_pct.items())
        },
        "macro_regime": inp.macro_regime,
        "macro_fx_view": inp.macro_fx_view,
        "funds": [
            {
                "code": f.fund_code,
                "mode": f.selection_mode,
                "lock": str(f.locked_weight_pct) if f.locked_weight_pct is not None else None,
                "min": str(f.min_weight_pct),
                "max": str(f.max_weight_pct),
                "ac": f.asset_class,
                "fx": f.fx_hedged,
                "cur": str(inp.metrics_by_code.get(f.fund_code, PvdFundMetrics(f.fund_code)).current_weight_pct),
                # Basis labels only: raw returns move daily and would invalidate the AI cache every day.
                "ret_basis": inp.metrics_by_code.get(f.fund_code, PvdFundMetrics(f.fund_code)).return_basis,
                "div_quality": inp.metrics_by_code.get(
                    f.fund_code, PvdFundMetrics(f.fund_code)
                ).dividend_data_quality,
            }
            for f in sorted(inp.funds, key=lambda x: x.fund_code)
        ],
        "ai_signals": {
            k: str(v.conviction_tilt_pct)
            for k, v in sorted(inp.ai_signals.items())
        },
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def trim_fund_return_series(returns: FundReturnSeries, lookback_days: int) -> FundReturnSeries:
    """Keep the last ``lookback_days`` of a series built from full history.

    Build first and trim second: a window that starts mid-year cannot cross-check that year's
    dividends, so trimming first would hide a known gap. Issues before the window are dropped.
    """
    if not returns.series:
        return returns
    last = date.fromisoformat(returns.series[-1][0])
    start = (last - timedelta(days=lookback_days)).isoformat()
    window = tuple(p for p in returns.series if p[0] >= start)
    years = tuple(y for y in returns.mismatched_years if y >= int(start[:4]))
    removed = tuple(d for d in returns.removed_duplicate_dates if d >= start)
    quality = returns.dividend_data_quality
    if quality == "PARTIAL" and not years and not removed:
        quality = "COMPLETE"
    return replace(
        returns,
        series=window,
        dividend_data_quality=quality,
        mismatched_years=years,
        removed_duplicate_dates=removed,
    )


def describe_dividend_gap(returns: FundReturnSeries, policy: DividendPolicy) -> Optional[str]:
    """Explain in Thai why a fund's return metrics may be off, or None when they are reliable."""
    if returns.dividend_data_quality == "PARTIAL":
        reasons: List[str] = []
        if returns.mismatched_years:
            years = ", ".join(str(y) for y in returns.mismatched_years)
            reasons.append(f"ผลตอบแทนปี {years} ไม่ตรงกับแหล่งอ้างอิง")
        if returns.removed_duplicate_dates:
            reasons.append(f"ตัดรายการปันผลที่น่าจะซ้ำ ({', '.join(returns.removed_duplicate_dates)})")
        return "ข้อมูลปันผลอาจไม่ครบหรือคลาดเคลื่อน: " + "; ".join(reasons)
    if returns.return_basis == "NAV_PRICE_ONLY" and policy != "NON_PAYING":
        return "ดึงประวัติปันผลไม่ได้ ผลตอบแทนไม่รวมปันผล อันดับอาจต่ำเกินจริง"
    return None


def build_dividend_warnings(
    funds: List[PvdFundSpec], metrics_by_code: Dict[str, PvdFundMetrics]
) -> List[str]:
    """List each selectable fund with partial dividends, and group those without dividend data."""
    warnings: List[str] = []
    unavailable: List[str] = []
    for f in funds:
        m = metrics_by_code.get(f.fund_code)
        if f.selection_mode == "exclude" or m is None or not m.dividend_note:
            continue
        if m.dividend_data_quality == "PARTIAL":
            warnings.append(f"{f.fund_code}: {m.dividend_note}")
        else:
            unavailable.append(f.fund_code)
    if unavailable:
        warnings.append(
            f"ดึงประวัติปันผลไม่ได้ {len(unavailable)} กอง ({', '.join(unavailable)}) "
            "ผลตอบแทนไม่รวมปันผล อันดับอาจต่ำเกินจริงเมื่อเทียบกับกองอื่น"
        )
    return warnings


def compute_nav_risk_metrics(
    nav_series_by_code: Dict[str, List[Tuple[str, Decimal]]],
    min_observations: int = 20,
) -> Tuple[Dict[str, Dict[str, Optional[Decimal]]], Dict[Tuple[str, str], Decimal]]:
    """Compute annualized volatility, max drawdown, 1Y return, and pairwise correlations.

    Expects ascending (YYYY-MM-DD, Decimal_nav) series per fund code.
    Returns (metrics_map, pairwise_correlations).
    """
    returns_by_code: Dict[str, Dict[str, float]] = {}
    metrics_map: Dict[str, Dict[str, Optional[Decimal]]] = {}

    for code, raw_series in sorted(nav_series_by_code.items()):
        # Deduplicate & sort by date
        by_date: Dict[str, float] = {}
        for dt_str, nav_val in raw_series:
            d_val = float(_d(nav_val))
            if dt_str and d_val > 0.0:
                by_date[dt_str[:10]] = d_val
        dates = sorted(by_date.keys())
        if len(dates) < min_observations:
            continue

        vals = [by_date[d] for d in dates]
        log_rets: Dict[str, float] = {}
        ret_list: List[float] = []
        for idx in range(1, len(dates)):
            prev_v = vals[idx - 1]
            cur_v = vals[idx]
            if prev_v > 0.0 and cur_v > 0.0:
                r = (cur_v / prev_v) - 1.0
                log_rets[dates[idx]] = r
                ret_list.append(r)

        if len(ret_list) < min_observations - 1:
            continue

        # Estimate annualization factor from average calendar spacing
        span_days = 0
        try:
            d0 = date.fromisoformat(dates[0])
            d1 = date.fromisoformat(dates[-1])
            span_days = max(1, (d1 - d0).days)
            periods_per_year = min(252.0, max(12.0, (len(ret_list) * 365.25) / span_days))
        except ValueError:
            periods_per_year = 252.0

        mean_r = sum(ret_list) / len(ret_list)
        var_r = sum((r - mean_r) ** 2 for r in ret_list) / max(1, len(ret_list) - 1)
        ann_vol_pct = math.sqrt(max(0.0, var_r)) * math.sqrt(periods_per_year) * 100.0

        # Multi-year annualized CAGR when full span >= 365 days
        return_multi_year: Optional[Decimal] = None
        if span_days >= 365 and vals[0] > 0.0 and vals[-1] > 0.0:
            years = span_days / 365.25
            cagr_pct = (((vals[-1] / vals[0]) ** (1.0 / years)) - 1.0) * 100.0
            return_multi_year = Decimal(str(round(cagr_pct, 2)))

        # Max drawdown
        peak = vals[0]
        max_dd = 0.0
        for v in vals:
            if v > peak:
                peak = v
            dd = ((v / peak) - 1.0) * 100.0 if peak > 0.0 else 0.0
            if dd < max_dd:
                max_dd = dd

        # Same calendar-year window as the fund pages, so both show one 1Y figure per fund
        return_1y = compute_trailing_1y_return_pct(raw_series)

        returns_by_code[code] = log_rets
        metrics_map[code] = {
            "annualized_vol_pct": Decimal(str(round(max(0.1, ann_vol_pct), 2))),
            "max_drawdown_pct": Decimal(str(round(max_dd, 2))),
            "return_1y_pct": return_1y,
            "return_multi_year_pct": return_multi_year,
            "observations": Decimal(len(dates)),
        }

    # Pairwise Pearson correlation on overlapping dates
    pairwise: Dict[Tuple[str, str], Decimal] = {}
    codes = sorted(returns_by_code.keys())
    for i in range(len(codes)):
        for j in range(i + 1, len(codes)):
            c1, c2 = codes[i], codes[j]
            r1 = returns_by_code[c1]
            r2 = returns_by_code[c2]
            common_dates = sorted(set(r1.keys()).intersection(r2.keys()))
            if len(common_dates) < min_observations - 1:
                continue
            xs = [r1[d] for d in common_dates]
            ys = [r2[d] for d in common_dates]
            mx = sum(xs) / len(xs)
            my = sum(ys) / len(ys)
            cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            vx = sum((x - mx) ** 2 for x in xs)
            vy = sum((y - my) ** 2 for y in ys)
            denom = math.sqrt(vx * vy)
            if denom > 1e-12:
                corr = max(-0.99, min(0.99, cov / denom))
                pairwise[(c1, c2)] = Decimal(str(round(corr, 4)))

    return metrics_map, pairwise


def _close_weights_to_step_target(
    raw_weights: Dict[str, Decimal],
    target_total_pct: Decimal,
    step_size_pct: Decimal,
    min_bounds: Optional[Dict[str, Decimal]] = None,
    max_bounds: Optional[Dict[str, Decimal]] = None,
) -> Dict[str, Decimal]:
    """Close continuous weights onto discrete step_size_pct multiples summing to exact target_total_pct.

    Uses bounded water-filling + largest-remainder allocation with exact Decimal arithmetic.
    """
    keys = sorted(raw_weights.keys())
    if not keys:
        return {}

    if target_total_pct <= _ZERO:
        return {k: _ZERO for k in keys}

    step = step_size_pct if step_size_pct > _ZERO else _ONE
    target_units = int((target_total_pct / step).to_integral_value(rounding=ROUND_HALF_UP))

    min_u: Dict[str, int] = {}
    max_u: Dict[str, int] = {}
    for k in keys:
        lo_pct = min_bounds.get(k, _ZERO) if min_bounds else _ZERO
        hi_pct = max_bounds.get(k, _HUNDRED) if max_bounds else _HUNDRED
        # Ceil min bound to step, floor max bound to step
        lo_u = max(0, int(math.ceil(float(lo_pct / step))))
        hi_u = min(target_units, int(math.floor(float(hi_pct / step))))
        if hi_u < lo_u:
            hi_u = lo_u
        min_u[k] = lo_u
        max_u[k] = hi_u

    # Continuous water-filling within [min_pct, max_pct] before unit discretization
    positive_sum = sum(max(_ZERO, raw_weights[k]) for k in keys)
    if positive_sum <= _ZERO:
        base_shares = {k: _ONE / Decimal(len(keys)) for k in keys}
    else:
        base_shares = {k: max(_ZERO, raw_weights[k]) / positive_sum for k in keys}

    alloc_u: Dict[str, int] = {k: min_u[k] for k in keys}
    remaining_u = target_units - sum(alloc_u.values())

    if remaining_u > 0:
        # Allocate remaining units proportionally to base_shares respecting max_u
        eligible = [k for k in keys if alloc_u[k] < max_u[k]]
        while remaining_u > 0 and eligible:
            elig_share_sum = sum(base_shares[k] for k in eligible)
            if elig_share_sum <= _ZERO:
                elig_share_sum = Decimal(len(eligible))
                shares = {k: _ONE / elig_share_sum for k in eligible}
            else:
                shares = {k: base_shares[k] / elig_share_sum for k in eligible}

            exact_add = {k: shares[k] * Decimal(remaining_u) for k in eligible}
            added_total = 0
            remainders: Dict[str, Decimal] = {}
            for k in eligible:
                cap_room = max_u[k] - alloc_u[k]
                floored = min(cap_room, int(exact_add[k].to_integral_value(rounding=ROUND_FLOOR)))
                alloc_u[k] += floored
                added_total += floored
                remainders[k] = exact_add[k] - Decimal(floored)

            remaining_u -= added_total
            if remaining_u <= 0:
                break

            # Distribute leftover units by largest remainder among keys with room
            with_room = [k for k in eligible if alloc_u[k] < max_u[k]]
            if not with_room:
                break
            ranked = sorted(with_room, key=lambda k: (-remainders[k], -base_shares[k], k))
            dispatched = 0
            for k in ranked:
                if remaining_u <= 0:
                    break
                if alloc_u[k] < max_u[k]:
                    alloc_u[k] += 1
                    remaining_u -= 1
                    dispatched += 1
            if dispatched == 0:
                break
            eligible = [k for k in keys if alloc_u[k] < max_u[k]]

    return {k: (Decimal(alloc_u[k]) * step).quantize(_TWO_DP) for k in keys}


def _resolve_fund_sectors(spec: PvdFundSpec, metrics: PvdFundMetrics) -> Dict[str, Decimal]:
    if metrics.sector_weights_pct:
        norm: Dict[str, Decimal] = {}
        for k, v in metrics.sector_weights_pct.items():
            c = _canonical_sector(k)
            norm[c] = norm.get(c, _ZERO) + max(_ZERO, _d(v))
        if norm:
            return norm

    # Handle MIXED equity_ratio_override when no Finnomena sector breakdown exists
    if spec.asset_class == PvdAssetClass.MIXED and spec.equity_ratio_override is not None:
        eq_r = _clamp_decimal(spec.equity_ratio_override, _ZERO, _ONE)
        fi_r = _ONE - eq_r
        out: Dict[str, Decimal] = {"Fixed Income": (fi_r * _HUNDRED).quantize(_TWO_DP)}
        for sec, w in DEFAULT_ASSET_CLASS_SECTORS[PvdAssetClass.EQUITY_GLOBAL].items():
            out[sec] = (w * eq_r).quantize(_TWO_DP)
        return out

    fallback = DEFAULT_ASSET_CLASS_SECTORS.get(
        spec.asset_class, DEFAULT_ASSET_CLASS_SECTORS[PvdAssetClass.EQUITY_GLOBAL]
    )
    return dict(fallback)


def _decompose_fund_asset_buckets(
    spec: PvdFundSpec,
    metrics: PvdFundMetrics,
) -> Tuple[Decimal, Decimal, Decimal]:
    """Return (equity_ratio, fixed_income_ratio, gold_ratio) in [0, 1] summing to 1."""
    bucket = asset_class_bucket(spec.asset_class)
    if bucket == "fixed":
        return _ZERO, _ONE, _ZERO
    if bucket == "gold":
        return _ZERO, _ZERO, _ONE
    if bucket == "mixed":
        if spec.equity_ratio_override is not None:
            eq = _clamp_decimal(spec.equity_ratio_override, _ZERO, _ONE)
            return eq, _ONE - eq, _ZERO
        if metrics.asset_allocation_pct:
            eq_sum = _ZERO
            fi_sum = _ZERO
            tot = _ZERO
            for k, v in metrics.asset_allocation_pct.items():
                val = max(_ZERO, _d(v))
                tot += val
                ku = k.upper()
                if any(t in ku for t in ("EQUITY", "STOCK", "หุ้น", "ตราสารทุน")):
                    eq_sum += val
                elif any(t in ku for t in ("BOND", "FIXED", "CASH", "MONEY", "ตราสารหนี้", "เงินสด")):
                    fi_sum += val
            if tot > _ZERO and (eq_sum + fi_sum) > _ZERO:
                eq = _clamp_decimal(eq_sum / tot, _ZERO, _ONE)
                return eq, _ONE - eq, _ZERO
        return Decimal("0.50"), Decimal("0.50"), _ZERO
    return _ONE, _ZERO, _ZERO


def _resolve_external_asset_buckets(inp: PvdOptimizationInput) -> Tuple[Decimal, Decimal, Decimal]:
    """Return normalized (equity, fixed, gold) fractions in [0, 1] summing to 1 for external wealth."""
    if inp.external_asset_class_weights_pct:
        eq = max(_ZERO, _d(inp.external_asset_class_weights_pct.get("equity"), _ZERO))
        fi = max(_ZERO, _d(inp.external_asset_class_weights_pct.get("fixed"), _ZERO))
        gd = max(_ZERO, _d(inp.external_asset_class_weights_pct.get("gold"), _ZERO))
        tot = eq + fi + gd
        if tot > _ZERO:
            return eq / tot, fi / tot, gd / tot

    if inp.external_sector_weights_pct:
        eq = _ZERO
        fi = _ZERO
        gd = _ZERO
        for sec, pct in inp.external_sector_weights_pct.items():
            val = max(_ZERO, _d(pct))
            if val <= _ZERO:
                continue
            c = _canonical_sector(sec)
            if c in ("Gold", "Commodities"):
                gd += val
            elif c in ("Fixed Income", "Cash", "Cash / Liquidity", "Bond", "Bonds"):
                fi += val
            else:
                eq += val
        tot = eq + fi + gd
        if tot > _ZERO:
            return eq / tot, fi / tot, gd / tot

    return _ZERO, _ZERO, _ZERO


def _build_exposure_snapshot(
    *,
    inp: PvdOptimizationInput,
    pvd_weights_pct: Dict[str, Decimal],
    risk_contributions_pct: Optional[Dict[str, Decimal]] = None,
    pvd_vol_override: Optional[Decimal] = None,
) -> PvdExposureSnapshot:
    use_total = inp.scope == "total_wealth" and inp.external_nav_thb > _ZERO
    pvd_nav = inp.pvd_total_nav_thb if inp.pvd_total_nav_thb > _ZERO else _HUNDRED
    total_nav = pvd_nav + (inp.external_nav_thb if use_total else _ZERO)
    pvd_share = pvd_nav / total_nav if total_nav > _ZERO else _ONE
    ext_share = (inp.external_nav_thb / total_nav) if use_total and total_nav > _ZERO else _ZERO

    sectors: Dict[str, Decimal] = {}
    stocks: Dict[str, Decimal] = {}

    if use_total:
        for sec, pct in inp.external_sector_weights_pct.items():
            c = _canonical_sector(sec)
            sectors[c] = sectors.get(c, _ZERO) + (_d(pct) * ext_share)
        for ticker, pct in inp.external_stock_weights_pct.items():
            t = ticker.strip().upper()
            if t:
                stocks[t] = stocks.get(t, _ZERO) + (_d(pct) * ext_share)

    eq_total = _ZERO
    fi_total = _ZERO
    gold_total = _ZERO

    vol_map: Dict[str, Decimal] = {}
    active_weights_for_risk: Dict[str, Decimal] = {}

    for spec in inp.funds:
        code = spec.fund_code
        w_pct = pvd_weights_pct.get(code, _ZERO)
        if w_pct <= _ZERO:
            continue
        w_frac = w_pct / _HUNDRED
        metrics = inp.metrics_by_code.get(
            code,
            PvdFundMetrics(
                fund_code=code,
                annualized_vol_pct=DEFAULT_ASSET_CLASS_VOL_PCT.get(spec.asset_class, Decimal("14.5")),
            ),
        )

        # Decompose equity/fixed/gold for PVD itself
        eq_r, fi_r, gold_r = _decompose_fund_asset_buckets(spec, metrics)
        eq_total += w_pct * eq_r
        fi_total += w_pct * fi_r
        gold_total += w_pct * gold_r

        # Look-through sectors & stocks weighted by pvd_share
        fund_sectors = _resolve_fund_sectors(spec, metrics)
        for sec, s_pct in fund_sectors.items():
            c = _canonical_sector(sec)
            sectors[c] = sectors.get(c, _ZERO) + (s_pct * w_frac * pvd_share)

        for ticker, t_pct in metrics.top_stock_weights_pct.items():
            t = ticker.strip().upper()
            if t:
                stocks[t] = stocks.get(t, _ZERO) + (_d(t_pct) * w_frac * pvd_share)

        vol_map[code] = max(Decimal("0.20"), metrics.annualized_vol_pct)
        active_weights_for_risk[code] = w_pct

    if use_total:
        ext_eq, ext_fi, ext_gd = _resolve_external_asset_buckets(inp)
        if (ext_eq + ext_fi + ext_gd) > _ZERO:
            eq_total = (eq_total * pvd_share) + (ext_eq * _HUNDRED * ext_share)
            fi_total = (fi_total * pvd_share) + (ext_fi * _HUNDRED * ext_share)
            gold_total = (gold_total * pvd_share) + (ext_gd * _HUNDRED * ext_share)

    # Portfolio volatility & TRC via core risk_parity
    pvd_vol = _ZERO
    trc_map: Dict[str, Decimal] = {}
    if active_weights_for_risk:
        specs_by_code = {f.fund_code: f for f in inp.funds}
        try:
            active_corr: Dict[Tuple[str, str], Decimal] = {}
            active_codes = sorted(active_weights_for_risk.keys())
            for i in range(len(active_codes)):
                for j in range(i + 1, len(active_codes)):
                    a, b = active_codes[i], active_codes[j]
                    active_corr[(a, b)] = _lookup_pair_correlation(a, b, specs_by_code, inp.pairwise_correlations)

            risk_sum = compute_risk_contributions_and_parity(
                weights=active_weights_for_risk,
                volatilities=vol_map,
                pairwise_correlations=active_corr,
                default_correlation=Decimal("0.30"),
                shrinkage_factor=Decimal("0.10"),
            )
            pvd_vol = risk_sum.total_portfolio_volatility_pct
            trc_map = risk_sum.risk_contributions_pct
        except ValueError:
            # Fallback to default constant correlation if empirical sample correlations are non-PSD
            risk_sum = compute_risk_contributions_and_parity(
                weights=active_weights_for_risk,
                volatilities=vol_map,
                pairwise_correlations=None,
                default_correlation=Decimal("0.30"),
                shrinkage_factor=Decimal("0.00"),
            )
            pvd_vol = risk_sum.total_portfolio_volatility_pct
            trc_map = risk_sum.risk_contributions_pct

    if pvd_vol_override is not None:
        pvd_vol = pvd_vol_override

    # HHI on PVD weights (0..10000 or 0..1? PortfolioRiskRadar uses 0..10000 or 0..1 — let's use 0..10000 normalized or 0..1; let's check existing convention: 0..1 in standard HHI, and effective_count = 1/HHI)
    hhi_unit = sum(((w / _HUNDRED) ** 2 for w in active_weights_for_risk.values()), _ZERO)
    eff_count = (_ONE / hhi_unit).quantize(_TWO_DP) if hhi_unit > _ZERO else _ZERO

    rounded_sectors = {
        k: v.quantize(_TWO_DP, rounding=ROUND_HALF_UP)
        for k, v in sorted(sectors.items(), key=lambda x: (-x[1], x[0]))
        if v.quantize(_TWO_DP, rounding=ROUND_HALF_UP) > _ZERO
    }
    rounded_stocks = {
        k: v.quantize(_TWO_DP, rounding=ROUND_HALF_UP)
        for k, v in sorted(stocks.items(), key=lambda x: (-x[1], x[0]))[:15]
        if v.quantize(_TWO_DP, rounding=ROUND_HALF_UP) > _ZERO
    }
    crowded = [
        sec for sec, val in rounded_sectors.items()
        if val > _CROWDED_SECTOR_PCT and sec not in ("Fixed Income", "Cash", "Gold")
    ]

    return PvdExposureSnapshot(
        scope=inp.scope,
        total_evaluated_nav_thb=total_nav.quantize(_TWO_DP, rounding=ROUND_HALF_UP),
        pvd_volatility_pct=pvd_vol.quantize(_TWO_DP, rounding=ROUND_HALF_UP),
        hhi=hhi_unit.quantize(_FOUR_DP, rounding=ROUND_HALF_UP),
        effective_funds_count=eff_count,
        equity_pct=eq_total.quantize(_TWO_DP, rounding=ROUND_HALF_UP),
        fixed_income_pct=fi_total.quantize(_TWO_DP, rounding=ROUND_HALF_UP),
        gold_pct=gold_total.quantize(_TWO_DP, rounding=ROUND_HALF_UP),
        sector_weights_pct=rounded_sectors,
        top_stock_weights_pct=rounded_stocks,
        crowded_sectors=crowded,
        risk_contributions_pct=risk_contributions_pct or trc_map,
    )


def _resolve_top_level_budgets(inp: PvdOptimizationInput) -> Dict[str, Decimal]:
    """Determine SAA bucket budgets (equity, fixed, gold) summing to 100."""
    if inp.risk_profile == "axis" and inp.axis_asset_targets:
        eq = max(_ZERO, _d(inp.axis_asset_targets.get("equity"), _ZERO))
        fx = max(_ZERO, _d(inp.axis_asset_targets.get("fixed"), _ZERO))
        gd = max(_ZERO, _d(inp.axis_asset_targets.get("gold"), _ZERO))
        tot = eq + fx + gd
        if tot > _ZERO:
            budgets = {
                "equity": (eq / tot) * _HUNDRED,
                "fixed": (fx / tot) * _HUNDRED,
                "gold": (gd / tot) * _HUNDRED,
            }
        else:
            budgets = dict(_RISK_PROFILE_BUDGETS["growth"])
    else:
        key = inp.risk_profile if inp.risk_profile in _RISK_PROFILE_BUDGETS else "growth"
        budgets = dict(_RISK_PROFILE_BUDGETS[key])

    if inp.strategy == "risk_parity":
        eq_shift = min(Decimal("15"), max(_ZERO, budgets["equity"] - Decimal("30")))
        budgets["equity"] -= eq_shift
        if budgets["gold"] > _ZERO:
            gold_add = min(Decimal("4"), max(_ZERO, Decimal("15") - budgets["gold"]))
            budgets["gold"] += gold_add
        budgets["fixed"] = _HUNDRED - budgets["equity"] - budgets["gold"]
    elif inp.use_macro_tilt and inp.strategy == "macro_tilted" and inp.macro_regime:
        regime = inp.macro_regime.strip().upper()
        eq_tilt = _ZERO
        gd_tilt = _ZERO
        if "GOLDILOCKS" in regime:
            eq_tilt = Decimal("3")
            gd_tilt = Decimal("2")
        elif "REFLATION" in regime:
            eq_tilt = Decimal("2")
            gd_tilt = Decimal("3")
        elif "STAGFLATION" in regime:
            eq_tilt = Decimal("-5")
            gd_tilt = Decimal("5")
        elif "RECESSION" in regime:
            eq_tilt = Decimal("-8")
            gd_tilt = Decimal("3")

        new_eq = _clamp_decimal(budgets["equity"] + eq_tilt, Decimal("15"), Decimal("92"))
        new_gd = _clamp_decimal(budgets["gold"] + gd_tilt, Decimal("0"), Decimal("15"))
        new_fx = _HUNDRED - new_eq - new_gd
        if new_fx < _ZERO:
            new_eq += new_fx
            new_fx = _ZERO
        budgets = {"equity": new_eq, "fixed": new_fx, "gold": new_gd}

    # Total-Wealth Completion: solve PVD bucket weights to fill overall portfolio target gaps
    if inp.scope == "total_wealth" and inp.external_nav_thb > _ZERO and inp.pvd_total_nav_thb > _ZERO:
        ext_eq, ext_fi, ext_gd = _resolve_external_asset_buckets(inp)
        if (ext_eq + ext_fi + ext_gd) > _ZERO:
            total_wealth = inp.pvd_total_nav_thb + inp.external_nav_thb
            ext_fracs = {"equity": ext_eq, "fixed": ext_fi, "gold": ext_gd}
            gaps: Dict[str, Decimal] = {}
            for b_name in ("equity", "fixed", "gold"):
                desired_thb = total_wealth * (budgets[b_name] / _HUNDRED)
                ext_thb = inp.external_nav_thb * ext_fracs[b_name]
                gaps[b_name] = max(_ZERO, desired_thb - ext_thb)
            gap_sum = sum(gaps.values(), _ZERO)
            if gap_sum > _ZERO:
                budgets = {b_name: (gaps[b_name] / gap_sum) * _HUNDRED for b_name in ("equity", "fixed", "gold")}

    return budgets


def _resolve_expense_ratio_pct(spec: PvdFundSpec) -> Decimal:
    """Resolve real Total Expense Ratio (% p.a.) from fund override, curated catalog, or asset-class prior."""
    if spec.expense_ratio_pct is not None:
        return max(_ZERO, _d(spec.expense_ratio_pct, _ZERO))
    known = KNOWN_PVD_EXPENSE_RATIO_PCT.get(spec.fund_code.strip().upper())
    if known is not None:
        return known
    return DEFAULT_ASSET_CLASS_EXPENSE_RATIO_PCT.get(spec.asset_class, Decimal("1.00"))


def _normalize_macro_region(spec: PvdFundSpec) -> str:
    """Group non-Global equity satellites into broad macro regions for concentration caps."""
    reg = (spec.region or "").strip().upper()
    if reg in ("THAILAND", "CHINA", "JAPAN", "ASEAN", "ASIA", "INDIA", "VIETNAM", "EM", "EMERGING"):
        return "Asia / EM"
    if reg in ("GLOBAL", "WORLD"):
        return "Global"
    if spec.asset_class in (PvdAssetClass.EQUITY_ASIA_EM, PvdAssetClass.EQUITY_TH):
        return "Asia / EM"
    return (spec.region or "").strip() or "Other"


def _dampen_trailing_1y_return(r1y: Decimal) -> Decimal:
    """Winsorize/dampen extreme 1Y trailing returns beyond +-20% to avoid mean-reversion chasing."""
    cap = Decimal("20")
    if abs(r1y) <= cap:
        return r1y
    sign = _ONE if r1y > _ZERO else Decimal("-1")
    return sign * (cap + (abs(r1y) - cap) * Decimal("0.20"))


def _macro_score(
    spec: PvdFundSpec, metrics: PvdFundMetrics, inp: PvdOptimizationInput, bucket: str,
) -> Tuple[Dict[str, Decimal], Decimal]:
    # 1. Benchmark-Relative & Breadth-Dampened Macro / Sector Alignment
    leading_set = {_canonical_sector(s) for s in inp.macro_leading_sectors}
    lagging_set = {_canonical_sector(s) for s in inp.macro_lagging_sectors}
    fund_sectors = _resolve_fund_sectors(spec, metrics)

    # Prevent flat bonus inflation when many sectors appear in leading_set simultaneously
    lead_scale = min(_ONE, Decimal("4") / Decimal(max(1, len(leading_set)))) if leading_set else _ZERO
    sector_align = _ZERO
    for sec, s_pct in fund_sectors.items():
        c = _canonical_sector(sec)
        if c in leading_set:
            sector_align += (s_pct / _HUNDRED) * Decimal("0.35") * lead_scale
        elif c in lagging_set:
            bm_pct = _BENCHMARK_SECTOR_WEIGHTS_PCT.get(c, Decimal("8"))
            base_part = min(s_pct, bm_pct)
            overweight_part = max(_ZERO, s_pct - bm_pct)
            sector_align -= (base_part / _HUNDRED) * Decimal("0.10")
            sector_align -= (overweight_part / _HUNDRED) * Decimal("0.45")

    sector_align = _clamp_decimal(sector_align, Decimal("-0.28"), Decimal("0.28"))

    reg_score = _lookup_macro_region_score(spec, inp.macro_region_scores)
    if spec.asset_class == PvdAssetClass.EQUITY_GLOBAL and reg_score == _ZERO:
        reg_score = Decimal("0.20")

    macro_component = (
        (sector_align + reg_score * Decimal("0.35"))
        if (inp.use_macro_tilt and inp.strategy == "macro_tilted" and bucket in ("equity", "mixed"))
        else _ZERO
    )
    return fund_sectors, macro_component


def _quality_score(metrics: PvdFundMetrics) -> Decimal:
    # 2. Risk-Adjusted Return Quality (Multi-Year CAGR + Dampened 1Y Sharpe Proxy + Tail Drawdown Guard)
    quality_component = _ZERO
    r_multi = metrics.return_multi_year_pct
    r_1y = _dampen_trailing_1y_return(metrics.return_1y_pct) if metrics.return_1y_pct is not None else None
    blended_ret: Optional[Decimal] = None
    if r_multi is not None and r_1y is not None:
        blended_ret = (Decimal("0.70") * r_multi) + (Decimal("0.30") * r_1y)
    elif r_multi is not None:
        blended_ret = r_multi
    elif r_1y is not None:
        blended_ret = r_1y

    if blended_ret is not None:
        sharpe_proxy = (blended_ret - Decimal("2.0")) / max(Decimal("3.0"), metrics.annualized_vol_pct)
        quality_component += _clamp_decimal(sharpe_proxy * Decimal("0.24"), Decimal("-0.20"), Decimal("0.30"))
    if metrics.max_drawdown_pct is not None:
        dd_abs = abs(metrics.max_drawdown_pct)
        if dd_abs > Decimal("15"):
            quality_component -= min(Decimal("0.12"), (dd_abs - Decimal("15")) * Decimal("0.005"))
    quality_component = _clamp_decimal(quality_component, Decimal("-0.28"), Decimal("0.30"))
    return quality_component


def _overlap_with_other_wealth(
    metrics: PvdFundMetrics, inp: PvdOptimizationInput, fund_sectors: Dict[str, Decimal],
) -> Tuple[Decimal, str]:
    # 4. Total-Wealth Overlap Penalty
    overlap_penalty = _ZERO
    overlap_reason = ""
    if inp.scope == "total_wealth" and inp.external_nav_thb > _ZERO:
        total_w = (inp.pvd_total_nav_thb + inp.external_nav_thb) if inp.pvd_total_nav_thb > _ZERO else inp.external_nav_thb
        ext_share = (inp.external_nav_thb / total_w) if total_w > _ZERO else _ONE
        best_overlap_pen = _ZERO
        best_overlap_sec = ""
        best_overlap_ext_pct = _ZERO
        for sec, s_pct in fund_sectors.items():
            c = _canonical_sector(sec)
            if c in ("Fixed Income", "Cash", "Cash / Liquidity", "Gold"):
                continue
            ext_sec_pct = _d(inp.external_sector_weights_pct.get(c), _ZERO)
            if ext_sec_pct >= Decimal("10") and s_pct >= Decimal("15"):
                excess = (ext_sec_pct - Decimal("8")) / _HUNDRED
                pen = excess * (s_pct / Decimal("30")) * Decimal("0.85") * (Decimal("0.5") + ext_share)
                overlap_penalty += pen
                if pen > best_overlap_pen:
                    best_overlap_pen = pen
                    best_overlap_sec = c
                    best_overlap_ext_pct = ext_sec_pct

        for ticker, t_pct in metrics.top_stock_weights_pct.items():
            ext_t_pct = _d(inp.external_stock_weights_pct.get(ticker.upper()), _ZERO)
            if ext_t_pct >= Decimal("1.5"):
                overlap_penalty += (_d(t_pct) / _HUNDRED) * (ext_t_pct / Decimal("5")) * Decimal("0.75")

        if best_overlap_sec:
            overlap_reason = f"พอร์ตอื่นถือ {best_overlap_sec} อยู่แล้ว ({best_overlap_ext_pct.quantize(_TWO_DP)}%)"
    return overlap_penalty, overlap_reason


def _ai_and_currency_tilt(spec: PvdFundSpec, inp: PvdOptimizationInput) -> Tuple[Decimal, Decimal]:
    # 5. Bounded AI Signal & FX Hedge Alignment
    ai_sig = inp.ai_signals.get(spec.fund_code)
    ai_tilt_clamped = _ZERO
    fx_nudge = _ZERO
    if ai_sig is not None:
        ai_tilt_clamped = _clamp_decimal(ai_sig.conviction_tilt_pct, -_MAX_AI_TILT_PCT, _MAX_AI_TILT_PCT)
    if inp.macro_fx_view and spec.fx_hedged in (FxHedgeMode.HEDGED, FxHedgeMode.UNHEDGED):
        if inp.macro_fx_view == "thb_weakening":
            fx_nudge = Decimal("0.08") if spec.fx_hedged == FxHedgeMode.UNHEDGED else Decimal("-0.05")
        elif inp.macro_fx_view == "thb_strengthening":
            fx_nudge = Decimal("0.08") if spec.fx_hedged == FxHedgeMode.HEDGED else Decimal("-0.05")
    if ai_sig is not None:
        if ai_sig.fx_alignment == "favorable":
            fx_nudge += Decimal("0.04")
        elif ai_sig.fx_alignment == "unfavorable":
            fx_nudge -= Decimal("0.04")
    return ai_tilt_clamped, fx_nudge


def _strategy_score(
    inp: PvdOptimizationInput, inv_vol: Decimal, macro_component: Decimal, quality_component: Decimal,
    incumbency_bonus: Decimal, overlap_penalty: Decimal, fee_drag: Decimal,
) -> Decimal:
    # Composite raw score
    if inp.strategy == "risk_parity":
        score = (
            (inv_vol * Decimal("12"))
            + macro_component * Decimal("0.25")
            + quality_component * Decimal("0.35")
            + incumbency_bonus * Decimal("0.50")
            - overlap_penalty * Decimal("0.50")
            - fee_drag
        )
    elif inp.strategy == "strategic_core":
        score = (
            Decimal("0.65")
            + (inv_vol * Decimal("1.8"))
            + quality_component
            + incumbency_bonus
            - overlap_penalty * Decimal("0.85")
            - fee_drag
        )
    else:
        score = (
            Decimal("0.45")
            + macro_component
            + quality_component
            + incumbency_bonus
            + (inv_vol * Decimal("1.5"))
            - overlap_penalty
            - fee_drag
        )
    return score


def _apply_priors(
    spec: PvdFundSpec, metrics: PvdFundMetrics, inp: PvdOptimizationInput, bucket: str, score: Decimal,
) -> Decimal:
    # Structural Institutional Priors (Core > Satellite; Fixed Income > Money Market except Stagflation)
    has_core_equity = any(_is_core_equity(f) and f.selection_mode != "exclude" for f in inp.funds)
    has_pure_equity = any(
        asset_class_bucket(f.asset_class) == "equity" and f.selection_mode != "exclude"
        for f in inp.funds
    )
    has_pure_fixed = any(
        asset_class_bucket(f.asset_class) == "fixed" and f.selection_mode != "exclude"
        for f in inp.funds
    )
    if bucket == "fixed":
        regime_upper = (inp.macro_regime or "").strip().upper()
        if "STAGFLATION" in regime_upper:
            if spec.asset_class == PvdAssetClass.MONEY_MARKET:
                score *= Decimal("1.10")
            elif spec.asset_class == PvdAssetClass.FIXED_INCOME:
                score *= Decimal("0.95")
        else:
            if spec.asset_class == PvdAssetClass.FIXED_INCOME:
                duration_bonus = Decimal("1.15") if metrics.annualized_vol_pct >= Decimal("0.35") else _ONE
                score *= Decimal("1.25") * duration_bonus
            elif spec.asset_class == PvdAssetClass.MONEY_MARKET:
                score *= Decimal("0.85")
    else:
        if spec.asset_class == PvdAssetClass.EQUITY_GLOBAL:
            score *= Decimal("1.25")
        elif spec.asset_class == PvdAssetClass.EQUITY_US:
            score *= Decimal("1.12")
        elif spec.asset_class == PvdAssetClass.REIT and has_core_equity:
            score *= Decimal("0.85")
        elif spec.asset_class == PvdAssetClass.MIXED and has_pure_equity and has_pure_fixed:
            score *= Decimal("0.75")
    return score


def _score_auto_fund(
    spec: PvdFundSpec,
    metrics: PvdFundMetrics,
    inp: PvdOptimizationInput,
) -> Dict[str, object]:
    """Compute transparent deterministic score & component deltas for an included fund."""
    bucket = asset_class_bucket(spec.asset_class)
    vol = max(Decimal("1.5"), metrics.annualized_vol_pct)
    inv_vol = _ONE / vol

    fund_sectors, macro_component = _macro_score(spec, metrics, inp, bucket)
    quality_component = _quality_score(metrics)

    # 3. Turnover / Incumbency Hysteresis Buffer (avoid churning held funds for tiny edges)
    incumbency_bonus = (
        Decimal("0.04")
        if metrics.current_weight_pct >= max(inp.min_active_weight_pct, Decimal("5"))
        else _ZERO
    )

    overlap_penalty, overlap_reason = _overlap_with_other_wealth(metrics, inp, fund_sectors)
    ai_tilt_clamped, fx_nudge = _ai_and_currency_tilt(spec, inp)

    # 6. Fee drag (sourced from real fund TER / catalog / asset-class prior)
    fee_drag = _resolve_expense_ratio_pct(spec) * Decimal("0.10")

    score = _strategy_score(
        inp, inv_vol, macro_component, quality_component, incumbency_bonus, overlap_penalty, fee_drag,
    )
    score = _apply_priors(spec, metrics, inp, bucket, score)

    # Apply bounded AI conviction tilt multiplicatively (bounded safe)
    ai_score_factor = _ONE + (ai_tilt_clamped * Decimal("0.06")) + fx_nudge
    ai_score_factor = _clamp_decimal(ai_score_factor, Decimal("0.65"), Decimal("1.35"))
    score = max(Decimal("0.05"), score * ai_score_factor)

    return {
        "spec": spec,
        "metrics": metrics,
        "bucket": bucket,
        "is_core_equity": _is_core_equity(spec),
        "score": score,
        "macro_component": macro_component,
        "quality_component": quality_component,
        "incumbency_bonus": incumbency_bonus,
        "overlap_penalty": overlap_penalty,
        "overlap_reason": overlap_reason,
        "ai_tilt_clamped": ai_tilt_clamped,
        "inv_vol": inv_vol,
    }


def _apply_core_satellite_guardrails(
    raw_auto_weights: Dict[str, Decimal],
    surviving_equity_specs: List[PvdFundSpec],
    equity_target: Decimal,
    strategy: str,
    effective_min_active: Decimal,
) -> None:
    """Enforce Core Equity floor & individual Satellite cap within surviving equity sleeves (in-place)."""
    if equity_target <= _ZERO or len(surviving_equity_specs) < 2:
        return

    core_specs = [s for s in surviving_equity_specs if _is_core_equity(s)]
    sat_specs = [s for s in surviving_equity_specs if not _is_core_equity(s)]
    if not core_specs or not sat_specs:
        return

    if strategy == "strategic_core":
        core_floor_ratio = Decimal("0.65")
    elif strategy == "risk_parity":
        core_floor_ratio = Decimal("0.45")
    else:
        core_floor_ratio = Decimal("0.55")

    sat_cap_pct = max(effective_min_active, min(Decimal("18"), (equity_target * Decimal("0.28")).quantize(_TWO_DP)))

    # Step A: Cap overweight satellites and collect excess weight
    excess = _ZERO
    sat_caps: Dict[str, Decimal] = {}
    for s in sat_specs:
        eff_cap = min(s.max_weight_pct, max(sat_cap_pct, s.min_weight_pct))
        sat_caps[s.fund_code] = eff_cap
        cur_w = raw_auto_weights.get(s.fund_code, _ZERO)
        if cur_w > eff_cap:
            excess += cur_w - eff_cap
            raw_auto_weights[s.fund_code] = eff_cap

    # Helper to add weight proportionally respecting per-fund caps
    def _distribute(codes_with_caps: List[Tuple[str, Decimal]], amount: Decimal) -> Decimal:
        rem = amount
        for _ in range(len(codes_with_caps) + 1):
            if rem <= Decimal("0.0001"):
                return _ZERO
            eligible = [(c, cap - raw_auto_weights.get(c, _ZERO)) for c, cap in codes_with_caps if cap - raw_auto_weights.get(c, _ZERO) > Decimal("0.0001")]
            if not eligible:
                return rem
            base_sum = sum((max(_ZERO, raw_auto_weights.get(c, _ZERO)) for c, _ in eligible), _ZERO)
            dispatched = _ZERO
            for idx, (c, room) in enumerate(eligible):
                share = (max(_ZERO, raw_auto_weights.get(c, _ZERO)) / base_sum) if base_sum > _ZERO else (_ONE / Decimal(len(eligible)))
                add = min(room, rem if idx == len(eligible) - 1 and base_sum == _ZERO else rem * share)
                raw_auto_weights[c] = raw_auto_weights.get(c, _ZERO) + add
                dispatched += add
            rem -= dispatched
            if dispatched <= Decimal("0.0001"):
                return rem
        return rem

    # Step B: Route satellite excess to Core funds (or remaining headroom)
    if excess > _ZERO:
        leftover = _distribute([(c.fund_code, c.max_weight_pct) for c in core_specs], excess)
        if leftover > _ZERO:
            leftover = _distribute([(s.fund_code, sat_caps[s.fund_code]) for s in sat_specs], leftover)
        if leftover > _ZERO:
            _distribute([(s.fund_code, s.max_weight_pct) for s in sat_specs], leftover)

    # Step C: Enforce aggregate Core floor without violating min_active_weight_pct of surviving satellites
    core_sum = sum((raw_auto_weights.get(c.fund_code, _ZERO) for c in core_specs), _ZERO)
    core_cap_total = sum((c.max_weight_pct for c in core_specs), _ZERO)
    desired_core_floor = min((equity_target * core_floor_ratio).quantize(_TWO_DP), core_cap_total)

    if core_sum < desired_core_floor:
        core_room_total = sum((max(_ZERO, c.max_weight_pct - raw_auto_weights.get(c.fund_code, _ZERO)) for c in core_specs), _ZERO)
        shortfall = min(desired_core_floor - core_sum, core_room_total)
        if shortfall > _ZERO:
            sat_floors = {
                s.fund_code: min(raw_auto_weights.get(s.fund_code, _ZERO), max(s.min_weight_pct, effective_min_active))
                for s in sat_specs
            }
            total_slack = sum((max(_ZERO, raw_auto_weights.get(s.fund_code, _ZERO) - sat_floors[s.fund_code]) for s in sat_specs), _ZERO)
            take_total = min(shortfall, total_slack)
            if take_total > _ZERO and total_slack > _ZERO:
                taken = _ZERO
                for s in sat_specs:
                    c = s.fund_code
                    slack = max(_ZERO, raw_auto_weights.get(c, _ZERO) - sat_floors[c])
                    if slack <= _ZERO:
                        continue
                    cut = min(slack, (slack / total_slack) * take_total)
                    raw_auto_weights[c] = raw_auto_weights.get(c, _ZERO) - cut
                    taken += cut
                if taken > _ZERO:
                    _distribute([(c.fund_code, c.max_weight_pct) for c in core_specs], taken)

    def _trim_satellite_group(group_specs: List[PvdFundSpec], group_cap: Decimal) -> None:
        if len(group_specs) < 2:
            return
        grp_sum = sum((raw_auto_weights.get(s.fund_code, _ZERO) for s in group_specs), _ZERO)
        if grp_sum <= group_cap:
            return
        core_room_total = sum(
            (max(_ZERO, c.max_weight_pct - raw_auto_weights.get(c.fund_code, _ZERO)) for c in core_specs),
            _ZERO,
        )
        if core_room_total <= _ZERO:
            return
        grp_floors = {
            s.fund_code: min(raw_auto_weights.get(s.fund_code, _ZERO), max(s.min_weight_pct, effective_min_active))
            for s in group_specs
        }
        grp_slack = sum(
            (max(_ZERO, raw_auto_weights.get(s.fund_code, _ZERO) - grp_floors[s.fund_code]) for s in group_specs),
            _ZERO,
        )
        trim_target = min(grp_sum - group_cap, grp_slack, core_room_total)
        if trim_target > _ZERO and grp_slack > _ZERO:
            trimmed = _ZERO
            for s in group_specs:
                c = s.fund_code
                slack = max(_ZERO, raw_auto_weights.get(c, _ZERO) - grp_floors[c])
                if slack <= _ZERO:
                    continue
                cut = min(slack, (slack / grp_slack) * trim_target)
                raw_auto_weights[c] = raw_auto_weights.get(c, _ZERO) - cut
                trimmed += cut
            if trimmed > _ZERO:
                _distribute([(c.fund_code, c.max_weight_pct) for c in core_specs], trimmed)

    # Step D: Non-Global Regional Satellite Concentration Cap (prevents Asia/EM clustering > 25%)
    regional_cap = max(effective_min_active, min(Decimal("25"), (equity_target * Decimal("0.35")).quantize(_TWO_DP)))
    sat_by_region: Dict[str, List[PvdFundSpec]] = {}
    for s in sat_specs:
        reg = _normalize_macro_region(s)
        if reg == "Global":
            continue
        sat_by_region.setdefault(reg, []).append(s)

    for _reg, reg_specs in sorted(sat_by_region.items()):
        _trim_satellite_group(reg_specs, regional_cap)

    # Step E: Satellite Asset-Class Group Cap (prevents stacking 2+ REIT or thematic sleeves past institutional limits)
    group_caps = {
        str(PvdAssetClass.REIT): max(
            effective_min_active, min(Decimal("20"), (equity_target * Decimal("0.28")).quantize(_TWO_DP))
        ),
        str(PvdAssetClass.EQUITY_THEMATIC): max(
            effective_min_active, min(Decimal("25"), (equity_target * Decimal("0.35")).quantize(_TWO_DP))
        ),
    }
    sat_by_asset_class: Dict[str, List[PvdFundSpec]] = {}
    for s in sat_specs:
        ac_key = str(s.asset_class)
        if ac_key in group_caps:
            sat_by_asset_class.setdefault(ac_key, []).append(s)

    for ac_key, ac_specs in sorted(sat_by_asset_class.items()):
        _trim_satellite_group(ac_specs, group_caps[ac_key])


def _allocate_bucket_slots(
    bucket_targets: Dict[str, Decimal],
    buckets_present: Dict[str, List[dict]],
    mandatory_codes: set[str],
    locked_funds: List[PvdFundSpec],
    locked_weights: Dict[str, Decimal],
    allowed_auto_slots: int,
    effective_min_active: Decimal,
) -> Dict[str, int]:
    """Allocate max_active_funds slots proportionally by SAA bucket budget (prevents bond/cash clone bloat)."""
    bucket_names = ("equity", "fixed", "gold")
    slots: Dict[str, int] = {b: 0 for b in bucket_names}
    mandatory_slots: Dict[str, int] = {b: 0 for b in bucket_names}
    for b in bucket_names:
        cnt = sum(1 for x in buckets_present.get(b, []) if x["spec"].fund_code in mandatory_codes)
        slots[b] = cnt
        mandatory_slots[b] = cnt

    locked_buckets = {
        ("equity" if asset_class_bucket(f.asset_class) == "mixed" else asset_class_bucket(f.asset_class))
        for f in locked_funds
        if locked_weights.get(f.fund_code, _ZERO) > _ZERO
    }

    # Step A: Guarantee at least 1 slot for each open uncovered bucket with target >= effective_min_active
    for b_name, b_target in sorted(bucket_targets.items(), key=lambda kv: (-kv[1], kv[0])):
        if sum(slots.values()) >= allowed_auto_slots:
            break
        if slots.get(b_name, 0) > 0 or b_name in locked_buckets or b_target < effective_min_active:
            continue
        if buckets_present.get(b_name):
            slots[b_name] += 1

    # Step B: Institutional caps per non-equity bucket (1 gold; 1 fixed when fixed <= 35%, up to 2 otherwise)
    fixed_cap = 1 if bucket_targets.get("fixed", _ZERO) <= Decimal("35") else 2
    max_slots: Dict[str, int] = {
        "equity": len(buckets_present.get("equity", [])),
        "fixed": max(mandatory_slots["fixed"], min(fixed_cap, len(buckets_present.get("fixed", [])))),
        "gold": max(mandatory_slots["gold"], min(1, len(buckets_present.get("gold", [])))),
    }

    # Distribute remaining slots by D'Hondt quotient (bucket_target / (slots + 1))
    while sum(slots.values()) < allowed_auto_slots:
        eligible = [
            b for b in bucket_names
            if slots[b] < max_slots[b] and buckets_present.get(b)
        ]
        if not eligible:
            # Relax non-equity caps only if equity candidates are already exhausted
            eligible = [
                b for b in bucket_names
                if slots[b] < len(buckets_present.get(b, []))
            ]
        if not eligible:
            break
        best_b = max(
            eligible,
            key=lambda b: (bucket_targets.get(b, _ZERO) / Decimal(slots[b] + 1), -bucket_names.index(b)),
        )
        slots[best_b] += 1

    return slots


def _compute_erc_bucket_weights(
    s_items: List[dict],
    target_pct: Decimal,
    specs_by_code: Dict[str, PvdFundSpec],
    pairwise_correlations: Dict[Tuple[str, str], Decimal],
) -> Dict[str, Decimal]:
    """Compute covariance-based Equal Risk Contribution (ERC) weights within a bucket."""
    codes = sorted(x["spec"].fund_code for x in s_items)
    vols = {x["spec"].fund_code: max(Decimal("0.20"), x["metrics"].annualized_vol_pct) for x in s_items}
    bucket_corr: Dict[Tuple[str, str], Decimal] = {}
    for i in range(len(codes)):
        for j in range(i + 1, len(codes)):
            a, b = codes[i], codes[j]
            bucket_corr[(a, b)] = _lookup_pair_correlation(a, b, specs_by_code, pairwise_correlations)

    try:
        erc_pcts = solve_equal_risk_contribution_weights(
            volatilities=vols,
            pairwise_correlations=bucket_corr,
            default_correlation=Decimal("0.30"),
            shrinkage_factor=Decimal("0.10"),
        )
    except ValueError:
        erc_pcts = solve_equal_risk_contribution_weights(
            volatilities=vols,
            pairwise_correlations=None,
            default_correlation=Decimal("0.30"),
            shrinkage_factor=Decimal("0.00"),
        )

    return {
        c: (erc_pcts.get(c, _ZERO) / _HUNDRED) * target_pct
        for c in codes
    }


def _finalize_result(
    *,
    inp: PvdOptimizationInput,
    target_weights_pct: Dict[str, Decimal],
    dca_weights_pct: Dict[str, Decimal],
    attributions: Dict[str, PvdWeightAttribution],
    warnings: List[str],
    state_hash: str,
) -> PvdOptimizationResult:
    current_weights = {
        f.fund_code: inp.metrics_by_code.get(f.fund_code, PvdFundMetrics(f.fund_code)).current_weight_pct
        for f in inp.funds
    }
    before_exposure = _build_exposure_snapshot(inp=inp, pvd_weights_pct=current_weights)
    after_exposure = _build_exposure_snapshot(inp=inp, pvd_weights_pct=target_weights_pct)

    active_share = compute_bucket_active_share_pct(current_weights, target_weights_pct)
    excluded_held = [
        f.fund_code
        for f in inp.funds
        if f.selection_mode == "exclude" and current_weights.get(f.fund_code, _ZERO) > _ZERO
    ]
    switch_recommended = bool(excluded_held) or (active_share >= inp.min_switch_drift_pct)
    if excluded_held:
        switch_reason = (
            f"แนะนำสับเปลี่ยนเงินสะสมเดิม: มีกองทุนที่เลือกไม่รวมแต่ยังถืออยู่ ({', '.join(excluded_held)})"
        )
    elif switch_recommended:
        switch_reason = (
            f"Active Share อยู่ที่ {active_share}% (≥ เกณฑ์ {inp.min_switch_drift_pct}%) "
            "คุ้มค่าที่จะสับเปลี่ยนเงินสะสมเดิมพร้อมปรับสัดส่วนเงินส่งใหม่"
        )
    else:
        switch_reason = (
            f"Active Share อยู่ที่ {active_share}% (< เกณฑ์ {inp.min_switch_drift_pct}%) "
            "แนะนำคงเงินสะสมเดิมไว้ก่อน และใช้ Smart DCA ปรับเฉพาะเงินนำส่งใหม่รายเดือน"
        )

    pvd_nav = inp.pvd_total_nav_thb if inp.pvd_total_nav_thb > _ZERO else _ZERO
    monthly_thb = inp.monthly_contribution_thb if inp.monthly_contribution_thb > _ZERO else _ZERO

    recommendations: List[PvdFundRecommendation] = []
    for spec in inp.funds:
        code = spec.fund_code
        metrics = inp.metrics_by_code.get(
            code,
            PvdFundMetrics(
                fund_code=code,
                annualized_vol_pct=DEFAULT_ASSET_CLASS_VOL_PCT.get(spec.asset_class, Decimal("14.5")),
            ),
        )
        cur_w = current_weights.get(code, _ZERO).quantize(_TWO_DP)
        rec_w = target_weights_pct.get(code, _ZERO).quantize(_TWO_DP)
        dca_w = dca_weights_pct.get(code, _ZERO).quantize(_TWO_DP)
        delta_w = (rec_w - cur_w).quantize(_TWO_DP)
        delta_val = ((delta_w / _HUNDRED) * pvd_nav).quantize(_TWO_DP, rounding=ROUND_HALF_UP)
        dca_amt = ((dca_w / _HUNDRED) * monthly_thb).quantize(_TWO_DP, rounding=ROUND_HALF_UP)

        if spec.selection_mode == "exclude":
            action_code: PvdActionCode = "SWITCH_OUT_EXCLUDED" if cur_w > _ZERO else "EXCLUDED"
        elif spec.selection_mode == "lock" and delta_w == _ZERO:
            action_code = "LOCKED"
        elif cur_w == _ZERO and rec_w > _ZERO:
            action_code = "NEW_ADD"
        elif delta_w > _ZERO:
            action_code = "INCREASE"
        elif delta_w < _ZERO:
            action_code = "REDUCE"
        else:
            action_code = "KEEP"

        attr = attributions.get(
            code,
            PvdWeightAttribution(
                saa_base_pct=rec_w,
                macro_tilt_pct=_ZERO,
                ai_tilt_pct=_ZERO,
                overlap_adjustment_pct=_ZERO,
                risk_parity_adjustment_pct=_ZERO,
                final_weight_pct=rec_w,
                summary_reason="สัดส่วนจำลอง",
            ),
        )
        ai_sig = inp.ai_signals.get(code)
        if ai_sig is not None:
            clamped_sig = AiFundSignal(
                fund_code=ai_sig.fund_code,
                conviction_tilt_pct=_clamp_decimal(ai_sig.conviction_tilt_pct, -_MAX_AI_TILT_PCT, _MAX_AI_TILT_PCT),
                fx_alignment=ai_sig.fx_alignment,
                rationale=ai_sig.rationale,
                risk_flags=list(ai_sig.risk_flags),
                evidence_refs=list(ai_sig.evidence_refs),
            )
        else:
            clamped_sig = None

        recommendations.append(
            PvdFundRecommendation(
                fund_code=code,
                display_name=spec.display_name,
                proxy_symbol=spec.proxy_symbol,
                asset_class=spec.asset_class,
                region=spec.region,
                fx_hedged=spec.fx_hedged,
                selection_mode=spec.selection_mode,
                current_weight_pct=cur_w,
                current_value_thb=metrics.current_value_thb.quantize(_TWO_DP, rounding=ROUND_HALF_UP),
                recommended_weight_pct=rec_w,
                monthly_dca_weight_pct=dca_w,
                delta_weight_pct=delta_w,
                delta_value_thb=delta_val,
                monthly_dca_amount_thb=dca_amt,
                action_code=action_code,
                annualized_vol_pct=metrics.annualized_vol_pct.quantize(_TWO_DP),
                is_vol_estimated=metrics.is_vol_estimated,
                risk_contribution_pct=after_exposure.risk_contributions_pct.get(code),
                attribution=attr,
                ai_signal=clamped_sig,
                return_basis=metrics.return_basis,
                dividend_data_quality=metrics.dividend_data_quality,
                dividend_note=metrics.dividend_note,
            )
        )

    return PvdOptimizationResult(
        portfolio_id=inp.portfolio_id,
        state_hash=state_hash,
        is_valid=True,
        blocking_errors=[],
        warnings=warnings,
        recommendations=recommendations,
        existing_weights_pct={k: v.quantize(_TWO_DP) for k, v in target_weights_pct.items()},
        monthly_dca_weights_pct={k: v.quantize(_TWO_DP) for k, v in dca_weights_pct.items()},
        active_share_pct=active_share,
        switch_recommended=switch_recommended,
        switch_reason=switch_reason,
        before_exposure=before_exposure,
        after_exposure=after_exposure,
        ai_signals_applied=bool(inp.ai_signals),
    )


def _check_request(
    inp: PvdOptimizationInput, errors: List[str],
) -> Tuple[Decimal, List[PvdFundSpec], List[PvdFundSpec], Dict[str, Decimal], Decimal]:
    """What is wrong with the request goes into `errors`; returns what the user fixed and what is left to divide."""
    step = inp.step_size_pct
    if step <= _ZERO or (_HUNDRED % step) != _ZERO:
        errors.append(f"Step size ({step}%) ต้องหาร 100 ลงตัว (เช่น 1, 5, 10)")

    locked_funds = [f for f in inp.funds if f.selection_mode == "lock"]
    auto_funds = [f for f in inp.funds if f.selection_mode == "include"]

    locked_weights: Dict[str, Decimal] = {}
    locked_sum = _ZERO
    for f in locked_funds:
        lw = _d(f.locked_weight_pct, _ZERO)
        if lw < _ZERO or lw > _HUNDRED:
            errors.append(f"สัดส่วนที่ล็อกของ {f.fund_code} ({lw}%) ต้องอยู่ระหว่าง 0 ถึง 100")
        elif step > _ZERO and (lw % step) != _ZERO:
            errors.append(f"สัดส่วนที่ล็อกของ {f.fund_code} ({lw}%) ต้องเป็นทวีคูณของ Step {step}%")
        locked_weights[f.fund_code] = lw
        locked_sum += lw

    if locked_sum > _HUNDRED:
        errors.append(f"ผลรวมสัดส่วนที่ล็อกไว้เท่ากับ {locked_sum}% ซึ่งเกิน 100%")

    remaining_pct = _HUNDRED - locked_sum
    if remaining_pct > _ZERO and not auto_funds:
        errors.append(
            f"ไม่มีกองทุนที่เปิดใช้งาน (Include) เหลือสำหรับจัดสรรอีก {remaining_pct}% กรุณาเปิดใช้งานอย่างน้อย 1 กองทุน"
        )

    min_sum = sum((max(_ZERO, f.min_weight_pct) for f in auto_funds), _ZERO)
    max_sum = sum((min(_HUNDRED, f.max_weight_pct) for f in auto_funds), _ZERO)
    if auto_funds and remaining_pct > _ZERO:
        if min_sum > remaining_pct:
            errors.append(
                f"ผลรวมขั้นต่ำ (Min) ของกองทุนที่เปิดใช้งาน ({min_sum}%) เกินสัดส่วนที่เหลือ ({remaining_pct}%)"
            )
        if max_sum < remaining_pct:
            errors.append(
                f"ผลรวมเพดานสูงสุด (Max) ของกองทุนที่เปิดใช้งาน ({max_sum}%) น้อยกว่าสัดส่วนที่เหลือ ({remaining_pct}%)"
            )
    for f in auto_funds:
        if f.min_weight_pct > f.max_weight_pct:
            errors.append(f"กองทุน {f.fund_code} มี Min ({f.min_weight_pct}%) มากกว่า Max ({f.max_weight_pct}%)")
    return step, locked_funds, auto_funds, locked_weights, remaining_pct


def _score_funds(inp: PvdOptimizationInput, auto_funds: List[PvdFundSpec]) -> List[dict]:
    # 1. Score all included funds
    scored = []
    for f in auto_funds:
        metrics = inp.metrics_by_code.get(
            f.fund_code,
            PvdFundMetrics(
                fund_code=f.fund_code,
                annualized_vol_pct=DEFAULT_ASSET_CLASS_VOL_PCT.get(f.asset_class, Decimal("14.5")),
            ),
        )
        scored.append(_score_auto_fund(f, metrics, inp))
    return scored


def _divide_by_budget(
    inp: PvdOptimizationInput, warnings: List[str], auto_funds: List[PvdFundSpec], remaining_pct: Decimal,
    scored: List[dict],
) -> Tuple[Dict[str, List[dict]], Dict[str, Decimal], Dict[str, Decimal]]:
    """First weights: the budget of each kind of asset, then by score inside it."""
    # 2. Allocate remaining_pct across open asset buckets
    budgets = _resolve_top_level_budgets(inp)
    buckets_present: Dict[str, List[dict]] = {
        "equity": [x for x in scored if x["bucket"] in ("equity", "mixed")],
        "fixed": [x for x in scored if x["bucket"] == "fixed"],
        "gold": [x for x in scored if x["bucket"] == "gold"],
    }

    open_bucket_budgets: Dict[str, Decimal] = {}
    missing_buckets: List[str] = []
    bucket_th_labels = {"equity": "หุ้น", "fixed": "ตราสารหนี้/ตลาดเงิน", "gold": "ทองคำ"}
    for b_name in ("equity", "fixed", "gold"):
        if buckets_present[b_name]:
            open_bucket_budgets[b_name] = budgets[b_name]
        elif budgets[b_name] > _ZERO and remaining_pct > _ZERO:
            missing_buckets.append(bucket_th_labels[b_name])

    if missing_buckets:
        warnings.append(
            f"ไม่มีกองทุนที่เปิดใช้งานในกลุ่ม {', '.join(missing_buckets)} — "
            "ระบบเกลี่ยสัดส่วนไปยังกลุ่มสินทรัพย์อื่นที่เปิดใช้งานอยู่โดยอัตโนมัติ"
        )

    # If a bucket has budget 0 (e.g. gold budget=0) but open funds exist and other buckets are missing, ensure sum > 0
    open_budget_sum = sum(open_bucket_budgets.values(), _ZERO)
    if open_budget_sum <= _ZERO and auto_funds:
        for b_name, items in buckets_present.items():
            if items:
                open_bucket_budgets[b_name] = _ONE
        open_budget_sum = sum(open_bucket_budgets.values(), _ZERO)

    bucket_targets: Dict[str, Decimal] = {}
    raw_auto_weights: Dict[str, Decimal] = {f.fund_code: _ZERO for f in auto_funds}
    for b_name, b_budget in open_bucket_budgets.items():
        bucket_target = (b_budget / open_budget_sum) * remaining_pct
        bucket_targets[b_name] = bucket_target
        items = buckets_present[b_name]
        score_sum = sum((x["score"] for x in items), _ZERO)
        if score_sum <= _ZERO:
            for x in items:
                raw_auto_weights[x["spec"].fund_code] = bucket_target / Decimal(len(items))
        else:
            for x in items:
                raw_auto_weights[x["spec"].fund_code] = (x["score"] / score_sum) * bucket_target
    return buckets_present, bucket_targets, raw_auto_weights


def _fill_places(
    inp: PvdOptimizationInput, buckets_present: Dict[str, List[dict]], raw_auto_weights: Dict[str, Decimal],
    specs_by_code: Dict[str, PvdFundSpec], keep_set: set[str], target_slots: Dict[str, int],
) -> None:
    """The best fund of each kind first, then those that move least like the ones already kept."""
    # Fill each bucket up to its proportional target_slots (Champion first, then correlation-diversified)
    for b_name in ("equity", "fixed", "gold"):
        goal_slots = target_slots.get(b_name, 0)
        bucket_items = buckets_present.get(b_name, [])
        bucket_kept = [x["spec"].fund_code for x in bucket_items if x["spec"].fund_code in keep_set]
        if len(bucket_kept) < goal_slots:
            b_candidates = [
                x["spec"].fund_code
                for x in bucket_items
                if x["spec"].fund_code not in keep_set
            ]
            if not bucket_kept and b_candidates:
                if b_name == "equity":
                    b_candidates.sort(
                        key=lambda c: (0 if _is_core_equity(specs_by_code[c]) else 1, -raw_auto_weights[c], c)
                    )
                else:
                    b_candidates.sort(key=lambda c: (-raw_auto_weights[c], c))
                champ = b_candidates[0]
                keep_set.add(champ)
                bucket_kept.append(champ)

            while len(bucket_kept) < goal_slots:
                rem_cands = [
                    x["spec"].fund_code
                    for x in bucket_items
                    if x["spec"].fund_code not in keep_set
                ]
                if not rem_cands:
                    break
                if keep_set:
                    kept_sat_classes = (
                        {
                            specs_by_code[k].asset_class
                            for k in keep_set
                            if not _is_core_equity(specs_by_code[k])
                        }
                        if b_name == "equity"
                        else set()
                    )
                    best_c = min(
                        rem_cands,
                        key=lambda c: (
                            -(
                                raw_auto_weights[c]
                                * _clamp_decimal(
                                    _ONE
                                    - Decimal("0.25")
                                    * max(
                                        _ZERO,
                                        sum(
                                            (
                                                _lookup_pair_correlation(c, k, specs_by_code, inp.pairwise_correlations)
                                                for k in keep_set
                                            ),
                                            _ZERO,
                                        )
                                        / Decimal(len(keep_set)),
                                    ),
                                    Decimal("0.55"),
                                    Decimal("1.10"),
                                )
                                * (
                                    Decimal("0.80")
                                    if (
                                        b_name == "equity"
                                        and not _is_core_equity(specs_by_code[c])
                                        and specs_by_code[c].asset_class in kept_sat_classes
                                    )
                                    else _ONE
                                )
                            ),
                            -raw_auto_weights[c],
                            c,
                        ),
                    )
                else:
                    best_c = min(rem_cands, key=lambda c: (-raw_auto_weights[c], c))
                keep_set.add(best_c)
                bucket_kept.append(best_c)


def _limit_fund_count(
    inp: PvdOptimizationInput, locked_funds: List[PvdFundSpec], auto_funds: List[PvdFundSpec],
    locked_weights: Dict[str, Decimal], remaining_pct: Decimal, buckets_present: Dict[str, List[dict]],
    bucket_targets: Dict[str, Decimal], raw_auto_weights: Dict[str, Decimal], specs_by_code: Dict[str, PvdFundSpec],
    effective_min_active: Decimal,
) -> Tuple[Dict[str, List[dict]], Dict[str, Decimal]]:
    """Keep at most `max_active_funds`, the best of each kind first."""
    surviving_buckets: Dict[str, List[dict]] = {b_name: list(items) for b_name, items in buckets_present.items()}
    effective_bucket_targets: Dict[str, Decimal] = dict(bucket_targets)

    if inp.max_active_funds is not None and inp.max_active_funds > 0 and remaining_pct > _ZERO:
        locked_active_count = sum(1 for v in locked_weights.values() if v > _ZERO)
        allowed_auto_slots = max(1, inp.max_active_funds - locked_active_count)
        mandatory_auto = [f.fund_code for f in auto_funds if f.min_weight_pct > _ZERO]
        if len(mandatory_auto) < allowed_auto_slots and len(auto_funds) > allowed_auto_slots:
            keep_set = set(mandatory_auto)
            target_slots = _allocate_bucket_slots(
                bucket_targets=bucket_targets,
                buckets_present=buckets_present,
                mandatory_codes=keep_set,
                locked_funds=locked_funds,
                locked_weights=locked_weights,
                allowed_auto_slots=allowed_auto_slots,
                effective_min_active=effective_min_active,
            )

            _fill_places(inp, buckets_present, raw_auto_weights, specs_by_code, keep_set, target_slots)

            # Verify max_weight sum of keep_set >= remaining_pct before pruning
            keep_max_sum = sum((f.max_weight_pct for f in auto_funds if f.fund_code in keep_set), _ZERO)
            if keep_max_sum >= remaining_pct:
                surviving_buckets = {
                    b_name: [x for x in items if x["spec"].fund_code in keep_set]
                    for b_name, items in buckets_present.items()
                }
                surviving_budget_sum = sum(
                    (bucket_targets[b] for b, items in surviving_buckets.items() if items),
                    _ZERO,
                )
                for c in list(raw_auto_weights.keys()):
                    if c not in keep_set:
                        raw_auto_weights[c] = _ZERO
                if surviving_budget_sum > _ZERO:
                    effective_bucket_targets = {
                        b_name: (bucket_targets[b_name] / surviving_budget_sum) * remaining_pct
                        for b_name, s_items in surviving_buckets.items()
                        if s_items and b_name in bucket_targets
                    }
    return surviving_buckets, effective_bucket_targets


def _weigh_within_buckets(
    inp: PvdOptimizationInput, raw_auto_weights: Dict[str, Decimal], specs_by_code: Dict[str, PvdFundSpec],
    effective_min_active: Decimal, surviving_buckets: Dict[str, List[dict]],
    effective_bucket_targets: Dict[str, Decimal],
) -> Tuple[set[str], Dict[str, Decimal]]:
    """Equal risk for shares under risk parity, else by score; then the core and satellite limits."""
    # 3b. Apply True ERC (for risk_parity equity bucket) or score-proportional bucket weights, plus Core-Satellite guardrails
    erc_applied_codes: set[str] = set()
    erc_delta_by_code: Dict[str, Decimal] = {}
    score_baseline_equity: Dict[str, Decimal] = {}
    for b_name, s_items in surviving_buckets.items():
        if not s_items or b_name not in effective_bucket_targets:
            continue
        b_target = effective_bucket_targets[b_name]
        s_score_sum = sum((x["score"] for x in s_items), _ZERO)
        if inp.strategy == "risk_parity" and b_name == "equity" and len(s_items) >= 2:
            if s_score_sum <= _ZERO:
                for x in s_items:
                    score_baseline_equity[x["spec"].fund_code] = b_target / Decimal(len(s_items))
            else:
                for x in s_items:
                    score_baseline_equity[x["spec"].fund_code] = (x["score"] / s_score_sum) * b_target
            erc_weights = _compute_erc_bucket_weights(
                s_items=s_items,
                target_pct=b_target,
                specs_by_code=specs_by_code,
                pairwise_correlations=inp.pairwise_correlations,
            )
            for c, w_val in erc_weights.items():
                raw_auto_weights[c] = w_val
                erc_applied_codes.add(c)
        else:
            if s_score_sum <= _ZERO:
                for x in s_items:
                    raw_auto_weights[x["spec"].fund_code] = b_target / Decimal(len(s_items))
            else:
                for x in s_items:
                    raw_auto_weights[x["spec"].fund_code] = (x["score"] / s_score_sum) * b_target

    surviving_equity_items = surviving_buckets.get("equity", [])
    if len(surviving_equity_items) >= 2 and effective_bucket_targets.get("equity", _ZERO) > _ZERO:
        _apply_core_satellite_guardrails(
            raw_auto_weights=raw_auto_weights,
            surviving_equity_specs=[x["spec"] for x in surviving_equity_items],
            equity_target=effective_bucket_targets["equity"],
            strategy=inp.strategy,
            effective_min_active=effective_min_active,
        )
        if erc_applied_codes:
            _apply_core_satellite_guardrails(
                raw_auto_weights=score_baseline_equity,
                surviving_equity_specs=[x["spec"] for x in surviving_equity_items],
                equity_target=effective_bucket_targets["equity"],
                strategy=inp.strategy,
                effective_min_active=effective_min_active,
            )
            for c in erc_applied_codes:
                erc_delta_by_code[c] = (raw_auto_weights.get(c, _ZERO) - score_baseline_equity.get(c, _ZERO)).quantize(
                    _TWO_DP
                )
    return erc_applied_codes, erc_delta_by_code


def _drop_small_weights(
    step: Decimal, auto_funds: List[PvdFundSpec], remaining_pct: Decimal, raw_auto_weights: Dict[str, Decimal],
    effective_min_active: Decimal,
) -> None:
    # 4. Iteratively prune sub-threshold dust weights below min_active_weight_pct
    if effective_min_active > step and remaining_pct >= effective_min_active:
        for _ in range(len(auto_funds)):
            active_items = [(c, w) for c, w in raw_auto_weights.items() if w > _ZERO]
            if len(active_items) <= 1:
                break
            total_active_w = sum((w for _, w in active_items), _ZERO)
            if total_active_w <= _ZERO:
                break
            # Only prune optional funds (min_weight_pct == 0)
            prunable = []
            for c, w in active_items:
                spec_c = next(f for f in auto_funds if f.fund_code == c)
                scaled_pct = (w / total_active_w) * remaining_pct
                if spec_c.min_weight_pct == _ZERO and scaled_pct < effective_min_active:
                    prunable.append((scaled_pct, c))
            if not prunable:
                break
            prunable.sort()
            victim = prunable[0][1]
            # Check remaining max cap allows dropping victim
            rem_max = sum(
                (f.max_weight_pct for f in auto_funds if f.fund_code != victim and raw_auto_weights[f.fund_code] > _ZERO),
                _ZERO,
            )
            if rem_max >= remaining_pct:
                raw_auto_weights[victim] = _ZERO
            else:
                break


def _explain_weights(
    inp: PvdOptimizationInput, locked_weights: Dict[str, Decimal], scored: List[dict], effective_min_active: Decimal,
    erc_applied_codes: set[str], erc_delta_by_code: Dict[str, Decimal], closed_auto: Dict[str, Decimal],
) -> Tuple[Dict[str, Decimal], Dict[str, PvdWeightAttribution]]:
    """The final weight of every fund and what it is made of."""
    # Combine locked + auto + excluded = exact 100%
    target_weights: Dict[str, Decimal] = {}
    attributions: Dict[str, PvdWeightAttribution] = {}
    scored_by_code = {x["spec"].fund_code: x for x in scored}

    for f in inp.funds:
        code = f.fund_code
        if f.selection_mode == "exclude":
            target_weights[code] = _ZERO
            cur_w = inp.metrics_by_code.get(code, PvdFundMetrics(code)).current_weight_pct
            reason = "ผู้ใช้เลือกไม่รวมกองทุนนี้ (แนะนำสับเปลี่ยนออก 0%)" if cur_w > _ZERO else "ผู้ใช้เลือกไม่รวมกองทุนนี้"
            attributions[code] = PvdWeightAttribution(
                saa_base_pct=_ZERO,
                macro_tilt_pct=_ZERO,
                ai_tilt_pct=_ZERO,
                overlap_adjustment_pct=_ZERO,
                risk_parity_adjustment_pct=_ZERO,
                final_weight_pct=_ZERO,
                summary_reason=reason,
            )
        elif f.selection_mode == "lock":
            lw = locked_weights[code].quantize(_TWO_DP)
            target_weights[code] = lw
            attributions[code] = PvdWeightAttribution(
                saa_base_pct=lw,
                macro_tilt_pct=_ZERO,
                ai_tilt_pct=_ZERO,
                overlap_adjustment_pct=_ZERO,
                risk_parity_adjustment_pct=_ZERO,
                final_weight_pct=lw,
                summary_reason=f"ล็อกสัดส่วนคงที่ตามที่ผู้ใช้กำหนด ({lw}%)",
            )
        else:
            w = closed_auto.get(code, _ZERO).quantize(_TWO_DP)
            target_weights[code] = w
            info = scored_by_code.get(code)
            if w <= _ZERO:
                attributions[code] = PvdWeightAttribution(
                    saa_base_pct=_ZERO,
                    macro_tilt_pct=_ZERO,
                    ai_tilt_pct=_ZERO,
                    overlap_adjustment_pct=_ZERO,
                    risk_parity_adjustment_pct=_ZERO,
                    final_weight_pct=_ZERO,
                    summary_reason=f"ตัดออกเพื่อคุมจำนวนกองและขั้นต่ำ ({effective_min_active}% / สูงสุด {inp.max_active_funds or '-'} กอง)",
                )
            else:
                macro_pct = (info["macro_component"] * Decimal("8")).quantize(_TWO_DP) if info else _ZERO
                ai_pct = info["ai_tilt_clamped"].quantize(_TWO_DP) if info else _ZERO
                overlap_pct = (-info["overlap_penalty"] * Decimal("12")).quantize(_TWO_DP) if info else _ZERO
                rp_pct = erc_delta_by_code.get(code, _ZERO)
                saa_base = (w - macro_pct - ai_pct - overlap_pct - rp_pct).quantize(_TWO_DP)
                if saa_base < _ZERO:
                    saa_base = _ZERO
                reason_parts = [f"ฐาน {saa_base}%"]
                if info and info.get("is_core_equity") and info.get("bucket") == "equity":
                    reason_parts[0] = f"ฐาน (Core หลัก) {saa_base}%"
                if code in erc_applied_codes:
                    if rp_pct != _ZERO:
                        reason_parts.append(f"ERC Risk-Parity {'+' if rp_pct > 0 else ''}{rp_pct}%")
                    else:
                        reason_parts.append("ERC Risk-Parity")
                elif inp.strategy == "risk_parity" and info:
                    if info.get("bucket") == "fixed":
                        reason_parts.append("Risk-Balanced (Duration)")
                    elif info.get("bucket") in ("gold", "equity", "mixed"):
                        reason_parts.append("Risk-Balanced")
                if macro_pct != _ZERO:
                    reason_parts.append(f"Macro {'+' if macro_pct > 0 else ''}{macro_pct}%")
                if ai_pct != _ZERO:
                    reason_parts.append(f"AI {'+' if ai_pct > 0 else ''}{ai_pct}%")
                if overlap_pct != _ZERO:
                    reason_parts.append(f"Overlap {overlap_pct}%")
                if info and info["overlap_reason"]:
                    reason_parts.append(f"({info['overlap_reason']})")
                attributions[code] = PvdWeightAttribution(
                    saa_base_pct=saa_base,
                    macro_tilt_pct=macro_pct,
                    ai_tilt_pct=ai_pct,
                    overlap_adjustment_pct=overlap_pct,
                    risk_parity_adjustment_pct=rp_pct,
                    final_weight_pct=w,
                    summary_reason=" · ".join(reason_parts),
                )
    return target_weights, attributions


def _monthly_weights(
    inp: PvdOptimizationInput, step: Decimal, target_weights: Dict[str, Decimal],
) -> Dict[str, Decimal]:
    """Where new monthly money goes: to funds under their target when no switch is worth it."""
    # 6. Compute Smart Monthly DCA weights
    current_weights = {
        f.fund_code: inp.metrics_by_code.get(f.fund_code, PvdFundMetrics(f.fund_code)).current_weight_pct
        for f in inp.funds
    }
    active_share = compute_bucket_active_share_pct(current_weights, target_weights)
    has_excluded_held = any(
        f.selection_mode == "exclude" and current_weights.get(f.fund_code, _ZERO) > _ZERO
        for f in inp.funds
    )

    if not has_excluded_held and active_share < inp.min_switch_drift_pct and active_share > _ZERO:
        # Bias new monthly money toward underweight active funds
        raw_dca: Dict[str, Decimal] = {}
        for f in inp.funds:
            code = f.fund_code
            tgt = target_weights.get(code, _ZERO)
            if tgt <= _ZERO or f.selection_mode == "exclude":
                raw_dca[code] = _ZERO
            else:
                gap = max(_ZERO, tgt - current_weights.get(code, _ZERO))
                raw_dca[code] = (tgt * Decimal("0.35")) + (gap * Decimal("2.0"))
        dca_weights = _close_weights_to_step_target(raw_dca, _HUNDRED, step)
    else:
        dca_weights = dict(target_weights)
    return dca_weights


def optimize_pvd_allocation(inp: PvdOptimizationInput) -> PvdOptimizationResult:
    """Deterministically optimize PVD weights in exact Decimal step_size_pct increments summing to 100%."""
    state_hash = _compute_input_state_hash(inp)
    errors: List[str] = []
    warnings: List[str] = []

    if not inp.funds:
        errors.append("ยังไม่มีรายการกองทุน PVD ที่เลือกได้ กรุณาเพิ่มหรือ Seed กองทุนก่อน")

    step, locked_funds, auto_funds, locked_weights, remaining_pct = _check_request(inp, errors)

    if errors:
        zero_weights = {f.fund_code: _ZERO for f in inp.funds}
        current_weights = {
            f.fund_code: inp.metrics_by_code.get(f.fund_code, PvdFundMetrics(f.fund_code)).current_weight_pct
            for f in inp.funds
        }
        empty_exp = _build_exposure_snapshot(inp=inp, pvd_weights_pct=current_weights)
        return PvdOptimizationResult(
            portfolio_id=inp.portfolio_id,
            state_hash=state_hash,
            is_valid=False,
            blocking_errors=errors,
            warnings=warnings,
            recommendations=[],
            existing_weights_pct=zero_weights,
            monthly_dca_weights_pct=zero_weights,
            active_share_pct=_ZERO,
            switch_recommended=False,
            switch_reason="",
            before_exposure=empty_exp,
            after_exposure=empty_exp,
            ai_signals_applied=bool(inp.ai_signals),
        )

    scored = _score_funds(inp, auto_funds)
    buckets_present, bucket_targets, raw_auto_weights = _divide_by_budget(
        inp, warnings, auto_funds, remaining_pct, scored,
    )

    # 3. Enforce max_active_funds while preserving open asset buckets >= min_active_weight_pct,
    #    Core-First Equity champion selection, Correlation-Aware diversification, True ERC, & Core-Satellite guardrails.
    specs_by_code = {f.fund_code: f for f in inp.funds}
    effective_min_active = max(inp.min_active_weight_pct, step)
    surviving_buckets, effective_bucket_targets = _limit_fund_count(
        inp, locked_funds, auto_funds, locked_weights, remaining_pct, buckets_present, bucket_targets,
        raw_auto_weights, specs_by_code, effective_min_active,
    )
    erc_applied_codes, erc_delta_by_code = _weigh_within_buckets(
        inp, raw_auto_weights, specs_by_code, effective_min_active, surviving_buckets, effective_bucket_targets,
    )
    _drop_small_weights(step, auto_funds, remaining_pct, raw_auto_weights, effective_min_active)

    # 5. Discrete Step Rounding Closure to exact remaining_pct
    min_bounds = {f.fund_code: f.min_weight_pct for f in auto_funds}
    max_bounds = {f.fund_code: f.max_weight_pct for f in auto_funds}
    # For pruned funds (raw == 0), set max_bound=0 unless needed
    for c, w in raw_auto_weights.items():
        if w <= _ZERO and min_bounds[c] <= _ZERO:
            max_bounds[c] = _ZERO

    closed_auto = _close_weights_to_step_target(
        raw_auto_weights,
        remaining_pct,
        step,
        min_bounds=min_bounds,
        max_bounds=max_bounds,
    )

    target_weights, attributions = _explain_weights(
        inp, locked_weights, scored, effective_min_active, erc_applied_codes, erc_delta_by_code, closed_auto,
    )
    dca_weights = _monthly_weights(inp, step, target_weights)

    return _finalize_result(
        inp=inp,
        target_weights_pct=target_weights,
        dca_weights_pct=dca_weights,
        attributions=attributions,
        warnings=warnings,
        state_hash=state_hash,
    )


def evaluate_custom_pvd_weights(
    inp: PvdOptimizationInput,
    custom_weights_pct: Dict[str, Decimal],
) -> PvdOptimizationResult:
    """Evaluate user-supplied What-If weights against PVD Look-Through & Risk metrics."""
    state_hash = _compute_input_state_hash(inp)
    errors: List[str] = []
    warnings: List[str] = []

    step = inp.step_size_pct if inp.step_size_pct > _ZERO else _ONE
    normalized: Dict[str, Decimal] = {}
    total = _ZERO

    for f in inp.funds:
        raw_w = _d(custom_weights_pct.get(f.fund_code), _ZERO)
        if raw_w < _ZERO or raw_w > _HUNDRED:
            errors.append(f"สัดส่วน What-If ของ {f.fund_code} ({raw_w}%) ต้องอยู่ระหว่าง 0–100")
        if f.selection_mode == "exclude" and raw_w > _ZERO:
            warnings.append(f"กองทุน {f.fund_code} ถูกตั้งสถานะไม่รวม (Exclude) แต่ What-If ระบุไว้ {raw_w}%")
        normalized[f.fund_code] = raw_w
        total += raw_w

    if abs(total - _HUNDRED) > Decimal("0.01"):
        errors.append(f"ผลรวมสัดส่วน What-If ต้องเท่ากับ 100% (ปัจจุบันได้ {total.quantize(_TWO_DP)}%)")

    if errors:
        zero_weights = {f.fund_code: _ZERO for f in inp.funds}
        current_weights = {
            f.fund_code: inp.metrics_by_code.get(f.fund_code, PvdFundMetrics(f.fund_code)).current_weight_pct
            for f in inp.funds
        }
        empty_exp = _build_exposure_snapshot(inp=inp, pvd_weights_pct=current_weights)
        return PvdOptimizationResult(
            portfolio_id=inp.portfolio_id,
            state_hash=state_hash,
            is_valid=False,
            blocking_errors=errors,
            warnings=warnings,
            recommendations=[],
            existing_weights_pct=zero_weights,
            monthly_dca_weights_pct=zero_weights,
            active_share_pct=_ZERO,
            switch_recommended=False,
            switch_reason="",
            before_exposure=empty_exp,
            after_exposure=empty_exp,
            ai_signals_applied=False,
        )

    attributions = {
        f.fund_code: PvdWeightAttribution(
            saa_base_pct=normalized[f.fund_code].quantize(_TWO_DP),
            macro_tilt_pct=_ZERO,
            ai_tilt_pct=_ZERO,
            overlap_adjustment_pct=_ZERO,
            risk_parity_adjustment_pct=_ZERO,
            final_weight_pct=normalized[f.fund_code].quantize(_TWO_DP),
            summary_reason="ปรับสัดส่วนทดลองด้วยตนเอง (What-If)",
        )
        for f in inp.funds
    }
    return _finalize_result(
        inp=inp,
        target_weights_pct=normalized,
        dca_weights_pct=normalized,
        attributions=attributions,
        warnings=warnings,
        state_hash=state_hash,
    )
