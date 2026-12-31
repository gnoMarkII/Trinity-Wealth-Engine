"""Check what came in, and sort it into holdings, cash and buckets."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Dict, List, Mapping, Optional

from core.equity_analytics.analysis_view import AnalysisView
from core.portfolio.security_identity import bare_symbol
from core.portfolio_advisory.guardrails import (
    check_future_date_anomaly,
    check_macro_cross_scale_drift,
    resolve_holding_currency_and_market,
    safe_decimal,
    validate_bucket_target_sum,
    validate_fx_rate,
)
from core.portfolio_advisory.models import AdvisoryDataMode, DataAnomalyWarning


@dataclass(frozen=True)
class Cash:
    thb: Decimal
    usd: Decimal
    by_bucket_thb: Dict[str, Decimal]

    def total_thb(self, fx_rate: Optional[Decimal]) -> Decimal:
        return self.thb + self.usd_in_thb(fx_rate)

    def usd_in_thb(self, fx_rate: Optional[Decimal]) -> Decimal:
        # There is no rate only when nothing is in dollars, so the dollars are 0 then.
        return self.usd * fx_rate if fx_rate is not None else Decimal("0")


@dataclass(frozen=True)
class Buckets:
    target_pct: Dict[str, Decimal]
    names: Dict[str, str]
    holding_counts: Dict[str, int]
    actual_thb: Dict[str, Decimal]
    unassigned_thb: Decimal


def extract(obj: Any, key: str, default: Any = None) -> Any:
    """Safely extracts a field from a dataclass, pydantic model, dict, or mock."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    val = getattr(obj, key, default)
    if val is None or val.__class__.__name__ == "MagicMock":
        return default
    return val


def look_through_exposures(look_through_summary: Any) -> List[Any]:
    for key in ("holdings_exposure", "top_overlapped_stocks", "top_holdings"):
        if exposures := extract(look_through_summary, key):
            return list(exposures)
    return []


def stock_values_thb(holdings: List[Any], look_through_summary: Any, total_nav_thb: Decimal) -> Dict[str, Decimal]:
    """Value of each stock in the whole portfolio: held directly, or with its share inside funds when that is known."""
    values: Dict[str, Decimal] = {}
    for h in holdings:
        symbol = bare_symbol(str(getattr(h, "symbol", "")).strip().upper())
        values[symbol] = values.get(symbol, Decimal("0")) + safe_decimal(getattr(h, "market_value_thb", None))
    for exposure in look_through_exposures(look_through_summary):
        symbol = bare_symbol(str(extract(exposure, "ticker") or "").strip().upper())
        if symbol in values:
            weight = safe_decimal(extract(exposure, "total_weight_pct"), quantum="0.0001")
            values[symbol] = max(values[symbol], weight / Decimal("100") * total_nav_thb)
    return values


def data_mode_of(macro_direction: Optional[Any], equity_sidecars: Optional[Mapping[str, AnalysisView]]) -> AdvisoryDataMode:
    """How much the advice can rest on (S4)."""
    if not equity_sidecars:
        return AdvisoryDataMode.PORTFOLIO_BUCKET_ONLY
    return AdvisoryDataMode.PORTFOLIO_PLUS_MICRO if macro_direction is None else AdvisoryDataMode.FULL_CROSS_SCALE


def macro_date_warnings(macro_direction: Optional[Any], sector_rotation_snapshot: Optional[Any]) -> List[DataAnomalyWarning]:
    """Macro Temporal Checks (T1, T3)."""
    if not macro_direction:
        return []
    evaluated_at = extract(macro_direction, "evaluated_at")
    in_future = check_future_date_anomaly(evaluated_at)
    sector_as_of = extract(sector_rotation_snapshot, "as_of_date") if sector_rotation_snapshot else None
    _, drifted = check_macro_cross_scale_drift(evaluated_at, sector_as_of)
    return [*([in_future] if in_future else []), *drifted]


def read_fx_rate(portfolio_state: Any, warnings: List[DataAnomalyWarning]) -> Optional[Decimal]:
    """The USD/THB rate (I2). Fails closed: without a real one, dollars cannot be put into THB weights."""
    raw_fx = getattr(portfolio_state.summary, "usd_thb_rate", None) if hasattr(portfolio_state, "summary") else None
    if not isinstance(raw_fx, (int, float, str, Decimal)):
        fx_rates = getattr(portfolio_state, "fx_rates", None)
        if isinstance(fx_rates, dict):
            raw_fx = fx_rates.get("USDTHB") or fx_rates.get("USD_THB")
    fx_rate, fx_warn = validate_fx_rate(safe_decimal(raw_fx, default=None, quantum="0.0001"))
    if fx_warn:
        warnings.append(fx_warn)
    if fx_rate is None:
        usd_symbols = _usd_exposed_symbols(getattr(portfolio_state, "holdings", []) or [])
        if usd_symbols:
            raise ValueError(
                "ไม่มีอัตรา USD/THB ที่ใช้ได้ (ต้องอยู่ในช่วง 20-60) แต่พอร์ตมีสินทรัพย์ USD "
                f"({', '.join(usd_symbols)}) — อัปเดตอัตรา USD/THB ก่อนขอคำแนะนำ"
            )
    return fx_rate


def _is_held(holding: Any) -> bool:
    status = extract(holding, "status")
    if isinstance(status, str) and status.lower() in ("archived", "inactive"):
        return False
    return safe_decimal(getattr(holding, "units", None), quantum="0.0001") > Decimal("0")


def _cash_currency(holding: Any) -> Optional[str]:
    """THB or USD when the holding is cash."""
    symbol = str(getattr(holding, "symbol", "")).strip().upper()
    asset_type = str(getattr(holding, "asset_type", "")).strip().lower()
    if symbol in ("CASH_THB", "THB") or asset_type == "cash_thb":
        return "THB"
    if symbol in ("CASH_USD", "USD") or asset_type == "cash_usd":
        return "USD"
    if asset_type == "cash":
        return "USD" if str(getattr(holding, "currency", "THB")).strip().upper() == "USD" else "THB"
    return None


def _usd_exposed_symbols(holdings: List[Any]) -> List[str]:
    """Active holdings (USD cash included) whose value depends on the USD/THB rate."""
    return sorted({
        str(getattr(h, "symbol", "")).strip().upper() for h in holdings
        if _is_held(h) and (_cash_currency(h) or resolve_holding_currency_and_market(h)[1]) == "USD"
    })


def split_cash(portfolio_state: Any, fx_rate: Optional[Decimal]) -> tuple[List[Any], Cash]:
    """The active holdings without cash, and the cash of both currencies (D2)."""
    holdings: List[Any] = []
    amounts = {"THB": Decimal("0"), "USD": Decimal("0")}
    by_bucket: Dict[str, Decimal] = {}
    for h in getattr(portfolio_state, "holdings", []) or []:
        if not _is_held(h):
            continue
        currency = _cash_currency(h)
        if currency is None:
            holdings.append(h)
            continue
        amount = safe_decimal(extract(h, f"market_value_{currency.lower()}") or extract(h, "units"))
        amounts[currency] += amount
        bucket = extract(h, "bucket_id")
        if isinstance(bucket, str) and bucket:
            by_bucket[bucket] = by_bucket.get(bucket, Decimal("0")) + (amount * fx_rate if currency == "USD" else amount)

    if hasattr(portfolio_state, "summary") and portfolio_state.summary:
        summary_cash = safe_decimal(getattr(portfolio_state.summary, "cash_balance_thb", None))
        if amounts["THB"] == Decimal("0") and summary_cash > Decimal("0"):
            amounts["THB"] = summary_cash
    return holdings, Cash(amounts["THB"], amounts["USD"], by_bucket)


def _bucket_targets(portfolio_state: Any) -> List[Any]:
    """`allocation_targets` of the portfolio, or `buckets`."""
    targets = getattr(portfolio_state, "allocation_targets", None)
    if isinstance(targets, (list, tuple)) and len(targets) > 0:
        return list(targets)
    buckets = getattr(portfolio_state, "buckets", None)
    return list(buckets) if isinstance(buckets, (list, tuple)) else []


def read_buckets(
    portfolio_state: Any, holdings: List[Any], cash: Cash, fx_rate: Optional[Decimal], warnings: List[DataAnomalyWarning],
) -> Buckets:
    """The target of every bucket (I3) and what is in it; money outside them has a place of its own."""
    targets = _bucket_targets(portfolio_state)
    _, sum_warn = validate_bucket_target_sum(targets)
    if sum_warn:
        warnings.append(sum_warn)

    target_pct: Dict[str, Decimal] = {}
    names: Dict[str, str] = {}
    for b in targets:
        bucket = str(extract(b, "bucket_id") or extract(b, "id") or "")
        if bucket:
            target_pct[bucket] = safe_decimal(extract(b, "target_percent"), quantum="0.01")
            names[bucket] = str(extract(b, "name") or bucket)

    actual = {bucket: Decimal("0") for bucket in target_pct}

    def add(bucket: str, value_thb: Decimal) -> None:
        actual[bucket] = actual.get(bucket, Decimal("0")) + value_thb

    bucketed_cash = Decimal("0")
    for bucket, value in cash.by_bucket_thb.items():
        if value > Decimal("0"):
            add(bucket, value)
            bucketed_cash += value
    unbucketed_cash = max(Decimal("0"), cash.total_thb(fx_rate) - bucketed_cash)
    if unbucketed_cash > Decimal("0"):
        add("cash" if "cash" in target_pct else "__unbucketed_cash__", unbucketed_cash)

    counts: Dict[str, int] = {}
    unassigned = Decimal("0")
    for h in holdings:
        value = safe_decimal(getattr(h, "market_value_thb", None))
        raw_bucket = extract(h, "bucket_id")
        bucket = raw_bucket.strip() if isinstance(raw_bucket, str) else ""
        if bucket:
            counts[bucket] = counts.get(bucket, 0) + 1
            add(bucket, value)
        else:
            unassigned += value
            if value > Decimal("0"):
                add("__unassigned__", value)
    return Buckets(target_pct, names, counts, actual, unassigned)
