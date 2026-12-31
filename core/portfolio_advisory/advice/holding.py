"""What is known about one holding: its size, its price, its place in a bucket, and what the analysis of the stock says."""
from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Any, Dict, List, Literal, Mapping, Optional

from core.equity_analytics.analysis_view import AnalysisView
from core.portfolio.currency_exposure import CurrencyGroup, currency_group
from core.portfolio.price_age import max_price_age_days
from core.portfolio.security_identity import bare_symbol, classify_asset_type, is_coop, same_security, symbol_lookup_variants
from core.portfolio.stock_cap import StockCap
from core.portfolio_advisory.advice.inputs import Buckets, extract
from core.portfolio_advisory.advice.overall_risk import OverallRisk
from core.portfolio_advisory.guardrails import (
    check_missing_price_policy,
    check_price_scale_anomaly,
    check_stale_portfolio_price,
    compute_live_upside,
    resolve_holding_currency_and_market,
    safe_decimal,
    verify_ticker_market_identity,
)
from core.portfolio_advisory.models import AssetEvaluationTrack, DataAnomalyWarning, QuarantinedHoldingItem
from core.portfolio_advisory.sector_mapping import normalize_to_canonical_sector


@dataclass(frozen=True)
class Holding:
    symbol: str
    bare_symbol: str
    name: str
    asset_type: str
    asset_class: str
    track: AssetEvaluationTrack
    market: str
    currency: str
    currency_group: CurrencyGroup
    units: Decimal
    price: Decimal
    price_day: Any
    value_thb: Decimal
    weight_pct: Decimal
    profit_pct: Optional[Decimal]
    sector: str
    cap: StockCap
    analysis: Optional[AnalysisView]

    @property
    def is_locked(self) -> bool:
        return self.track == AssetEvaluationTrack.TRACK_3_LOCKED_VEHICLE

    @property
    def is_fund_or_gold(self) -> bool:
        return self.track == AssetEvaluationTrack.TRACK_2_MACRO_LIQUID

    @property
    def is_direct_stock(self) -> bool:
        return self.track == AssetEvaluationTrack.TRACK_1_DIRECT_EQUITIES

    @property
    def execution_market(self) -> Literal["TH", "US", "GLOBAL"]:
        if self.is_fund_or_gold and "etf" not in self.asset_type.lower():
            return "GLOBAL"
        return "US" if self.market == "US" else "TH"


@dataclass(frozen=True)
class Place:
    """The bucket of a holding, and the holding's equal share of the bucket's target."""

    bucket_id: Any
    bucket_name: str
    bucket_target_pct: Decimal
    bucket_actual_pct: Decimal
    bucket_drift_pct: Decimal
    target_weight_pct: Decimal
    weight_drift_pct: Decimal


@dataclass(frozen=True)
class Signals:
    """What the analysis of the stock says, against the price of today; everything is unknown without an analysis."""

    core_conviction: Optional[Decimal] = None
    business_conviction: Optional[Decimal] = None
    price_stage: Optional[str] = None
    stance: Optional[str] = None
    stop_loss: Optional[Decimal] = None
    buy_zone_min: Optional[Decimal] = None
    buy_zone_max: Optional[Decimal] = None
    beta: Optional[Decimal] = None
    breached: tuple[str, ...] = ()
    is_below_stop: bool = False
    live_upside_pct: Optional[Decimal] = None


def above_zero(value: Optional[Decimal], quantum: str) -> Optional[Decimal]:
    dec = safe_decimal(value, default=None, quantum=quantum)
    return dec if dec is not None and dec > Decimal("0") else None


def _analysis_of(
    sym: str, clean_sym: str, holding_market: str, analyses: Optional[Mapping[str, AnalysisView]],
) -> Optional[AnalysisView]:
    """The analysis of the same listing: a stock of another market may have the same name."""
    if not analyses:
        return None

    candidates: List[AnalysisView] = []
    seen_ids: set[int] = set()
    preferred_keys = symbol_lookup_variants(sym, holding_market)
    for k in preferred_keys:
        if k and k in analyses:
            sc = analyses[k]
            if id(sc) not in seen_ids:
                candidates.append(sc)
                seen_ids.add(id(sc))

    for k, sc in analyses.items():
        if id(sc) in seen_ids:
            continue
        k_norm = str(k).strip().upper()
        if k_norm == sym or same_security(k_norm, clean_sym):
            candidates.append(sc)
            seen_ids.add(id(sc))

    for sc in candidates:
        if verify_ticker_market_identity(sym, holding_market, sc.ticker.strip().upper(), sc.market):
            return sc

    return None


def _track_of(asset_type: str) -> AssetEvaluationTrack:
    kind = asset_type.lower()
    if is_coop(asset_type) or any(k in kind for k in ("rmf", "ssf", "thaiesg", "pvd")):
        return AssetEvaluationTrack.TRACK_3_LOCKED_VEHICLE
    if any(k in kind for k in ("fund", "mutual_fund", "gold", "bond", "etf")):
        return AssetEvaluationTrack.TRACK_2_MACRO_LIQUID
    return AssetEvaluationTrack.TRACK_1_DIRECT_EQUITIES


def read_holding(
    h: Any,
    *,
    total_nav_thb: Decimal,
    analyses: Optional[Mapping[str, AnalysisView]],
    stock_cap: StockCap,
    fund_currency_groups: Dict[str, CurrencyGroup],
) -> Holding:
    symbol = str(getattr(h, "symbol", "")).strip().upper()
    clean_symbol = bare_symbol(symbol)
    name = str(extract(h, "company_name") or extract(h, "name") or symbol)
    asset_type = str(getattr(h, "asset_type", "Stock")).strip()
    asset_class = classify_asset_type(symbol, asset_type_raw=asset_type, name=name)
    market, currency = resolve_holding_currency_and_market(h)
    value_thb = safe_decimal(getattr(h, "market_value_thb", None))
    analysis = _analysis_of(symbol, clean_symbol, market, analyses)
    sector = (analysis.sector if analysis is not None else None) or extract(h, "sector", "Other")
    return Holding(
        symbol=symbol,
        bare_symbol=clean_symbol,
        name=name,
        asset_type=asset_type,
        asset_class=asset_class,
        track=_track_of(asset_type),
        market=market,
        currency=currency,
        currency_group=currency_group(asset_class, currency, fund_currency_groups.get(symbol)),
        units=safe_decimal(getattr(h, "units", None), quantum="0.0001"),
        price=safe_decimal(
            getattr(h, "current_price_usd" if currency == "USD" else "current_price_thb", None) or getattr(h, "current_price", None),
            quantum="0.0001",
        ),
        price_day=extract(h, "price_as_of"),
        value_thb=value_thb,
        weight_pct=(
            safe_decimal((value_thb / total_nav_thb * Decimal("100")), quantum="0.1")
            if total_nav_thb > Decimal("0")
            else Decimal("0")
        ),
        profit_pct=safe_decimal(extract(h, "unrealized_pnl_percent"), default=None, quantum="0.1"),
        sector=normalize_to_canonical_sector(sector) or "Other",
        cap=stock_cap.for_asset(asset_class),
        analysis=analysis,
    )


def find_unusable_price(h: Holding) -> Optional[tuple[DataAnomalyWarning, QuarantinedHoldingItem]]:
    """No price at all (Ch. 8, p. 57), or one of another scale than in the analysis: nothing may be advised on it."""
    analysed_price = safe_decimal(h.analysis.price if h.analysis is not None else None, default=None, quantum="0.0001")
    warning = check_missing_price_policy(
        current_price_native=h.price, holding_units=h.units, asset_type=h.asset_type, ticker=h.symbol,
    )
    details = f"Holding units={h.units}, Current price={h.price}"
    if not warning:
        warning = check_price_scale_anomaly(h.price, analysed_price, ticker=h.symbol)
        details = f"Portfolio price={h.price}, Sidecar price={analysed_price}"
    if not warning:
        return None
    return warning, QuarantinedHoldingItem(
        symbol=h.symbol,
        reason=warning.message,
        guardrail_code=warning.guardrail_code,
        current_value_thb=h.value_thb,
        details=details,
    )


def stale_price_limit(h: Holding, warnings: List[DataAnomalyWarning]) -> Optional[int]:
    """The age limit in days that the price is past (T2), or None when it can be acted on.

    A provident fund is valued from its statement and a cooperative share at what was paid for it, not from a market price.
    """
    if "pvd" in h.asset_type.lower() or h.symbol.startswith("PVD_") or is_coop(h.asset_type):
        return None
    limit = max_price_age_days(h.asset_type, h.currency)
    is_stale, warning = check_stale_portfolio_price(
        h.price_day, h.analysis.analysis_date if h.analysis is not None else None, limit)
    if warning:
        warnings.append(replace(warning, ticker=h.symbol))
    return limit if is_stale else None


def read_signals(h: Holding) -> Signals:
    analysis = h.analysis
    if analysis is None:
        return Signals()
    breached = []
    for sign in analysis.warning_signs:
        level = above_zero(sign.threshold, "0.0001")
        if level and ("STOP_LOSS" in sign.sign_id or "Support" in sign.metric_name) and h.price < level:
            breached.append(f"Breached Stop Level ({h.price} < {level})")
    stop_loss = safe_decimal(analysis.stop_loss, default=None, quantum="0.0001")
    target_price = safe_decimal(analysis.target_price_12m, default=None, quantum="0.0001")
    return Signals(
        core_conviction=safe_decimal(analysis.core_conviction, default=None, quantum="0.1"),
        business_conviction=safe_decimal(analysis.business_conviction, default=None, quantum="0.1"),
        price_stage=analysis.price_stage,
        stance=analysis.action_stance,
        stop_loss=stop_loss,
        buy_zone_min=safe_decimal(analysis.buy_zone_min, default=None, quantum="0.0001"),
        buy_zone_max=safe_decimal(analysis.buy_zone_max, default=None, quantum="0.0001"),
        beta=above_zero(analysis.beta, "0.01"),
        breached=tuple(breached),
        is_below_stop=bool(stop_loss and stop_loss > Decimal("0") and h.price < stop_loss),
        live_upside_pct=compute_live_upside(h.price, target_price),  # T5: Live Upside Re-anchoring
    )


def find_place(bucket_id: Any, h: Holding, buckets: Buckets, risk: OverallRisk) -> Place:
    bucket = str(bucket_id)
    target_weight = h.weight_pct
    if bucket_id and bucket_id in buckets.target_pct:
        count = max(1, buckets.holding_counts.get(bucket_id, 1))
        target_weight = safe_decimal(buckets.target_pct[bucket_id] / Decimal(str(count)), quantum="0.1")
    return Place(
        bucket_id=bucket_id,
        bucket_name=buckets.names.get(bucket, str(bucket_id or "Unassigned")),
        bucket_target_pct=buckets.target_pct.get(bucket, Decimal("0")),
        bucket_actual_pct=risk.bucket_pct.get(bucket, Decimal("0")),
        bucket_drift_pct=risk.bucket_drift_pct.get(bucket, Decimal("0")),
        target_weight_pct=target_weight,
        weight_drift_pct=safe_decimal(h.weight_pct - target_weight, quantum="0.1"),
    )
