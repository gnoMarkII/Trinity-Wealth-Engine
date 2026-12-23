"""Makes the orders of one plan fit together: sales within a bucket's excess, purchases within bucket and cash.

Architecture Layer: core/portfolio_advisory/ (Pure Domain)
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import ROUND_CEILING, ROUND_DOWN, Decimal
from typing import Collection, Dict, List, Literal, Optional, Sequence

from core.portfolio_advisory.friction import estimate_order_friction
from core.portfolio_advisory.lot_rounding import calculate_fee_inclusive_lot_sizing
from core.portfolio_advisory.models import LotSizingBreakdown

SMALLEST_TRIM_PCT = Decimal("2.0")  # of the portfolio
SMALLEST_REDUCED_ORDER_THB = Decimal("1000")  # below this, the 50 THB minimum fee eats over 5%
_CENT = Decimal("0.01")
_TENTH = Decimal("0.1")


def share_bucket_trim(
    excess_pct: Decimal,
    sold_elsewhere_pct: Decimal,
    over_target: Dict[int, Decimal],
    oversized: Collection[int] = (),
) -> Dict[int, Decimal]:
    """Split one bucket's excess among the holdings to trim, by how far each is over its own target.

    `sold_elsewhere_pct` is what other sales already take out of the bucket. A share under the smallest
    trim goes to the other holdings. `oversized` holdings are too large by themselves, so they get at
    least the smallest trim whatever the bucket needs. Holdings missing from the answer need no sale.
    """
    trims: Dict[int, Decimal] = {}
    left = excess_pct - max(sold_elsewhere_pct, Decimal("0"))
    if left >= SMALLEST_TRIM_PCT:
        trims = _split(left, {key: max(over, SMALLEST_TRIM_PCT) for key, over in over_target.items()})
    for key in oversized:
        trims[key] = max(trims.get(key, SMALLEST_TRIM_PCT), SMALLEST_TRIM_PCT)
    return trims


def _split(left: Decimal, group: Dict[int, Decimal]) -> Dict[int, Decimal]:
    while True:
        available = sum(group.values())
        total = min(left, available)
        shares = {key: total * over / available for key, over in group.items()}
        smallest = min(shares, key=lambda key: shares[key])
        if len(group) == 1 or shares[smallest] >= SMALLEST_TRIM_PCT:
            break
        del group[smallest]
    rounded = {key: share.quantize(_TENTH, rounding=ROUND_DOWN) for key, share in shares.items()}
    largest = max(shares, key=lambda key: shares[key])
    rounded[largest] += total.quantize(_TENTH, rounding=ROUND_DOWN) - sum(rounded.values())
    return rounded


@dataclass(frozen=True)
class BuyOrder:
    """A purchase the plan wants, sized without looking at the cash."""
    key: int
    wanted: LotSizingBreakdown
    market: Literal["TH", "US", "GLOBAL"]
    is_immediate: bool
    conviction: Optional[Decimal] = None
    adtv_native: Optional[Decimal] = None
    volatility_pct: Optional[Decimal] = None


@dataclass(frozen=True)
class FundedBuy:
    """What the cash can pay for. `sizing` is None when that is too little to be worth an order."""
    order: BuyOrder
    sizing: Optional[LotSizingBreakdown]
    friction_native: Decimal = Decimal("0")
    converted_thb: Decimal = Decimal("0")

    @property
    def short_native(self) -> Decimal:
        return self.order.wanted.amount_native - (self.sizing.amount_native if self.sizing else Decimal("0"))


@dataclass(frozen=True)
class CashLeft:
    thb: Decimal
    usd: Decimal


@dataclass(frozen=True)
class FundedPlan:
    buys: List[FundedBuy]
    after_immediate: CashLeft
    after_all: CashLeft

    def total(self, currency: str, immediate: bool) -> Decimal:
        return sum(
            (b.sizing.amount_native for b in self.buys
             if b.sizing and b.order.is_immediate == immediate and b.sizing.native_currency == currency),
            Decimal("0"),
        )

    @property
    def immediate_conversion_thb(self) -> Decimal:
        return sum((b.converted_thb for b in self.buys if b.order.is_immediate), Decimal("0"))


def limit_buys_to_buckets(
    orders: Sequence[BuyOrder],
    bucket_of: Dict[int, str],
    room_thb: Dict[str, Decimal],
    fx_rate: Optional[Decimal],
) -> tuple[List[BuyOrder], List[int], List[int]]:
    """Keep purchases from filling a bucket past its room; buckets missing from `room_thb` have no limit.

    Returns the orders that remain, the keys of those made smaller, and the keys of those left out.
    """
    room = dict(room_thb)
    kept: List[BuyOrder] = []
    reduced: List[int] = []
    left_out: List[int] = []
    for order in _by_priority(orders):
        bucket = bucket_of.get(order.key)
        if bucket is None or bucket not in room:
            kept.append(order)
            continue
        if order.wanted.amount_thb > room[bucket]:
            budget = max(room[bucket], Decimal("0"))
            if order.wanted.native_currency == "USD":
                budget = budget / fx_rate if fx_rate else Decimal("0")
            smaller = _resize(order, budget, fx_rate)
            if smaller is None:
                left_out.append(order.key)
                continue
            order = replace(order, wanted=smaller)
            reduced.append(order.key)
        room[bucket] -= order.wanted.amount_thb
        kept.append(order)
    return kept, reduced, left_out


def _by_priority(orders: Sequence[BuyOrder]) -> List[BuyOrder]:
    """Today's orders before waiting ones, and the higher conviction first."""
    return sorted(orders, key=lambda o: (not o.is_immediate, -(o.conviction or Decimal("0"))))


def _resize(order: BuyOrder, budget_native: Decimal, fx_rate: Optional[Decimal]) -> Optional[LotSizingBreakdown]:
    """The order at a smaller budget, fees included, or None when that is too little to be worth an order."""
    sizing = calculate_fee_inclusive_lot_sizing(
        market=order.market,
        native_currency=order.wanted.native_currency,
        max_cash_budget_native=budget_native.quantize(_CENT, rounding=ROUND_DOWN),
        current_price_native=order.wanted.estimated_execution_price_native,
        fx_rate=fx_rate,
        adtv_native=order.adtv_native,
        annualized_volatility_pct=order.volatility_pct,
    )
    return sizing if sizing.amount_thb >= SMALLEST_REDUCED_ORDER_THB else None


def fund_buys(orders: Sequence[BuyOrder], cash_thb: Decimal, cash_usd: Decimal, fx_rate: Optional[Decimal]) -> FundedPlan:
    """Pay for the orders, fees included, from the cash at hand.

    Today's orders come before waiting ones, and the higher conviction first. US orders use dollars, then
    baht converted at `fx_rate`. Money from sales is not counted: it has not arrived yet.
    """
    left = CashLeft(max(cash_thb, Decimal("0")), max(cash_usd, Decimal("0")))
    buys: List[FundedBuy] = []

    def pay(immediate: bool) -> None:
        nonlocal left
        for order in _by_priority([o for o in orders if o.is_immediate == immediate]):
            funded, left = _pay(order, left, fx_rate)
            buys.append(funded)

    pay(True)
    after_immediate = left
    pay(False)
    return FundedPlan(buys, after_immediate, left)


def _pay(order: BuyOrder, cash: CashLeft, fx_rate: Optional[Decimal]) -> tuple[FundedBuy, CashLeft]:
    in_usd = order.wanted.native_currency == "USD"
    available = cash.thb
    if in_usd:
        available = cash.usd + (cash.thb / fx_rate if fx_rate else Decimal("0"))
    available = available.quantize(_CENT, rounding=ROUND_DOWN)

    sizing, friction = order.wanted, _friction(order, order.wanted)
    if sizing.amount_native + friction > available:
        smaller = _resize(order, available, fx_rate)
        if smaller is None:
            return FundedBuy(order, None), cash
        sizing = smaller
        friction = _friction(order, sizing)

    cost = sizing.amount_native + friction
    if not in_usd:
        return FundedBuy(order, sizing, friction), replace(cash, thb=cash.thb - cost)
    from_usd = min(cash.usd, cost)
    converted = Decimal("0")
    if cost > from_usd and fx_rate:
        converted = min(((cost - from_usd) * fx_rate).quantize(_CENT, rounding=ROUND_CEILING), cash.thb)
    return FundedBuy(order, sizing, friction, converted), CashLeft(cash.thb - converted, cash.usd - from_usd)


def _friction(order: BuyOrder, sizing: LotSizingBreakdown) -> Decimal:
    return estimate_order_friction(
        market=order.market,
        action_side="BUY",
        order_amount_native=sizing.amount_native,
        adtv_native=order.adtv_native,
        annualized_volatility_pct=order.volatility_pct,
    ).total_friction_native
