"""Everything owned, added up over all portfolios: how much, how soon it can be used, how old the figures are."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Iterable, Literal, Optional, Sequence

from core.portfolio.price_age import max_price_age_days
from core.portfolio.security_identity import is_coop

# now = money in hand; days = has to be sold first; tied = only under the conditions of a scheme
Access = Literal["now", "days", "tied"]
ACCESS_ORDER: tuple[Access, ...] = ("now", "days", "tied")

# What a typed-in asset is, and how soon it can be used
ASSET_CATEGORIES: dict[str, Access] = {
    "bank": "now", "deposit": "tied", "gold_ornament": "days", "home": "tied", "car": "tied", "other_asset": "tied",
}
# Entered by weight and worth what shops pay for it; everything else is entered in baht
GOLD_CATEGORY = "gold_ornament"
DEBT_CATEGORIES = ("home_loan", "car_loan", "card", "coop_loan", "other_debt")
ItemKind = Literal["asset", "debt"]
# A typed-in amount is worth a new look after three months
TYPED_IN_DAYS = 92

# A provident fund sends a statement twice a year
STATEMENT_DAYS = 183
_TIED = ("pvd", "rmf", "ssf", "thaiesg")
_ZERO = Decimal("0")


@dataclass(frozen=True)
class OwnedAsset:
    symbol: str
    asset_type: str
    value_thb: Decimal
    currency: str = "THB"
    # Day the price or statement is of; None when nobody knows
    valued_on: Optional[date] = None
    has_price: bool = True


@dataclass(frozen=True)
class OwnedPortfolio:
    portfolio_id: str
    name: str
    assets: Sequence[OwnedAsset]


@dataclass(frozen=True)
class DatedAmount:
    day: date
    amount_thb: Decimal
    # Weight of the gold in baht-weight, for gold only
    gold_baht: Optional[Decimal] = None


@dataclass(frozen=True)
class GoldPrice:
    """What shops paid on a day for one baht-weight of 96.5% gold ornaments."""

    day: date
    buy_thb: Decimal


@dataclass(frozen=True)
class NetWorthItem:
    """Something owned or owed outside the portfolios; a debt's amount is what is still to be paid."""

    item_id: str
    kind: ItemKind
    name: str
    category: str
    amounts: Sequence[DatedAmount]  # as entered, oldest first, never empty
    closed_on: Optional[date] = None
    # Worth of gold on the days its price is known, oldest first
    priced: Sequence[DatedAmount] = ()

    @property
    def worth_by_day(self) -> list[DatedAmount]:
        """What was entered and what followed from a price, oldest first; on the same day the price counts."""
        by_day = {a.day: a for a in (*self.amounts, *self.priced)}
        return [by_day[day] for day in sorted(by_day)]

    @property
    def latest(self) -> DatedAmount:
        return self.worth_by_day[-1]


@dataclass(frozen=True)
class ItemLine:
    item: NetWorthItem
    out_of_date: bool


@dataclass(frozen=True)
class PortfolioLine:
    portfolio_id: str
    name: str
    value_thb: Decimal
    share_pct: Decimal
    # Days of its oldest and newest figure; None when its value does not move with a price
    oldest_day: Optional[date]
    newest_day: Optional[date]
    from_statement: bool
    out_of_date: list[str]
    without_price: list[str]


@dataclass(frozen=True)
class TypeLine:
    asset_type: str
    value_thb: Decimal


@dataclass(frozen=True)
class AccessGroup:
    access: Access
    value_thb: Decimal
    share_pct: Decimal
    types: list[TypeLine]


@dataclass(frozen=True)
class NetWorth:
    # Shares are of everything owned, before debts
    assets_thb: Decimal
    debts_thb: Decimal
    items: list[ItemLine]
    portfolios: list[PortfolioLine]
    access: list[AccessGroup]
    # Names of portfolios that could not be read: the total is short of them
    unreadable: list[str] = field(default_factory=list)

    @property
    def net_thb(self) -> Decimal:
        return self.assets_thb - self.debts_thb

    @property
    def is_complete(self) -> bool:
        return not self.unreadable and not any(p.without_price for p in self.portfolios)


def access_of(asset_type: str) -> Access:
    if asset_type in ASSET_CATEGORIES:
        return ASSET_CATEGORIES[asset_type]
    kind = asset_type.strip().lower()
    if kind == "cash":
        return "now"
    return "tied" if is_coop(asset_type) or any(name in kind for name in _TIED) else "days"


def keeps_its_value(asset_type: str) -> bool:
    """Worth the same whatever the day, so the age of its figure says nothing."""
    return asset_type.strip().lower() == "cash" or is_coop(asset_type)


def is_out_of_date(asset: OwnedAsset, today: date) -> bool:
    if keeps_its_value(asset.asset_type):
        return False
    if asset.valued_on is None:
        return True
    is_pvd = "pvd" in asset.asset_type.lower()
    limit = STATEMENT_DAYS if is_pvd else max_price_age_days(asset.asset_type, asset.currency)
    return (today - asset.valued_on).days > limit


def gold_worth(gold_baht: Decimal, price: GoldPrice) -> DatedAmount:
    worth = (gold_baht * price.buy_thb).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return DatedAmount(price.day, worth, gold_baht)


def with_gold_prices(item: NetWorthItem, prices: Sequence[GoldPrice]) -> NetWorthItem:
    """The item with its worth on every day a price is known, from the weight held that day until it was closed."""
    if item.category != GOLD_CATEGORY:
        return item
    priced = []
    for price in sorted(prices, key=lambda p: p.day):
        if item.closed_on is not None and price.day >= item.closed_on:
            break
        held = next((a.gold_baht for a in reversed(item.amounts) if a.day <= price.day), None)
        if held is not None:
            priced.append(gold_worth(held, price))
    return replace(item, priced=tuple(priced))


GOLD_PRICE_DAYS = max_price_age_days("Gold", "THB")


def _item_out_of_date(item: NetWorthItem, today: date) -> bool:
    limit = GOLD_PRICE_DAYS if item.category == GOLD_CATEGORY else TYPED_IN_DAYS
    return item.closed_on is None and (today - item.latest.day).days > limit


def _share(value: Decimal, total: Decimal) -> Decimal:
    return (value / total * 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP) if total > 0 else _ZERO


def _portfolio_line(portfolio: OwnedPortfolio, total: Decimal, today: date) -> PortfolioLine:
    value = sum((a.value_thb for a in portfolio.assets), _ZERO)
    priced = [a for a in portfolio.assets if a.has_price and not keeps_its_value(a.asset_type)]
    days = [a.valued_on for a in priced if a.valued_on is not None]
    return PortfolioLine(
        portfolio_id=portfolio.portfolio_id,
        name=portfolio.name,
        value_thb=value,
        share_pct=_share(value, total),
        oldest_day=min(days, default=None),
        newest_day=max(days, default=None),
        from_statement=bool(priced) and all("pvd" in a.asset_type.lower() for a in priced),
        out_of_date=[a.symbol for a in priced if is_out_of_date(a, today)],
        without_price=[a.symbol for a in portfolio.assets if not a.has_price],
    )


def _access_group(access: Access, assets: Iterable[OwnedAsset], total: Decimal) -> AccessGroup:
    by_type: dict[str, Decimal] = {}
    for asset in assets:
        if access_of(asset.asset_type) == access and asset.value_thb:
            by_type[asset.asset_type] = by_type.get(asset.asset_type, _ZERO) + asset.value_thb
    value = sum(by_type.values(), _ZERO)
    types = [TypeLine(name, amount) for name, amount in sorted(by_type.items(), key=lambda item: -item[1])]
    return AccessGroup(access=access, value_thb=value, share_pct=_share(value, total), types=types)


def add_up(
    portfolios: Sequence[OwnedPortfolio],
    today: date,
    unreadable: Sequence[str] = (),
    items: Sequence[NetWorthItem] = (),
) -> NetWorth:
    """Add everything owned and take off what is owed. Largest first; closed items come back but do not count."""
    counted = [item for item in items if item.closed_on is None]
    typed_in = [OwnedAsset(i.name, i.category, i.latest.amount_thb) for i in counted if i.kind == "asset"]
    assets = [asset for portfolio in portfolios for asset in portfolio.assets] + typed_in
    total = sum((a.value_thb for a in assets), _ZERO)
    lines = [_portfolio_line(p, total, today) for p in portfolios]
    return NetWorth(
        assets_thb=total,
        debts_thb=sum((i.latest.amount_thb for i in counted if i.kind == "debt"), _ZERO),
        items=[
            ItemLine(i, _item_out_of_date(i, today))
            for i in sorted(items, key=lambda item: -item.latest.amount_thb)
        ],
        portfolios=sorted(lines, key=lambda line: -line.value_thb),
        access=[_access_group(access, assets, total) for access in ACCESS_ORDER],
        unreadable=list(unreadable),
    )
