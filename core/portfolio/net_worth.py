"""Everything owned, added up over all portfolios: how much, how soon it can be used, how old the figures are."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Iterable, Literal, Optional, Sequence

from core.portfolio.price_age import max_price_age_days
from core.portfolio.security_identity import is_coop

# now = money in hand; days = has to be sold first; tied = only under the conditions of a scheme
Access = Literal["now", "days", "tied"]
ACCESS_ORDER: tuple[Access, ...] = ("now", "days", "tied")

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
    total_thb: Decimal
    portfolios: list[PortfolioLine]
    access: list[AccessGroup]
    # Names of portfolios that could not be read: the total is short of them
    unreadable: list[str] = field(default_factory=list)

    @property
    def is_complete(self) -> bool:
        return not self.unreadable and not any(p.without_price for p in self.portfolios)


def access_of(asset_type: str) -> Access:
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


def add_up(portfolios: Sequence[OwnedPortfolio], today: date, unreadable: Sequence[str] = ()) -> NetWorth:
    """Add every asset of every portfolio; portfolios come back largest first."""
    assets = [asset for portfolio in portfolios for asset in portfolio.assets]
    total = sum((a.value_thb for a in assets), _ZERO)
    lines = [_portfolio_line(p, total, today) for p in portfolios]
    return NetWorth(
        total_thb=total,
        portfolios=sorted(lines, key=lambda line: -line.value_thb),
        access=[_access_group(access, assets, total) for access in ACCESS_ORDER],
        unreadable=list(unreadable),
    )
