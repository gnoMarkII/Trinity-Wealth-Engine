"""Wire format of the net worth page."""
from datetime import date
from decimal import Decimal
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class NetWorthPortfolioDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    portfolio_id: str
    name: str
    value_thb: float
    share_pct: float
    # Null when its value does not move with a price (cash, cooperative shares)
    oldest_day: Optional[date] = None
    newest_day: Optional[date] = None
    from_statement: bool
    out_of_date: List[str]
    without_price: List[str]


class NetWorthTypeDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    asset_type: str
    value_thb: float


class NetWorthAccessDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    access: Literal["now", "days", "tied"]
    value_thb: float
    share_pct: float
    types: List[NetWorthTypeDTO]


class NetWorthAmountDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    day: date
    amount_thb: float
    # Weight in baht-weight, for gold only
    gold_baht: Optional[float] = None


class NetWorthGoldPriceDTO(BaseModel):
    """What shops paid on a day for one baht-weight of 96.5% gold ornaments."""

    model_config = ConfigDict(from_attributes=True)

    day: date
    buy_thb: float


class NetWorthItemDTO(BaseModel):
    """An asset or a debt typed in by the user."""

    item_id: str
    kind: Literal["asset", "debt"]
    name: str
    category: str
    # As entered, oldest first
    amounts: List[NetWorthAmountDTO]
    # What counts now: the last one entered, or for gold its weight at the latest price
    latest: NetWorthAmountDTO
    closed_on: Optional[date] = None
    out_of_date: bool


class NetWorthMonthDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    # The last day of the month, or today
    day: date
    net_thb: float
    assets_thb: float
    debts_thb: float
    # Counted from this month on, so the total moves by them without a gain or a loss
    started: List[str]


class NetWorthDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    net_thb: float
    assets_thb: float
    debts_thb: float
    is_complete: bool
    unreadable: List[str]
    portfolios: List[NetWorthPortfolioDTO]
    access: List[NetWorthAccessDTO]
    items: List[NetWorthItemDTO]
    gold_price: Optional[NetWorthGoldPriceDTO] = None
    # Oldest first; null when the past could not be read
    months: Optional[List[NetWorthMonthDTO]]
    # Since the end of last month, without what started this month; null when that is not known
    change_thb: Optional[float]


AssetOrDebtCategory = Literal[
    "bank", "deposit", "gold_ornament", "home", "car", "other_asset", "home_loan", "car_loan", "card", "coop_loan", "other_debt"
]


class AddNetWorthItemDTO(BaseModel):
    kind: Literal["asset", "debt"]
    name: str
    category: AssetOrDebtCategory
    amount_thb: Decimal = Field(ge=0)
    day: date


class DescribeNetWorthItemDTO(BaseModel):
    name: str
    category: AssetOrDebtCategory


class NetWorthItemAmountDTO(BaseModel):
    amount_thb: Decimal = Field(ge=0)


class AddGoldDTO(BaseModel):
    name: str
    gold_baht: Decimal = Field(gt=0)


class GoldWeightDTO(BaseModel):
    gold_baht: Decimal = Field(gt=0)


class CloseNetWorthItemDTO(BaseModel):
    """``closed_on`` null opens the item again."""

    closed_on: Optional[date]
