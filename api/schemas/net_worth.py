"""Wire format of the net worth page."""
from datetime import date
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict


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


class NetWorthDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    total_thb: float
    is_complete: bool
    unreadable: List[str]
    portfolios: List[NetWorthPortfolioDTO]
    access: List[NetWorthAccessDTO]
