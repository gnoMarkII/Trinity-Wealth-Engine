"""Wire format of the AI costs tab."""
from decimal import Decimal
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class AiCostLineDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    name: str
    calls: int
    unpriced_calls: int  # not in the amounts
    tokens_in: int
    tokens_out: int
    cost: float
    real: float
    trial: float


class AiBudgetDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    usd: Optional[float]
    spent_usd: float
    used_pct: Optional[int]
    level: Literal["none", "ok", "near", "over"]


class AiCostsDTO(BaseModel):
    """Amounts are US dollars and estimates, not the bill."""

    month: str
    this_month: str
    months: List[str]  # newest first
    total: AiCostLineDTO
    by_task: List[AiCostLineDTO]
    by_model: List[AiCostLineDTO]
    by_day: List[AiCostLineDTO]  # only days with calls
    unreadable_lines: int
    counted_since: Optional[str]
    budget: Optional[AiBudgetDTO]
    thb_per_usd: Optional[float]
    prices_checked_on: str
    prices_are_old: bool


class SetAiBudgetDTO(BaseModel):
    usd: Optional[Decimal] = Field(gt=0, le=10_000, max_digits=8, decimal_places=2)
