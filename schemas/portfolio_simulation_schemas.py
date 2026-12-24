"""Transport DTOs for trying out goal plans and bucket shares. Nothing here is ever stored."""
from __future__ import annotations

from decimal import Decimal
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class SimulateGoalRequestDTO(BaseModel):
    current_amount: Decimal = Field(ge=0, le=10**12)
    target_amount: Decimal = Field(gt=0, le=10**12)
    monthly_savings: Decimal = Field(ge=0, le=10**10)
    months: int = Field(ge=1, le=600)
    annual_return_pct: Decimal = Field(ge=0, le=60)


class GoalSimulationDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    status: Literal["already_reached", "on_time", "late", "never"]
    months_to_reach: Optional[int] = Field(default=None, description="0 when already reached, null when never reached")
    projected_amount_thb: float = Field(description="Estimated amount when the time is up")
    shortfall_thb: float
    total_saved_thb: float
    monthly_savings_needed_thb: float = Field(description="Savings that reach the target exactly on time")
    required_return_pct: Optional[float] = Field(default=None, description="Return that reaches the target on time")


class BucketShareDTO(BaseModel):
    bucket_id: str
    share_pct: Decimal = Field(ge=0, le=100)


class SimulateBucketsRequestDTO(BaseModel):
    shares: List[BucketShareDTO] = Field(min_length=1, max_length=50)


class SimulatedBucketDTO(BaseModel):
    bucket_id: str
    share_pct: float
    value_thb: float
    change_thb: float = Field(description="Positive: money to move in; negative: money to move out")


class BucketSimulationDTO(BaseModel):
    total_thb: float
    left_out_thb: float = Field(description="Holdings in no bucket; they are not moved")
    moved_thb: float
    pvd: Literal["none", "mixed", "only"] = Field(description="Whether provident fund money, which can only be switched, is included")
    buckets: List[SimulatedBucketDTO]
