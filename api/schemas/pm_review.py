"""Institutional Morning PM Review API Schemas."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class PMSignoffRequestDTO(BaseModel):
    review_date: str = Field(..., description="Review date YYYY-MM-DD")
    portfolio_id: str = Field(default="default", description="Portfolio identifier being signed off")
    signed_off_by: str = Field(default="HUMAN_PM", description="Identifier of the Portfolio Manager")
    notes: Optional[str] = Field(default=None, description="Optional rationale or review notes")
    packet_sha256: str = Field(..., min_length=1, description="Checksum of the packet being approved (mandatory)")
    verified_sample_ids: List[str] = Field(
        default_factory=list,
        description="List of sample IDs explicitly inspected and verified by the PM",
    )
    acknowledged_exception_ids: List[str] = Field(
        default_factory=list,
        description="List of pending exception IDs explicitly reviewed and acknowledged by the PM",
    )


class PMSignoffResponseDTO(BaseModel):
    signoff_id: str
    portfolio_id: str = Field(default="default")
    review_date: str
    status: str
    signed_off_by: str
    signed_off_at_utc: str
    acknowledged_exceptions_count: int
    notes: Optional[str] = None
    packet_sha256: str
    verified_sample_ids: Optional[List[str]] = None
    acknowledged_exception_ids: Optional[List[str]] = None


class MorningReviewPacketDTO(BaseModel):
    review_date: str
    status: str  # "REVIEW_REQUIRED" or "SIGNED_OFF"
    portfolio_delta: Dict[str, Any]
    macro_delta: Dict[str, Any]
    thesis_exceptions: List[Dict[str, Any]]
    pending_decisions: List[Dict[str, Any]]
    packet_sha256: str
    signoff_info: Optional[Dict[str, Any]] = None
    thesis_coverage: Optional[Dict[str, Any]] = None
    quarantined_holdings: List[Dict[str, Any]] = Field(default_factory=list)
    review_sample: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="3-5 risk-based sample items for PM inspection",
    )
    run_quality: str = Field(default="ON_TIME")
    drift_minutes: int = Field(default=0)
