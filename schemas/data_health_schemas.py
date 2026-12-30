"""Wire format of the data status page."""
from typing import List, Literal, Optional

from pydantic import BaseModel


class DataPageDTO(BaseModel):
    id: str
    name: str


class DataProblemDTO(BaseModel):
    item: str  # a symbol, series or feed; empty when the whole source is affected
    outcome: Literal["saved", "half", "suspect", "failed"]
    reason: str
    since: str
    times: int


class DataDayDTO(BaseModel):
    day: str
    ok: int
    empty: int
    saved: int
    half: int
    suspect: int
    failed: int


class DataSourceDTO(BaseModel):
    id: str
    name: str
    provider: str
    pages: List[str]
    impact: str
    called: str
    status: Literal["ok", "partial", "saved", "failed", "idle", "unknown", "unchecked"]
    needs_attention: bool
    last_ok_at: Optional[str]
    last_report_at: Optional[str]
    problems: List[DataProblemDTO]
    history: List[DataDayDTO]


class DataHealthDTO(BaseModel):
    generated_at: str
    problem_count: int
    pages: List[DataPageDTO]
    sources: List[DataSourceDTO]


class DataProblemCountDTO(BaseModel):
    problem_count: int
