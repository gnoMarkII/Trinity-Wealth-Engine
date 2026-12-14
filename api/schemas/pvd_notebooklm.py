"""Pydantic DTOs for PVD Allocation NotebookLM Research Export endpoints."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from application.portfolio.pvd_notebooklm_export_ports import PvdExportRecord


class PvdNotebookLMNotebookDTO(BaseModel):
    notebook_id: str
    title: str
    url: str
    status: str
    source_count: int = 0


class PvdNotebookLMSourceResultDTO(BaseModel):
    file_name: str
    title: str
    status: str
    source_id: Optional[str] = None
    error: Optional[str] = None


class PvdNotebookLMCoverageDTO(BaseModel):
    total_funds: int = 0
    active_quant_funds: int = 0
    has_ai_overlay: bool = False
    external_portfolios_included: int = 0
    look_through_funds: int = 0
    nav_history_funds: int = 0
    strategy_modes_simulated: int = 0


class PvdNotebookLMExportRequestDTO(BaseModel):
    mode: Literal["all_retained"] = "all_retained"


class PvdNotebookLMExportResponseDTO(BaseModel):
    export_id: str
    portfolio_id: str
    job_id: Optional[str] = None
    state: str
    stage: str
    message: str


class PvdNotebookLMExportStatusDTO(BaseModel):
    export_id: str
    portfolio_id: str
    job_id: Optional[str] = None
    mode: str = "all_retained"
    state: str
    stage: str
    snapshot_at: str
    bundle_hash: str
    notebooks: List[PvdNotebookLMNotebookDTO] = Field(default_factory=list)
    counts: Dict[str, Any] = Field(default_factory=dict)
    source_results: List[PvdNotebookLMSourceResultDTO] = Field(default_factory=list)
    coverage: PvdNotebookLMCoverageDTO
    warnings: List[str] = Field(default_factory=list)
    error_code: Optional[str] = None
    error: Optional[str] = None
    can_retry: bool = False


def pvd_export_record_to_dto(record: PvdExportRecord) -> PvdNotebookLMExportStatusDTO:
    inv = record.inventory or {}
    counts = inv.get("counts", {})
    sources_meta = inv.get("sources", [])
    manifest_sources = inv.get("manifest_sources", {})

    source_results: List[PvdNotebookLMSourceResultDTO] = []
    for src in sources_meta:
        fname = src.get("file_name", "")
        m_src = manifest_sources.get(fname, {}) if isinstance(manifest_sources, dict) else {}
        m_status = m_src.get("status") if isinstance(m_src, dict) else None
        if m_status == "success" and m_src.get("source_id"):
            status = "ready"
        elif m_status:
            status = m_status
        elif record.state in ("failed", "blocked"):
            status = "failed"
        else:
            status = "pending"

        source_results.append(
            PvdNotebookLMSourceResultDTO(
                file_name=fname,
                title=src.get("title", fname),
                status=status,
                source_id=m_src.get("source_id") if isinstance(m_src, dict) else None,
                error=m_src.get("error") if isinstance(m_src, dict) else None,
            )
        )

    notebooks: List[PvdNotebookLMNotebookDTO] = []
    if record.notebook_id and record.notebook_url:
        notebooks.append(
            PvdNotebookLMNotebookDTO(
                notebook_id=record.notebook_id,
                title=f"PVD Allocation ({record.portfolio_id}) — {record.snapshot_at[:16]}",
                url=record.notebook_url,
                status=record.state,
                source_count=len(source_results),
            )
        )

    coverage = PvdNotebookLMCoverageDTO(
        total_funds=int(counts.get("total_funds", 0) or 0),
        active_quant_funds=int(counts.get("active_quant_funds", 0) or 0),
        has_ai_overlay=bool(counts.get("has_ai_overlay", False)),
        external_portfolios_included=int(counts.get("external_portfolios_included", 0) or 0),
        look_through_funds=int(counts.get("look_through_funds", 0) or 0),
        nav_history_funds=int(counts.get("nav_history_funds", 0) or 0),
        strategy_modes_simulated=int(counts.get("strategy_modes_simulated", 0) or 0),
    )

    return PvdNotebookLMExportStatusDTO(
        export_id=record.export_id,
        portfolio_id=record.portfolio_id,
        job_id=record.job_id,
        mode="all_retained",
        state=record.state,
        stage=record.stage,
        snapshot_at=record.snapshot_at,
        bundle_hash=record.content_hash,
        notebooks=notebooks,
        counts=counts,
        source_results=source_results,
        coverage=coverage,
        warnings=list(record.warnings or []),
        error_code=record.error_code,
        error=record.error_message,
        can_retry=record.state in ("failed", "partial", "blocked"),
    )
