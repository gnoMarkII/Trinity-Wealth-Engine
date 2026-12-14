"""FastAPI Router for Bank PVD Fund Menu & PVD Allocation Advisor.

Architecture Layer: api/routers/portfolio/
Handles:
- GET  /api/portfolio/pvd/funds/search
- GET  /api/portfolio/{portfolio_id}/pvd/menu
- PUT  /api/portfolio/{portfolio_id}/pvd/menu
- POST /api/portfolio/{portfolio_id}/pvd/menu/seed
- POST /api/portfolio/{portfolio_id}/pvd/menu/bulk-parse
- POST /api/portfolio/{portfolio_id}/pvd/recommend
- POST /api/portfolio/{portfolio_id}/pvd/recommend/ai-assisted
"""
from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from api.auth import require_session
from api.dependencies import get_pvd_allocation_service, get_pvd_notebooklm_export_service
from api.routers.portfolio.common import handle_portfolio_exceptions
from api.schemas.pvd_notebooklm import (
    PvdNotebookLMExportRequestDTO,
    PvdNotebookLMExportResponseDTO,
    PvdNotebookLMExportStatusDTO,
    pvd_export_record_to_dto,
)
from application.portfolio.pvd_allocation_service import PvdAllocationService
from application.portfolio.pvd_notebooklm_export_service import PvdNotebookLMExportService
from schemas.pvd_allocation_schemas import (
    PvdBulkParseRequestDTO,
    PvdBulkParseResponseDTO,
    PvdFundSearchItemDTO,
    PvdPlanConfigDTO,
    PvdRecommendRequestDTO,
    PvdRecommendationResponseDTO,
    PvdSeedRequestDTO,
)

router = APIRouter(tags=["Portfolio PVD Allocation"])


@router.get(
    "/api/portfolio/pvd/funds/search",
    response_model=List[PvdFundSearchItemDTO],
    summary="Search Thai mutual funds from Finnomena catalog for Bank PVD mapping",
    dependencies=[Depends(require_session)],
)
def search_pvd_proxy_funds_endpoint(
    q: str = Query(default="", description="Search keyword or fund short code"),
    limit: int = Query(default=20, ge=1, le=50),
    service: PvdAllocationService = Depends(get_pvd_allocation_service),
) -> List[PvdFundSearchItemDTO]:
    with handle_portfolio_exceptions():
        return service.search_funds(query=q, limit=limit)


@router.get(
    "/api/portfolio/{portfolio_id}/pvd/menu",
    response_model=PvdPlanConfigDTO,
    summary="Get Bank PVD selectable fund menu and constraints",
    dependencies=[Depends(require_session)],
)
def get_pvd_menu_endpoint(
    portfolio_id: str,
    service: PvdAllocationService = Depends(get_pvd_allocation_service),
) -> PvdPlanConfigDTO:
    with handle_portfolio_exceptions():
        return service.get_menu(portfolio_id=portfolio_id)


@router.put(
    "/api/portfolio/{portfolio_id}/pvd/menu",
    response_model=PvdPlanConfigDTO,
    summary="Save Bank PVD selectable fund menu, Include/Lock/Exclude states, and plan rules",
    dependencies=[Depends(require_session)],
)
def save_pvd_menu_endpoint(
    portfolio_id: str,
    payload: PvdPlanConfigDTO,
    service: PvdAllocationService = Depends(get_pvd_allocation_service),
) -> PvdPlanConfigDTO:
    with handle_portfolio_exceptions():
        return service.save_menu(dto=payload, portfolio_id=portfolio_id)


@router.post(
    "/api/portfolio/{portfolio_id}/pvd/menu/seed",
    response_model=PvdPlanConfigDTO,
    summary="Seed Bank PVD fund menu from current statement holdings and/or BBLAM SINSA preset",
    dependencies=[Depends(require_session)],
)
def seed_pvd_menu_endpoint(
    portfolio_id: str,
    payload: Optional[PvdSeedRequestDTO] = None,
    service: PvdAllocationService = Depends(get_pvd_allocation_service),
) -> PvdPlanConfigDTO:
    with handle_portfolio_exceptions():
        req = payload or PvdSeedRequestDTO()
        return service.seed_menu(
            portfolio_id=portfolio_id,
            preset=req.preset,
            overwrite=req.overwrite,
        )


@router.post(
    "/api/portfolio/{portfolio_id}/pvd/menu/bulk-parse",
    response_model=PvdBulkParseResponseDTO,
    summary="Parse multi-line bank PVD fund list and auto-match Finnomena proxy symbols",
    dependencies=[Depends(require_session)],
)
def bulk_parse_pvd_menu_endpoint(
    portfolio_id: str,
    payload: PvdBulkParseRequestDTO,
    service: PvdAllocationService = Depends(get_pvd_allocation_service),
) -> PvdBulkParseResponseDTO:
    with handle_portfolio_exceptions():
        return service.bulk_parse_funds(raw_text=payload.raw_text)


@router.post(
    "/api/portfolio/{portfolio_id}/pvd/recommend",
    response_model=PvdRecommendationResponseDTO,
    summary="Compute deterministic Tier-1 PVD allocation recommendation or What-If simulation",
    dependencies=[Depends(require_session)],
)
def recommend_pvd_quant_endpoint(
    portfolio_id: str,
    payload: Optional[PvdRecommendRequestDTO] = None,
    service: PvdAllocationService = Depends(get_pvd_allocation_service),
) -> PvdRecommendationResponseDTO:
    with handle_portfolio_exceptions():
        return service.recommend_quant(portfolio_id=portfolio_id, req=payload)


@router.post(
    "/api/portfolio/{portfolio_id}/pvd/recommend/ai-assisted",
    response_model=PvdRecommendationResponseDTO,
    summary="Run AI Signal Analyst over system intel and compute bounded deterministic PVD weights",
    dependencies=[Depends(require_session)],
)
def recommend_pvd_ai_assisted_endpoint(
    portfolio_id: str,
    payload: Optional[PvdRecommendRequestDTO] = None,
    service: PvdAllocationService = Depends(get_pvd_allocation_service),
) -> PvdRecommendationResponseDTO:
    with handle_portfolio_exceptions():
        return service.recommend_ai_assisted(portfolio_id=portfolio_id, req=payload)


# ------------------------------------------------------------------
# PVD Allocation NotebookLM Research Export
# ------------------------------------------------------------------


@router.get(
    "/api/portfolio/pvd/notebooklm/exports/{export_id}",
    response_model=PvdNotebookLMExportStatusDTO,
    summary="Get PVD NotebookLM export status and source checklist by export ID",
    dependencies=[Depends(require_session)],
)
def get_pvd_notebooklm_export_by_id(
    export_id: str,
    service: PvdNotebookLMExportService = Depends(get_pvd_notebooklm_export_service),
) -> PvdNotebookLMExportStatusDTO:
    record = service.get_export(export_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "pvd_export_not_found", "message": f"Export '{export_id}' not found"},
        )
    return pvd_export_record_to_dto(record)


@router.post(
    "/api/portfolio/pvd/notebooklm/exports/{export_id}/retry",
    status_code=202,
    response_model=PvdNotebookLMExportResponseDTO,
    summary="Retry a failed or partial PVD NotebookLM export using its frozen bundle",
    dependencies=[Depends(require_session)],
)
def retry_pvd_notebooklm_export(
    export_id: str,
    service: PvdNotebookLMExportService = Depends(get_pvd_notebooklm_export_service),
) -> PvdNotebookLMExportResponseDTO:
    try:
        record = service.retry_export(export_id)
    except LookupError as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "pvd_export_not_found", "message": str(exc)},
        ) from exc
    return PvdNotebookLMExportResponseDTO(
        export_id=record.export_id,
        portfolio_id=record.portfolio_id,
        job_id=record.job_id,
        state=record.state,
        stage=record.stage,
        message=f"Retrying PVD NotebookLM export '{record.export_id}'",
    )


@router.post(
    "/api/portfolio/{portfolio_id}/pvd/notebooklm/exports",
    status_code=202,
    response_model=PvdNotebookLMExportResponseDTO,
    summary="Freeze PVD allocation corpus bundle and dispatch NotebookLM research export",
    dependencies=[Depends(require_session)],
)
def export_pvd_to_notebooklm(
    portfolio_id: str,
    payload: Optional[PvdNotebookLMExportRequestDTO] = None,
    service: PvdNotebookLMExportService = Depends(get_pvd_notebooklm_export_service),
) -> PvdNotebookLMExportResponseDTO:
    mode = (payload.mode if payload else "all_retained") or "all_retained"
    with handle_portfolio_exceptions():
        record = service.request_export(portfolio_id=portfolio_id, mode=mode)
        return PvdNotebookLMExportResponseDTO(
            export_id=record.export_id,
            portfolio_id=record.portfolio_id,
            job_id=record.job_id,
            state=record.state,
            stage=record.stage,
            message=f"PVD allocation research bundle for {record.portfolio_id} frozen and dispatched",
        )


@router.get(
    "/api/portfolio/{portfolio_id}/pvd/notebooklm/exports/latest",
    response_model=Optional[PvdNotebookLMExportStatusDTO],
    summary="Get the most recent PVD NotebookLM export status for a portfolio",
    dependencies=[Depends(require_session)],
)
def get_latest_pvd_notebooklm_export(
    portfolio_id: str,
    service: PvdNotebookLMExportService = Depends(get_pvd_notebooklm_export_service),
) -> Optional[PvdNotebookLMExportStatusDTO]:
    record = service.get_latest_export(portfolio_id=portfolio_id)
    if record is None:
        return None
    return pvd_export_record_to_dto(record)
