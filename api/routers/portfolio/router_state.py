"""FastAPI Sub-router for Portfolio CRUD, State, Buckets, and Allocation Targets."""
from typing import Any, Callable
from fastapi import APIRouter, Depends, HTTPException

from api.auth import require_session
from api.dependencies import get_bucket_recommendation_fn, get_portfolio_service
from core.logger import get_logger
from tools.portfolio.service import PortfolioService

logger = get_logger(__name__)
from api.schemas import (
    PortfolioMetaDTO,
    CreatePortfolioRequestDTO,
    RenamePortfolioRequestDTO,
    ActualPortfolioStateDTO,
    BucketAllocationResponseDTO,
    BucketAllocationSummaryDTO,
    UpsertAllocationTargetsRequestDTO,
    AssignBucketRequestDTO,
    BatchAssignBucketRequestDTO,
    BatchReassignHoldingsRequestDTO,
    HoldingsBucketRecommendationResponseDTO,
    BatchRemoveHoldingsRequestDTO,
)
from schemas.portfolio_simulation_schemas import BucketSimulationDTO, SimulateBucketsRequestDTO
from api.routers.portfolio.common import handle_portfolio_exceptions

router = APIRouter(dependencies=[Depends(require_session)])


@router.get("/api/portfolio/list", response_model=list[PortfolioMetaDTO])
def list_portfolios_endpoint(
    service: PortfolioService = Depends(get_portfolio_service),
) -> list[PortfolioMetaDTO]:
    with handle_portfolio_exceptions():
        items = service.list_portfolios()
        return [PortfolioMetaDTO.model_validate(i.model_dump()) for i in items]


@router.post("/api/portfolio/create", response_model=PortfolioMetaDTO)
def create_portfolio_endpoint(
    payload: CreatePortfolioRequestDTO,
    service: PortfolioService = Depends(get_portfolio_service),
) -> PortfolioMetaDTO:
    with handle_portfolio_exceptions():
        item = service.create_portfolio(name=payload.name, portfolio_id=payload.portfolio_id)
        return PortfolioMetaDTO.model_validate(item.model_dump())


@router.delete("/api/portfolio/{portfolio_id}")
def delete_portfolio_endpoint(
    portfolio_id: str,
    service: PortfolioService = Depends(get_portfolio_service),
):
    with handle_portfolio_exceptions():
        service.delete_portfolio(portfolio_id=portfolio_id)
        return {"status": "success", "deleted_portfolio_id": portfolio_id}


@router.put("/api/portfolio/{portfolio_id}/rename", response_model=PortfolioMetaDTO)
def rename_portfolio_endpoint(
    portfolio_id: str,
    payload: RenamePortfolioRequestDTO,
    service: PortfolioService = Depends(get_portfolio_service),
) -> PortfolioMetaDTO:
    with handle_portfolio_exceptions():
        item = service.update_portfolio_name(portfolio_id=portfolio_id, name=payload.name)
        return PortfolioMetaDTO.model_validate(item.model_dump())


@router.get("/api/portfolio/actual/state", response_model=ActualPortfolioStateDTO)
def get_actual_portfolio_state(
    refresh_prices: bool = False,
    fetch_fundamentals: bool = False,
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
) -> ActualPortfolioStateDTO:
    with handle_portfolio_exceptions("Portfolio lock timeout (another operation is running)"):
        if refresh_prices or fetch_fundamentals:
            state = service.get_structured_portfolio_state(
                refresh_prices=refresh_prices,
                fetch_fundamentals=fetch_fundamentals,
                portfolio_id=portfolio_id,
            )
            if refresh_prices:
                try:
                    service.record_performance_snapshot(refresh_prices=False, portfolio_id=portfolio_id)
                except Exception:
                    pass
        else:
            state = service.get_structured_portfolio_state(portfolio_id=portfolio_id)
        return ActualPortfolioStateDTO.model_validate(state.model_dump(exclude_none=True))


@router.get("/api/portfolio/actual/allocations", response_model=BucketAllocationResponseDTO)
def get_actual_bucket_allocations(
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
) -> BucketAllocationResponseDTO:
    with handle_portfolio_exceptions("Allocation lock timeout"):
        summaries, warning = service.get_structured_bucket_allocation(portfolio_id=portfolio_id)
        return BucketAllocationResponseDTO(
            warning=warning,
            summaries=[BucketAllocationSummaryDTO.model_validate(s) for s in summaries],
        )


@router.post("/api/portfolio/actual/allocations/simulate", response_model=BucketSimulationDTO)
def simulate_bucket_shares_endpoint(
    payload: SimulateBucketsRequestDTO,
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
) -> BucketSimulationDTO:
    """ลองปรับสัดส่วน Bucket โดยไม่บันทึก"""
    with handle_portfolio_exceptions("Allocation lock timeout"):
        shares = {s.bucket_id: s.share_pct for s in payload.shares}
        return BucketSimulationDTO.model_validate(service.simulate_bucket_shares(shares, portfolio_id=portfolio_id))


@router.put("/api/portfolio/actual/allocations/targets", response_model=ActualPortfolioStateDTO)
def upsert_allocation_targets(
    payload: UpsertAllocationTargetsRequestDTO,
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
) -> ActualPortfolioStateDTO:
    with handle_portfolio_exceptions():
        state = service.structured_upsert_allocation_targets(payload.targets, portfolio_id=portfolio_id)
        return ActualPortfolioStateDTO.model_validate(state.model_dump(exclude_none=True))


@router.put("/api/portfolio/actual/holdings/{symbol}/bucket", response_model=ActualPortfolioStateDTO)
def assign_holding_bucket(
    symbol: str,
    payload: AssignBucketRequestDTO,
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
) -> ActualPortfolioStateDTO:
    with handle_portfolio_exceptions():
        state = service.structured_assign_holding_bucket(symbol, payload.bucket_id, portfolio_id=portfolio_id)
        return ActualPortfolioStateDTO.model_validate(state.model_dump(exclude_none=True))


@router.put("/api/portfolio/actual/holdings/batch-bucket", response_model=ActualPortfolioStateDTO)
def batch_assign_holding_buckets(
    payload: BatchAssignBucketRequestDTO,
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
) -> ActualPortfolioStateDTO:
    with handle_portfolio_exceptions():
        state = service.structured_batch_assign_holding_buckets(payload.symbols, payload.bucket_id, portfolio_id=portfolio_id)
        return ActualPortfolioStateDTO.model_validate(state.model_dump(exclude_none=True))


@router.post("/api/portfolio/actual/holdings/ai-recommend-buckets", response_model=HoldingsBucketRecommendationResponseDTO)
def recommend_holding_buckets_endpoint(
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
    bucket_recommender: Callable[[Any], Any] = Depends(get_bucket_recommendation_fn),
) -> HoldingsBucketRecommendationResponseDTO:
    with handle_portfolio_exceptions():
        state = service.get_structured_portfolio_state(portfolio_id=portfolio_id)
        try:
            rec_result = bucket_recommender(state)
            return HoldingsBucketRecommendationResponseDTO.model_validate(rec_result.model_dump())
        except Exception as exc:
            logger.exception("AI bucket recommendation failed for portfolio=%s: %s", portfolio_id, exc)
            raise HTTPException(
                status_code=503,
                detail="ระบบ AI แนะนำกลุ่มกลยุทธ์ไม่พร้อมใช้งานชั่วคราว กรุณาลองใหม่อีกครั้ง",
            ) from exc


@router.put("/api/portfolio/actual/holdings/batch-bucket-map", response_model=ActualPortfolioStateDTO)
def batch_reassign_holding_buckets_endpoint(
    payload: BatchReassignHoldingsRequestDTO,
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
) -> ActualPortfolioStateDTO:
    with handle_portfolio_exceptions():
        assignments = {item.symbol: item.bucket_id for item in payload.assignments}
        state = service.structured_batch_reassign_holding_buckets(assignments, portfolio_id=portfolio_id)
        return ActualPortfolioStateDTO.model_validate(state.model_dump(exclude_none=True))


@router.post("/api/portfolio/actual/holdings/batch-delete", response_model=ActualPortfolioStateDTO)
def batch_remove_holdings(
    payload: BatchRemoveHoldingsRequestDTO,
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
) -> ActualPortfolioStateDTO:
    with handle_portfolio_exceptions():
        state = service.structured_batch_remove_holdings(payload.symbols, portfolio_id=portfolio_id)
        return ActualPortfolioStateDTO.model_validate(state.model_dump(exclude_none=True))


@router.post("/api/portfolio/actual/reset", response_model=ActualPortfolioStateDTO)
def reset_portfolio_clean_slate(
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
) -> ActualPortfolioStateDTO:
    with handle_portfolio_exceptions():
        state = service.structured_reset_clean_slate(portfolio_id=portfolio_id)
        return ActualPortfolioStateDTO.model_validate(state.model_dump(exclude_none=True))
