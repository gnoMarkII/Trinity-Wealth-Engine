"""FastAPI Sub-router for Watchlist, Goals, Journal, and Performance."""
from datetime import datetime, timezone
from typing import Optional, List
from fastapi import APIRouter, Depends

from api.auth import require_session
from api.dependencies import get_portfolio_service, get_yearly_report_service
from tools.portfolio.service import PortfolioService
from tools.portfolio.services.yearly_report_service import YearlyReportService
from api.schemas import (
    ActualWatchlistStateDTO,
    UpsertWatchlistItemRequestDTO,
    ActualGoalsResponseDTO,
    ActualGoalItemDTO,
    UpsertGoalRequestDTO,
    JournalEntryDTO,
    AppendJournalRequestDTO,
    PerformanceSnapshotDTO,
    YearlyReportDTO,
)
from schemas.portfolio_simulation_schemas import GoalSimulationDTO, SimulateGoalRequestDTO
from api.routers.portfolio.common import handle_portfolio_exceptions

router = APIRouter(dependencies=[Depends(require_session)])


# ---------------------------------------------------------
# Watchlist Endpoints
# ---------------------------------------------------------

@router.get("/api/portfolio/actual/watchlist", response_model=ActualWatchlistStateDTO)
def get_actual_watchlist(
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
) -> ActualWatchlistStateDTO:
    with handle_portfolio_exceptions("Watchlist lock timeout"):
        state = service.get_structured_watchlist(portfolio_id=portfolio_id)
        return ActualWatchlistStateDTO.model_validate(state.model_dump(exclude_none=True))


@router.put("/api/portfolio/actual/watchlist/{symbol}", response_model=ActualWatchlistStateDTO)
def upsert_watchlist_item_endpoint(
    symbol: str,
    payload: UpsertWatchlistItemRequestDTO,
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
) -> ActualWatchlistStateDTO:
    with handle_portfolio_exceptions("Watchlist lock timeout"):
        state = service.structured_upsert_watchlist_item(
            symbol=symbol,
            asset_type=payload.asset_type,
            target_price=payload.target_price,
            notes=payload.notes,
            portfolio_id=portfolio_id,
            suggested_bucket_id=payload.suggested_bucket_id,
            evaluation_ref=payload.evaluation_ref,
            source_refs=payload.source_refs,
            target_price_basis=payload.target_price_basis,
            applied_bucket_name=payload.applied_bucket_name,
            target_currency=payload.target_currency,
        )
        return ActualWatchlistStateDTO.model_validate(state.model_dump(exclude_none=True))


@router.delete("/api/portfolio/actual/watchlist/{symbol}", response_model=ActualWatchlistStateDTO)
def remove_watchlist_item_endpoint(
    symbol: str,
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
) -> ActualWatchlistStateDTO:
    with handle_portfolio_exceptions("Watchlist lock timeout"):
        state = service.structured_remove_watchlist_item(symbol, portfolio_id=portfolio_id)
        return ActualWatchlistStateDTO.model_validate(state.model_dump(exclude_none=True))


# ---------------------------------------------------------
# Goals Endpoints
# ---------------------------------------------------------

@router.get("/api/portfolio/actual/goals", response_model=ActualGoalsResponseDTO)
def get_actual_goals(
    portfolio_id: Optional[str] = None,
    service: PortfolioService = Depends(get_portfolio_service),
) -> ActualGoalsResponseDTO:
    with handle_portfolio_exceptions("Goals lock timeout"):
        goals = service.get_structured_goals(portfolio_id=portfolio_id)
        return ActualGoalsResponseDTO(
            n_goals=len(goals),
            goals=[ActualGoalItemDTO.model_validate(g) for g in goals],
            generated_at=datetime.now(timezone.utc).isoformat(),
        )


@router.post("/api/portfolio/actual/goals/simulate", response_model=GoalSimulationDTO)
def simulate_goal_endpoint(
    payload: SimulateGoalRequestDTO,
    service: PortfolioService = Depends(get_portfolio_service),
) -> GoalSimulationDTO:
    """ลองปรับแผนเป้าหมายโดยไม่บันทึก"""
    with handle_portfolio_exceptions():
        return GoalSimulationDTO.model_validate(service.simulate_goal(**payload.model_dump()))


@router.put("/api/portfolio/actual/goals/{name}", response_model=ActualGoalsResponseDTO)
def upsert_goal_endpoint(
    name: str,
    payload: UpsertGoalRequestDTO,
    service: PortfolioService = Depends(get_portfolio_service),
) -> ActualGoalsResponseDTO:
    with handle_portfolio_exceptions("Goals lock timeout"):
        goals = service.structured_upsert_goal(
            name=name,
            goal_type=payload.goal_type,
            target_amount_thb=payload.target_amount_thb,
            deadline=payload.deadline,
            years_from_now=payload.years_from_now,
            notes=payload.notes,
            portfolio_id=getattr(payload, "portfolio_id", "default") or "default",
            bucket_id=getattr(payload, "bucket_id", None),
            new_name=getattr(payload, "new_name", None),
            priority_tier=getattr(payload, "priority_tier", "wants") or "wants",
            flexibility=getattr(payload, "flexibility", "none") or "none",
            monthly_savings_thb=getattr(payload, "monthly_savings_thb", 0.0) or 0.0,
        )

        return ActualGoalsResponseDTO(
            n_goals=len(goals),
            goals=[ActualGoalItemDTO.model_validate(g) for g in goals],
            generated_at=datetime.now(timezone.utc).isoformat(),
        )


@router.delete("/api/portfolio/actual/goals/{name}", response_model=ActualGoalsResponseDTO)
def remove_goal_endpoint(
    name: str,
    portfolio_id: Optional[str] = None,
    service: PortfolioService = Depends(get_portfolio_service),
) -> ActualGoalsResponseDTO:
    with handle_portfolio_exceptions("Goals lock timeout"):
        goals = service.structured_remove_goal(name, portfolio_id=portfolio_id)
        return ActualGoalsResponseDTO(
            n_goals=len(goals),
            goals=[ActualGoalItemDTO.model_validate(g) for g in goals],
            generated_at=datetime.now(timezone.utc).isoformat(),
        )


# ---------------------------------------------------------
# Journal Endpoints
# ---------------------------------------------------------

@router.get("/api/portfolio/actual/journal", response_model=list[JournalEntryDTO])
def get_actual_journal(
    days: Optional[int] = None,
    keyword: Optional[str] = None,
    limit: int = 50,
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
) -> list[JournalEntryDTO]:
    with handle_portfolio_exceptions("Journal lock timeout"):
        rows = service.get_structured_journal(
            days=days, keyword=keyword, limit=limit, portfolio_id=portfolio_id
        )
        return [JournalEntryDTO.model_validate(r) for r in rows]


@router.post("/api/portfolio/actual/journal", response_model=list[JournalEntryDTO])
def append_journal_endpoint(
    payload: AppendJournalRequestDTO,
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
) -> list[JournalEntryDTO]:
    with handle_portfolio_exceptions("Journal lock timeout"):
        rows = service.structured_append_journal(payload.entry, portfolio_id=portfolio_id)
        return [JournalEntryDTO.model_validate(r) for r in rows]


# ---------------------------------------------------------
# Performance Endpoints
# ---------------------------------------------------------

@router.get("/api/portfolio/actual/performance", response_model=list[PerformanceSnapshotDTO])
def get_actual_performance(
    days: int = 30,
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
    yearly: YearlyReportService = Depends(get_yearly_report_service),
) -> list[PerformanceSnapshotDTO]:
    with handle_portfolio_exceptions("Performance lock timeout"):
        rows = service.get_structured_performance_history(days=days, portfolio_id=portfolio_id)
        return [PerformanceSnapshotDTO.model_validate(r) for r in yearly.add_daily_profit(portfolio_id, rows)]


@router.get("/api/portfolio/actual/yearly", response_model=YearlyReportDTO)
def get_yearly_report(
    portfolio_id: str = "default",
    service: YearlyReportService = Depends(get_yearly_report_service),
) -> YearlyReportDTO:
    """What each calendar year earned. Ask again after a few seconds while ``refreshing``."""
    with handle_portfolio_exceptions("Yearly report lock timeout"):
        return YearlyReportDTO.model_validate(service.get_report(portfolio_id))


@router.post("/api/portfolio/actual/yearly/refresh", response_model=YearlyReportDTO, status_code=202)
def refresh_yearly_report(
    portfolio_id: str = "default",
    service: YearlyReportService = Depends(get_yearly_report_service),
) -> YearlyReportDTO:
    """Read the prices again and work the years out anew, in the background. Follow it with the GET above."""
    with handle_portfolio_exceptions("Yearly report lock timeout"):
        return YearlyReportDTO.model_validate(service.refresh(portfolio_id))


@router.post("/api/portfolio/actual/performance/snapshot", response_model=list[PerformanceSnapshotDTO])
def trigger_performance_snapshot(
    refresh_prices: bool = False,
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
    yearly: YearlyReportService = Depends(get_yearly_report_service),
) -> list[PerformanceSnapshotDTO]:
    with handle_portfolio_exceptions("Performance lock timeout"):
        service.record_performance_snapshot(refresh_prices=refresh_prices, portfolio_id=portfolio_id)
        rows = service.get_structured_performance_history(days=365, portfolio_id=portfolio_id)
        return [PerformanceSnapshotDTO.model_validate(r) for r in yearly.add_daily_profit(portfolio_id, rows)]


@router.post("/api/portfolio/actual/performance/snapshot-all")
def trigger_performance_snapshot_all(
    refresh_prices: bool = False,
    service: PortfolioService = Depends(get_portfolio_service),
) -> dict[str, str]:
    with handle_portfolio_exceptions("Performance lock timeout"):
        results: dict[str, str] = {}
        for p in service.list_portfolios():
            msg = service.record_performance_snapshot(refresh_prices=refresh_prices, portfolio_id=p.id)
            results[p.id] = msg
        return results
