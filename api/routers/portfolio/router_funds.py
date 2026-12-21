"""FastAPI Router for Thai Mutual Funds, Performance, and Look-Through Constituents.

Architecture Layer: api/routers/portfolio/
Handles:
- GET  /api/portfolio/funds/search: Search Thai mutual fund catalog
- POST /api/portfolio/funds/compare: Compare 2-4 funds (Base-100, weekly correlation, overlap)
- GET  /api/portfolio/funds/{symbol:path}/performance: Single fund performance, risk, and NAV curve
- GET  /api/portfolio/funds/{symbol:path}/constituents: Single fund constituent look-through
- GET  /api/portfolio/{portfolio_id}/look-through: Portfolio-wide look-through overlap analysis
"""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status

from api.auth import require_session
from api.dependencies import get_fund_look_through_service, get_fund_performance_service
from api.routers.portfolio.common import handle_portfolio_exceptions
from application.portfolio.fund_look_through_service import FundLookThroughService
from application.portfolio.fund_performance_ports import (
    FundCompareValidationError,
    FundDataUnavailableError,
    FundNotFoundError,
)
from application.portfolio.fund_performance_service import FundPerformanceService
from schemas.fund_performance_schemas import (
    FundCompareRequestDTO,
    FundCompareResponseDTO,
    FundPerformanceDTO,
    FundSearchItemDTO,
    FundTimeframeLiteral,
)
from schemas.portfolio_advisory_schemas import (
    FundConstituentsDTO,
    PortfolioLookThroughReportDTO,
)

log = logging.getLogger(__name__)

router = APIRouter(tags=["Portfolio Funds"])


@router.get(
    "/api/portfolio/funds/search",
    response_model=list[FundSearchItemDTO],
    summary="Search Thai mutual fund catalog by short code or Thai/English name",
    dependencies=[Depends(require_session)],
)
def search_funds_endpoint(
    q: str = Query(default="", description="Search query (code or name)"),
    limit: int = Query(default=20, ge=1, le=50),
    performance_service: FundPerformanceService = Depends(get_fund_performance_service),
) -> list[FundSearchItemDTO]:
    """Searches the Thai mutual fund directory. Declared before {symbol:path} routes."""
    with handle_portfolio_exceptions():
        return performance_service.search_funds(query=q, limit=limit)


@router.post(
    "/api/portfolio/funds/compare",
    response_model=FundCompareResponseDTO,
    summary="Compare 2 to 4 mutual funds (Base-100 chart, weekly correlations, overlaps)",
    dependencies=[Depends(require_session)],
)
def compare_funds_endpoint(
    payload: FundCompareRequestDTO,
    performance_service: FundPerformanceService = Depends(get_fund_performance_service),
) -> FundCompareResponseDTO:
    """Compares 2-4 unique funds using aligned NAV series and ISO-week correlations."""
    with handle_portfolio_exceptions():
        try:
            return performance_service.compare_funds_dto(
                symbols=payload.symbols,
                timeframe=payload.timeframe,
                portfolio_id=payload.portfolio_id,
            )
        except FundCompareValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        except FundNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except FundDataUnavailableError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc


@router.get(
    "/api/portfolio/funds/{symbol:path}/performance",
    response_model=FundPerformanceDTO,
    summary="Get single fund NAV performance, risk metrics, provenance, and chart series",
    dependencies=[Depends(require_session)],
)
def get_fund_performance_endpoint(
    symbol: str,
    timeframe: FundTimeframeLiteral = Query(default="3Y"),
    portfolio_id: Optional[str] = Query(default=None),
    include_benchmark: bool = Query(default=False),
    performance_service: FundPerformanceService = Depends(get_fund_performance_service),
) -> FundPerformanceDTO:
    """Returns deterministic Decimal-backed NAV returns, risk metrics, and downsampled curve."""
    with handle_portfolio_exceptions():
        try:
            return performance_service.get_fund_performance_dto(
                symbol=symbol,
                timeframe=timeframe,
                portfolio_id=portfolio_id,
                include_benchmark=include_benchmark,
            )
        except FundNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except FundDataUnavailableError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc


@router.get(
    "/api/portfolio/funds/{symbol:path}/constituents",
    response_model=FundConstituentsDTO,
    summary="Get single fund top holdings, sector breakdown, and asset allocation",
    dependencies=[Depends(require_session)],
)
def get_fund_constituents_endpoint(
    symbol: str,
    portfolio_id: Optional[str] = Query(default=None),
    look_through_service: FundLookThroughService = Depends(get_fund_look_through_service),
) -> FundConstituentsDTO:
    """Returns look-through constituent holdings and sector distributions for a Thai mutual fund or PVD symbol."""
    with handle_portfolio_exceptions():
        dto = look_through_service.get_fund_constituents_dto(
            symbol=symbol,
            portfolio_id=portfolio_id,
        )
        if not dto:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Constituents data not found for fund '{symbol}'",
            )
        return dto


@router.get(
    "/api/portfolio/{portfolio_id}/look-through",
    response_model=PortfolioLookThroughReportDTO,
    summary="Get portfolio-wide look-through overlap and true economic exposure",
    dependencies=[Depends(require_session)],
)
def get_portfolio_look_through_endpoint(
    portfolio_id: str,
    look_through_service: FundLookThroughService = Depends(get_fund_look_through_service),
) -> PortfolioLookThroughReportDTO:
    """Calculates cross-fund equity overlaps, true sector allocations, and hidden concentration caps for a portfolio."""
    with handle_portfolio_exceptions():
        return look_through_service.get_portfolio_look_through_dto(portfolio_id=portfolio_id)

