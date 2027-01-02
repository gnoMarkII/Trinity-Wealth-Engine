"""Inbound HTTP adapter for the gross margin of a company over the years."""
from fastapi import APIRouter, Depends, HTTPException

from api.dependencies import get_margin_cycle_service
from api.schemas import MarginCycleDTO
from application.equity.margin_cycle_service import MarginCycleService, MarginCycleUnavailableError

router = APIRouter()


@router.get("/{ticker}/margin-cycle", response_model=MarginCycleDTO)
def get_margin_cycle(ticker: str, service: MarginCycleService = Depends(get_margin_cycle_service)) -> MarginCycleDTO:
    try:
        return MarginCycleDTO(**service.get(ticker))
    except MarginCycleUnavailableError as exc:
        raise HTTPException(status_code=503, detail="The company's accounts cannot be read right now") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


__all__ = ["router", "get_margin_cycle"]
