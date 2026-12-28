"""Inbound HTTP adapter for what a company does and where its revenue comes from."""
from fastapi import APIRouter, Depends, HTTPException

from api.dependencies import get_company_profile_service
from api.schemas import CompanyProfileDTO
from application.equity.company_profile_service import CompanyProfileService

router = APIRouter()


@router.get("/{ticker}/company-profile", response_model=CompanyProfileDTO)
def get_company_profile(ticker: str, service: CompanyProfileService = Depends(get_company_profile_service)) -> CompanyProfileDTO:
    try:
        found = service.get(ticker)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return CompanyProfileDTO(**{**found, "revenue_year": found["revenue_year"] or None})


__all__ = ["router", "get_company_profile"]
