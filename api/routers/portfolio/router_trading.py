"""FastAPI Sub-router for Trades, Cash Flows, Incomes, FX Rates, and Holding Edits."""
from datetime import date, datetime, timezone
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, status

from api.auth import require_session
from api.dependencies import get_portfolio_application, get_portfolio_service
from tools.portfolio.application import PortfolioApplication
from tools.portfolio.service import PortfolioService
from api.schemas import (
    ActualPortfolioStateDTO,
    TradeRequestDTO,
    CashFlowItemDTO,
    CashFlowRequestDTO,
    ConfirmDividendRequestDTO,
    CoopDividendYearRequestDTO,
    EditIncomeRequestDTO,
    IncomeRequestDTO,
    EditHoldingRequestDTO,
    FXRateResponseDTO,
    SyncDividendsResponseDTO,
)
from api.routers.portfolio.common import handle_portfolio_exceptions

router = APIRouter(dependencies=[Depends(require_session)])


@router.post("/api/portfolio/actual/trade", response_model=ActualPortfolioStateDTO)
def execute_trade_endpoint(
    payload: TradeRequestDTO,
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
) -> ActualPortfolioStateDTO:
    with handle_portfolio_exceptions():
        state = service.structured_execute_trade(
            symbol=payload.symbol,
            asset_type=payload.asset_type,
            action=payload.action,
            units=payload.units,
            price=payload.price,
            currency=payload.currency,
            exchange_rate=payload.exchange_rate,
            date=payload.date,
            notes=payload.notes,
            bucket_id=payload.bucket_id,
            portfolio_id=portfolio_id,
            paid_outside_cash=payload.paid_outside_cash,
        )
        return ActualPortfolioStateDTO.model_validate(state.model_dump(exclude_none=True))


@router.post("/api/portfolio/actual/cashflow", response_model=ActualPortfolioStateDTO)
def manage_cash_flow_endpoint(
    payload: CashFlowRequestDTO,
    portfolio_id: str = "default",
    application: PortfolioApplication = Depends(get_portfolio_application),
) -> ActualPortfolioStateDTO:
    with handle_portfolio_exceptions():
        state = application.cash_flow_service.structured_manage_cash_flow(
            amount=payload.amount,
            action=payload.action,
            currency=payload.currency,
            exchange_rate=payload.exchange_rate,
            date=payload.date,
            notes=payload.notes,
            portfolio_id=portfolio_id,
            idempotency_key=payload.idempotency_key,
            history_only=payload.history_only,
        )
        return ActualPortfolioStateDTO.model_validate(state.model_dump(exclude_none=True))


@router.get("/api/portfolio/actual/cashflows", response_model=list[CashFlowItemDTO])
def list_cash_flows_endpoint(
    portfolio_id: str = "default",
    application: PortfolioApplication = Depends(get_portfolio_application),
) -> list[CashFlowItemDTO]:
    """Recorded deposits and withdrawals, newest first."""
    with handle_portfolio_exceptions():
        rows = application.cash_flow_service.list_cash_flows(portfolio_id=portfolio_id)
        return [CashFlowItemDTO.model_validate(r) for r in rows]


@router.post("/api/portfolio/actual/cashflows/{event_id}/undo", response_model=ActualPortfolioStateDTO)
def undo_cash_flow_endpoint(
    event_id: str,
    portfolio_id: str = "default",
    application: PortfolioApplication = Depends(get_portfolio_application),
) -> ActualPortfolioStateDTO:
    """Cancel a mistaken deposit or withdrawal by recording its opposite."""
    with handle_portfolio_exceptions():
        state = application.cash_flow_service.undo_cash_flow(event_id=event_id, portfolio_id=portfolio_id)
        return ActualPortfolioStateDTO.model_validate(state.model_dump(exclude_none=True))


@router.post("/api/portfolio/actual/income", response_model=ActualPortfolioStateDTO)
def record_income_endpoint(
    payload: IncomeRequestDTO,
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
) -> ActualPortfolioStateDTO:
    with handle_portfolio_exceptions():
        state = service.structured_record_income(
            income_type=payload.income_type,
            amount_thb=payload.amount_thb,
            source_symbol=payload.source_symbol,
            date=payload.date,
            notes=payload.notes,
            portfolio_id=portfolio_id,
        )
        return ActualPortfolioStateDTO.model_validate(state.model_dump(exclude_none=True))


@router.post("/api/portfolio/actual/dividends/confirm", response_model=ActualPortfolioStateDTO)
def confirm_dividend_endpoint(
    payload: ConfirmDividendRequestDTO,
    portfolio_id: str = "default",
    application: PortfolioApplication = Depends(get_portfolio_application),
) -> ActualPortfolioStateDTO:
    """Record that a dividend arrived: it leaves the waiting list and is added to cash."""
    with handle_portfolio_exceptions():
        state = application.cash_flow_service.confirm_dividend(
            symbol=payload.symbol,
            ex_date=payload.ex_date,
            amount=payload.amount,
            already_in_cash=payload.already_in_cash,
            portfolio_id=portfolio_id,
        )
        return ActualPortfolioStateDTO.model_validate(state.model_dump(exclude_none=True))


@router.put("/api/portfolio/actual/holdings/{symbol}/coop-dividends/{year_end}", response_model=ActualPortfolioStateDTO)
def set_coop_dividend_year_endpoint(
    symbol: str,
    year_end: date,
    payload: CoopDividendYearRequestDTO,
    portfolio_id: str = "default",
    application: PortfolioApplication = Depends(get_portfolio_application),
) -> ActualPortfolioStateDTO:
    """Enter or change the dividend rate of one accounting year of cooperative shares."""
    with handle_portfolio_exceptions():
        state = application.cash_flow_service.set_coop_dividend_year(
            symbol=symbol,
            year_end=year_end.isoformat(),
            rate_percent=payload.rate_percent,
            pay_date=payload.pay_date.isoformat(),
            portfolio_id=portfolio_id,
        )
        return ActualPortfolioStateDTO.model_validate(state.model_dump(exclude_none=True))


@router.delete("/api/portfolio/actual/holdings/{symbol}/coop-dividends/{year_end}", response_model=ActualPortfolioStateDTO)
def remove_coop_dividend_year_endpoint(
    symbol: str,
    year_end: date,
    portfolio_id: str = "default",
    application: PortfolioApplication = Depends(get_portfolio_application),
) -> ActualPortfolioStateDTO:
    """Take back the rate of an accounting year whose dividend has not been received."""
    with handle_portfolio_exceptions():
        state = application.cash_flow_service.remove_coop_dividend_year(
            symbol=symbol, year_end=year_end.isoformat(), portfolio_id=portfolio_id
        )
        return ActualPortfolioStateDTO.model_validate(state.model_dump(exclude_none=True))


@router.put("/api/portfolio/actual/income/{income_id}", response_model=ActualPortfolioStateDTO)
def edit_income_endpoint(
    income_id: str,
    payload: EditIncomeRequestDTO,
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
) -> ActualPortfolioStateDTO:
    """Correct a recorded income in place: cash moves by the difference, totals are rebuilt."""
    with handle_portfolio_exceptions():
        state = service.edit_income(
            income_id=income_id,
            amount_thb=payload.amount_thb,
            date=payload.date,
            notes=payload.notes,
            portfolio_id=portfolio_id,
        )
        return ActualPortfolioStateDTO.model_validate(state.model_dump(exclude_none=True))


@router.delete("/api/portfolio/actual/income/{income_id}", response_model=ActualPortfolioStateDTO)
def delete_income_endpoint(
    income_id: str,
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
) -> ActualPortfolioStateDTO:
    """Reverse a recorded income: cash, this year's passive income and its dividend round."""
    with handle_portfolio_exceptions():
        state = service.delete_income(income_id=income_id, portfolio_id=portfolio_id)
        return ActualPortfolioStateDTO.model_validate(state.model_dump(exclude_none=True))


@router.put("/api/portfolio/actual/holdings/{symbol}/edit", response_model=ActualPortfolioStateDTO)
def edit_holding_endpoint(
    symbol: str,
    payload: EditHoldingRequestDTO,
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
) -> ActualPortfolioStateDTO:
    with handle_portfolio_exceptions():
        state = service.structured_edit_holding(
            symbol=symbol,
            units=payload.units,
            avg_cost=payload.avg_cost,
            accumulated_dividend_thb=payload.accumulated_dividend_thb,
            asset_type=payload.asset_type,
            reason=payload.reason,
            bucket_id=payload.bucket_id,
            portfolio_id=portfolio_id,
            dividend_withholding_rate=payload.dividend_withholding_rate,
            reset_dividend_withholding_rate=payload.reset_dividend_withholding_rate,
            market=payload.market,
            reset_market=payload.reset_market,
            resume_dividend_sync=payload.resume_dividend_sync,
            reset_bucket=payload.reset_bucket,
        )
        return ActualPortfolioStateDTO.model_validate(state.model_dump(exclude_none=True))


@router.delete("/api/portfolio/actual/holdings/{symbol}", response_model=ActualPortfolioStateDTO)
def remove_holding_endpoint(
    symbol: str,
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
) -> ActualPortfolioStateDTO:
    with handle_portfolio_exceptions():
        state = service.structured_remove_holding(symbol, portfolio_id=portfolio_id)
        return ActualPortfolioStateDTO.model_validate(state.model_dump(exclude_none=True))


@router.get("/api/portfolio/actual/fx-rate", response_model=FXRateResponseDTO)
def get_fx_rate_endpoint(
    date: Optional[str] = None,
    service: PortfolioService = Depends(get_portfolio_service),
) -> FXRateResponseDTO:
    with handle_portfolio_exceptions(f"Get FX rate for date '{date}'"):
        rate, source = service.fetch_fx_rate(date_str=date)
        if source == "fallback":
            # Fail closed: a placeholder rate must never be pre-filled into a trade
            # form and come back as if the user had typed it.
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="ดึงอัตรา USDTHB จากผู้ให้บริการไม่ได้ — กรุณากรอกอัตราแลกเปลี่ยนเอง",
            )
        return FXRateResponseDTO(
            date=date or datetime.now(timezone.utc).isoformat()[:10],
            currency_pair="USDTHB",
            rate=rate,
            source=source,
        )


@router.post("/api/portfolio/actual/sync-dividends", response_model=SyncDividendsResponseDTO)
def sync_dividends_endpoint(
    portfolio_id: str = "default",
    service: PortfolioService = Depends(get_portfolio_service),
) -> SyncDividendsResponseDTO:
    with handle_portfolio_exceptions(f"Sync dividends for portfolio '{portfolio_id}'"):
        raw_data = service.sync_dividends_from_history(portfolio_id=portfolio_id)
        return SyncDividendsResponseDTO.model_validate(raw_data)
