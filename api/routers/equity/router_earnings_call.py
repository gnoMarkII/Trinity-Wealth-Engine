"""Inbound HTTP adapter for Earnings Call Summarization & Kanban Dispatch."""
from decimal import Decimal
from typing import Any, Dict, Optional, Tuple
from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from api.schemas.equity import (
    EarningsCallSummarizeRequest,
    EarningsCallSummarizeResponse,
    EarningsCallRunResponse,
    EarningsCallListResponse,
    EarningsCallNoteItem,
    EarningsBridgeDTO,
)
from core.equity_analytics.earnings_bridge import (
    DriverCategory,
    EarningsBridgeEngine,
    EarningsDriver,
)
from api.dependencies import get_earnings_call_service, get_promise_service
from application.earnings_call.dto import (
    EarningsCallSummarizeRequestDTO,
    EarningsCallRunDTO,
)
from application.earnings_call.promise_service import PromiseApplicationService
from schemas.promise_schemas import (
    PromiseSyncResponseDTO,
    PromiseLedgerDTO,
    PromiseItemDTO,
    TranscriptCallDTO,
)
from application.earnings_call.errors import (
    EarningsCallValidationError,
    EarningsCallProviderUnavailableError,
    EarningsCallRunNotFoundError,
    EarningsCallTickerMismatchError,
    EarningsCallRunNotReadyError,
    EarningsCallRunInProgressError,
)
from application.earnings_call.service import EarningsCallApplicationService
from application.earnings_call.workflow import EarningsCallRunStatus
from core.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


def _to_summarize_response(run: EarningsCallRunDTO) -> EarningsCallSummarizeResponse:
    return EarningsCallSummarizeResponse(
        run_id=run.run_id,
        ticker=run.ticker,
        period=run.period,
        status=run.status.value,
        kanban_status=run.kanban_status.value,
        highlights=run.highlights,
        vault_path=run.vault_path,
        kanban_card_id=run.kanban_card_id,
        reused_existing_run=run.reused_existing_run,
        is_idempotent_replay=run.is_idempotent_replay,
    )


def _to_run_response(run: EarningsCallRunDTO) -> EarningsCallRunResponse:
    return EarningsCallRunResponse(
        run_id=run.run_id,
        ticker=run.ticker,
        period=run.period,
        status=run.status.value,
        kanban_status=run.kanban_status.value,
        highlights=run.highlights,
        vault_path=run.vault_path,
        kanban_card_id=run.kanban_card_id,
        reused_existing_run=run.reused_existing_run,
        is_idempotent_replay=run.is_idempotent_replay,
        last_error_code=run.last_error_code,
        created_at=run.created_at,
        updated_at=run.updated_at,
    )


@router.post(
    "/{ticker}/earnings-call/summarize",
    response_model=EarningsCallSummarizeResponse,
    status_code=status.HTTP_200_OK,
    summary="Summarize Earnings Call Transcript",
)
def summarize_earnings_call(
    ticker: str,
    body: EarningsCallSummarizeRequest,
    response: Response,
    service: EarningsCallApplicationService = Depends(get_earnings_call_service),
) -> EarningsCallSummarizeResponse:
    """Summarizes an earnings call transcript, writes highlights & raw text to Obsidian, and dispatches to Kanban via Outbox."""
    request_dto = EarningsCallSummarizeRequestDTO(
        ticker=ticker,
        period=body.period,
        transcript=body.transcript,
    )
    try:
        run = service.summarize_and_store(request_dto)
    except EarningsCallValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except EarningsCallProviderUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM provider is currently unavailable or timed out. Please try again shortly.",
        ) from exc
    except EarningsCallRunInProgressError as exc:
        try:
            run = service.get_run_for_ticker(ticker=ticker, run_id=exc.run_id)
        except Exception as read_exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="An unexpected error occurred while reading the earnings call run.",
            ) from read_exc
        response.status_code = status.HTTP_202_ACCEPTED
        return _to_summarize_response(run)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing the earnings call.",
        ) from exc

    if run.status != EarningsCallRunStatus.COMPLETED:
        response.status_code = status.HTTP_202_ACCEPTED

    return _to_summarize_response(run)


@router.get(
    "/{ticker}/earnings-call/runs/{run_id}",
    response_model=EarningsCallRunResponse,
    status_code=status.HTTP_200_OK,
    summary="Get Earnings Call Run Status",
)
def get_earnings_call_run(
    ticker: str,
    run_id: str,
    service: EarningsCallApplicationService = Depends(get_earnings_call_service),
) -> EarningsCallRunResponse:
    """Fetches status and artifacts of a specific earnings call workflow run."""
    try:
        run = service.get_run_for_ticker(ticker=ticker, run_id=run_id)
    except (EarningsCallRunNotFoundError, EarningsCallTickerMismatchError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while fetching the run.",
        ) from exc

    return _to_run_response(run)


@router.post(
    "/{ticker}/earnings-call/runs/{run_id}/retry",
    response_model=EarningsCallRunResponse,
    status_code=status.HTTP_200_OK,
    summary="Retry Earnings Call Kanban Delivery",
)
def retry_earnings_call_run(
    ticker: str,
    run_id: str,
    response: Response,
    service: EarningsCallApplicationService = Depends(get_earnings_call_service),
) -> EarningsCallRunResponse:
    """Manually retries Kanban card dispatch for an earnings call run."""
    try:
        run = service.retry_run_for_ticker(ticker=ticker, run_id=run_id)
    except (EarningsCallRunNotFoundError, EarningsCallTickerMismatchError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except EarningsCallRunNotReadyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except EarningsCallRunInProgressError as exc:
        try:
            run = service.get_run_for_ticker(ticker=ticker, run_id=exc.run_id)
        except Exception as read_exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="An unexpected error occurred while reading the earnings call run.",
            ) from read_exc
        response.status_code = status.HTTP_202_ACCEPTED
        return _to_run_response(run)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while retrying the run.",
        ) from exc

    if run.status != EarningsCallRunStatus.COMPLETED:
        response.status_code = status.HTTP_202_ACCEPTED

    return _to_run_response(run)


@router.get(
    "/{ticker}/earnings-calls",
    response_model=EarningsCallListResponse,
    status_code=status.HTTP_200_OK,
    summary="List Existing Earnings Calls for Ticker",
)
def get_earnings_calls(
    ticker: str,
    service: EarningsCallApplicationService = Depends(get_earnings_call_service),
) -> EarningsCallListResponse:
    """Retrieves all existing earnings call notes and parsed AI highlights for a ticker."""
    try:
        notes = service.list_earnings_calls(ticker=ticker)
    except EarningsCallValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while listing earnings calls.",
        ) from exc

    items = [
        EarningsCallNoteItem(
            title=n.title,
            ticker=n.ticker,
            period=n.period,
            vault_path=n.vault_path,
            highlights=n.highlights,
            date=n.date,
            last_updated=n.last_updated,
            has_full_transcript=n.has_full_transcript,
        )
        for n in notes
    ]

    return EarningsCallListResponse(
        ticker=ticker.upper(),
        total_count=len(items),
        items=items,
    )


@router.get(
    "/{ticker}/earnings-call/ledger",
    response_model=PromiseSyncResponseDTO,
    status_code=status.HTTP_200_OK,
    summary="Get 8-Quarter Promise Check Ledger & Scores",
)
def get_promise_ledger(
    ticker: str,
    promise_service: PromiseApplicationService = Depends(get_promise_service),
) -> PromiseSyncResponseDTO:
    """Retrieve existing 8-quarter earnings commitments, resolution status, and credibility metrics."""
    result = promise_service.get_sync_response(ticker=ticker)
    if not result:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No promise ledger found for {ticker.upper()}. Run POST /{ticker}/earnings-call/sync first.",
        )
    return result


@router.post(
    "/{ticker}/earnings-call/sync",
    response_model=PromiseSyncResponseDTO,
    status_code=status.HTTP_200_OK,
    summary="Sync Rolling 8-Quarter Earnings Transcripts & Recalculate Scores",
)
def sync_promise_ledger(
    ticker: str,
    force_refresh: bool = False,
    limit_calls: int = 8,
    promise_service: PromiseApplicationService = Depends(get_promise_service),
) -> PromiseSyncResponseDTO:
    """Discovers earnings calls, ingests transcripts, resolves promises, and persists credibility metrics."""
    try:
        return promise_service.sync_ledger(
            ticker=ticker,
            force_refresh=force_refresh,
            limit_calls=limit_calls,
        )
    except Exception as exc:
        logger.exception("Failed to sync promise ledger for %s: %s", ticker, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to sync promise ledger due to an internal error.",
        ) from exc


from application.earnings_call.disclosures import get_verified_earnings_disclosure


@router.get(
    "/{ticker}/earnings-bridge",
    response_model=EarningsBridgeDTO,
    status_code=status.HTTP_200_OK,
    summary="Get Deterministic Reported-vs-Expected Earnings Surprise Bridge",
)
def get_earnings_bridge(
    ticker: str,
    period: Optional[str] = Query(default="Q3 2026", description="Reporting period"),
) -> EarningsBridgeDTO:
    """Computes deterministic driver bridge comparing reported vs consensus earnings (Chapter 5)."""
    clean_ticker = ticker.strip().upper()
    period_str = (period or "Q3 2026").strip()

    disclosure = get_verified_earnings_disclosure(clean_ticker, period_str)
    if not disclosure:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Earnings bridge data unavailable for ticker '{clean_ticker}' and period '{period_str}'. No verified source filing found.",
        )

    as_of = disclosure.get("as_of_date", "2026-11-05")

    bridge = EarningsBridgeEngine.build_earnings_bridge(
        ticker=clean_ticker,
        period=period_str,
        as_of_date=as_of,
        revenue_reported=disclosure["revenue_reported"],
        revenue_consensus=disclosure["revenue_consensus"],
        eps_reported=disclosure["eps_reported"],
        eps_consensus=disclosure["eps_consensus"],
        revenue_unit=disclosure["revenue_unit"],
        eps_unit=disclosure["eps_unit"],
        ebit_margin_reported=disclosure["margin_reported"],
        ebit_margin_consensus=disclosure["margin_consensus"],
        revenue_drivers=disclosure["drivers"],
    )

    data = bridge.to_dict()
    return EarningsBridgeDTO(**data)


__all__ = [
    "router",
    "summarize_earnings_call",
    "get_earnings_call_run",
    "retry_earnings_call_run",
    "get_earnings_calls",
    "get_promise_ledger",
    "sync_promise_ledger",
    "get_earnings_bridge",
]
