"""SCBAM Fund Click Synchronization Router (Hexagonal Driving Adapter)."""
import asyncio
from contextlib import contextmanager
import json
import threading
from typing import Any, Optional
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse, HTMLResponse

from api.auth import require_session, get_session_id
from api.dependencies import get_scbam_sync_service
from core.logger import get_logger
from core.security import sanitize_untrusted_html, validate_email_identifier
from api.schemas.scb_sync import (
    SCBAMBatchScanRequestDTO,
    SCBAMSingleScanEmailRequestDTO,
    SCBAMEmailListResponseDTO,
    SCBAMEmailMetadataDTO,
    SCBAMStagedItemDTO,
    SCBAMStagedItemFeeDTO,
    SCBAMScanResponseDTO,
    SCBAMCommitRequestDTO,
    SCBAMCommitResponseDTO,
    SCBAMEmailHtmlResponseDTO,
)
from api.schemas.portfolio import ActualPortfolioStateDTO
from tools.portfolio.domain.errors import (
    StagedScanExpiredError,
    StagedScanForbiddenError,
    StagedScanNotFoundError,
    TradeDuplicateError,
    TradeReconciliationError,
)
from tools.portfolio.domain.models import TradeImportItem

logger = get_logger(__name__)
router = APIRouter(prefix="/api/portfolio/scb", tags=["SCBAM Sync"], dependencies=[Depends(require_session)])


@contextmanager
def _map_scb_exceptions():
    try:
        yield
    except StagedScanNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except StagedScanExpiredError as e:
        raise HTTPException(status_code=status.HTTP_410_GONE, detail=str(e))
    except StagedScanForbiddenError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e))
    except TradeDuplicateError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    except TradeReconciliationError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(e))
    except TimeoutError as e:
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("SCBAM sync processing failed: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="เกิดข้อผิดพลาดภายในระบบระหว่างประมวลผล SCBAM",
        ) from e


def _item_to_dto(it: TradeImportItem) -> SCBAMStagedItemDTO:
    price_str = f"{it.price:f}"
    if "." in price_str:
        price_str = price_str.rstrip("0").rstrip(".")
    return SCBAMStagedItemDTO(
        item_id=it.item_id,
        trade_date=it.trade_date,
        settlement_date=it.settlement_date,
        symbol=it.symbol,
        action=it.action,
        units=f"{it.units:g}",
        price=price_str,
        gross_amount=f"{it.gross_amount:.2f}",
        fees=SCBAMStagedItemFeeDTO(
            commission=f"{it.fees.commission:.2f}",
            vat=f"{it.fees.vat:.2f}",
            other_fees=f"{it.fees.other_fees:.2f}",
            fee_currency=it.fees.fee_currency,
        ),
        net_amount=f"{it.net_amount:.2f}",
        currency=it.currency,
        exchange_rate=f"{it.exchange_rate:.4f}" if it.exchange_rate else None,
        confirmation_no=it.confirmation_no,
        order_id=it.order_id,
        source=it.source,
        fingerprint=it.fingerprint,
        line_index=it.line_index,
        cash_adjusted=it.cash_adjusted,
        asset_type=getattr(it, "asset_type", "Mutual Fund"),
    )


@router.get("/emails", response_model=SCBAMEmailListResponseDTO)
def search_scbam_emails_endpoint(
    query: str = "",
    limit: int = 500,
    sync_service: Any = Depends(get_scbam_sync_service),
) -> SCBAMEmailListResponseDTO:
    if not sync_service:
        raise HTTPException(status_code=503, detail="SCBAM Sync Service is not available")
    with _map_scb_exceptions():
        items = sync_service.email_source.search_scbam_emails(query=query, limit=limit)
        return SCBAMEmailListResponseDTO(
            emails=[
                SCBAMEmailMetadataDTO(
                    message_id=m.message_id,
                    attachment_id=m.attachment_id,
                    subject=m.subject,
                    sender=m.sender,
                    received_at=m.received_at,
                    filename=m.filename,
                    size_bytes=m.size_bytes,
                )
                for m in items
            ]
        )


@router.post("/scan/email", response_model=SCBAMScanResponseDTO)
def scan_email_endpoint(
    payload: SCBAMSingleScanEmailRequestDTO,
    session_id: str = Depends(get_session_id),
    sync_service: Any = Depends(get_scbam_sync_service),
) -> SCBAMScanResponseDTO:
    if not sync_service:
        raise HTTPException(status_code=503, detail="SCBAM Sync Service is not available")
    with _map_scb_exceptions():
        safe_msg_id = validate_email_identifier(payload.message_id, "message_id")
        scan_id, items = sync_service.scan_scbam_email(
            message_id=safe_msg_id,
            portfolio_id=payload.portfolio_id,
            session_id=session_id,
        )
        dto_items = [_item_to_dto(it) for it in items]
        return SCBAMScanResponseDTO(
            scan_id=scan_id,
            item_count=len(dto_items),
            items=dto_items,
        )


@router.post("/scan/batch-stream")
async def scan_batch_stream_endpoint(
    payload: SCBAMBatchScanRequestDTO,
    request: Request,
    session_id: str = Depends(get_session_id),
    sync_service: Any = Depends(get_scbam_sync_service),
) -> StreamingResponse:
    if not sync_service:
        raise HTTPException(status_code=503, detail="SCBAM Sync Service is not available")

    async def event_generator():
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        cancel_event = threading.Event()

        def sync_worker():
            try:
                for raw_line in sync_service.stream_scbam_sync(
                    portfolio_id=payload.portfolio_id,
                    since_date=payload.since_date,
                    limit=payload.limit,
                    session_id=session_id,
                ):
                    if cancel_event.is_set():
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, raw_line)
                if not cancel_event.is_set():
                    loop.call_soon_threadsafe(queue.put_nowait, None)
            except Exception as e:
                logger.exception("SCBAM batch sync worker failed: %s", e)
                if not cancel_event.is_set():
                    err_event = f"event: error\ndata: {json.dumps({'message': 'เกิดข้อผิดพลาดภายในระบบระหว่างซิงก์ SCBAM'}, ensure_ascii=False)}\n\n"
                    loop.call_soon_threadsafe(queue.put_nowait, err_event)
                    loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=sync_worker, daemon=True).start()

        try:
            while True:
                if await request.is_disconnected():
                    cancel_event.set()
                    break
                try:
                    raw_chunk = await asyncio.wait_for(queue.get(), timeout=3.0)
                    if raw_chunk is None:
                        break
                    yield raw_chunk
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
        finally:
            cancel_event.set()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/staged/{scan_id}", response_model=SCBAMScanResponseDTO)
def get_staged_endpoint(
    scan_id: str,
    session_id: str = Depends(get_session_id),
    sync_service: Any = Depends(get_scbam_sync_service),
) -> SCBAMScanResponseDTO:
    if not sync_service:
        raise HTTPException(status_code=503, detail="SCBAM Sync Service is not available")
    with _map_scb_exceptions():
        items = sync_service.get_staged(scan_id, session_id=session_id)
        dto_items = [_item_to_dto(it) for it in items]
        return SCBAMScanResponseDTO(
            scan_id=scan_id,
            item_count=len(dto_items),
            items=dto_items,
        )


@router.post("/commit/{scan_id}", response_model=SCBAMCommitResponseDTO)
def commit_staged_endpoint(
    scan_id: str,
    payload: SCBAMCommitRequestDTO,
    session_id: str = Depends(get_session_id),
    sync_service: Any = Depends(get_scbam_sync_service),
) -> SCBAMCommitResponseDTO:
    if not sync_service:
        raise HTTPException(status_code=503, detail="SCBAM Sync Service is not available")
    with _map_scb_exceptions():
        state, imported_count = sync_service.commit_scbam_sync(
            portfolio_id=payload.portfolio_id,
            scan_session_id=scan_id,
            selected_item_ids=payload.selected_item_ids,
            session_id=session_id,
        )
        return SCBAMCommitResponseDTO(
            ok=True,
            imported_count=imported_count,
            state=ActualPortfolioStateDTO.model_validate(state.model_dump(exclude_none=True)),
        )


@router.get("/emails/{email_id}/html", response_class=HTMLResponse)
def get_email_html_endpoint(
    email_id: str,
    sync_service: Any = Depends(get_scbam_sync_service),
) -> HTMLResponse:
    if not sync_service:
        raise HTTPException(status_code=503, detail="SCBAM Sync Service is not available")
    with _map_scb_exceptions():
        safe_email_id = validate_email_identifier(email_id, "email_id")
        raw_html = sync_service.get_email_html(safe_email_id)
        safe_html = sanitize_untrusted_html(raw_html)
        return HTMLResponse(
            content=safe_html,
            headers={
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "SAMEORIGIN",
                "Content-Security-Policy": (
                    "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data: https:; "
                    "frame-ancestors 'self' http://localhost:5173 http://localhost:8000 http://127.0.0.1:5173 http://127.0.0.1:8000"
                ),
            },
        )
