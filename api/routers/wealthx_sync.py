"""WealthX Trade Confirmation Synchronization Router (Hexagonal Driving Adapter)."""
import asyncio
from contextlib import contextmanager
import json
from pathlib import Path
import threading
from typing import Any, Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from api.auth import require_session, get_session_id
from api.dependencies import get_wealthx_sync_service
from core.logger import get_logger
from core.security import sanitize_content_disposition_filename, validate_email_identifier
from api.schemas.wealthx_sync import (
    WealthXBatchScanRequestDTO,
    WealthXEmailListResponseDTO,
    WealthXEmailMetadataDTO,
    WealthXScanEmailRequestDTO,
    WealthXStagedItemDTO,
    WealthXStagedItemFeeDTO,
    WealthXScanResponseDTO,
    WealthXCommitRequestDTO,
    WealthXCommitResponseDTO,
    WealthXPdfRequestDTO,
    WealthXPdfTextRequestDTO,
    WealthXPdfTextPageDTO,
    WealthXPdfTextResponseDTO,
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
router = APIRouter(prefix="/api/portfolio/wealthx", tags=["WealthX Sync"], dependencies=[Depends(require_session)])


@contextmanager
def _map_wealthx_exceptions():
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
        logger.exception("WealthX sync processing failed: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="เกิดข้อผิดพลาดภายในระบบระหว่างประมวลผล WealthX",
        ) from e


def _item_to_dto(it: TradeImportItem) -> WealthXStagedItemDTO:
    price_str = f"{it.price:f}"
    if "." in price_str:
        price_str = price_str.rstrip("0").rstrip(".")
    return WealthXStagedItemDTO(
        item_id=it.item_id,
        trade_date=it.trade_date,
        settlement_date=it.settlement_date,
        symbol=it.symbol,
        action=it.action,
        units=f"{it.units:g}",
        price=price_str,
        gross_amount=f"{it.gross_amount:.2f}",
        fees=WealthXStagedItemFeeDTO(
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
        asset_type=getattr(it, "asset_type", "Fund"),
    )


@router.get("/emails", response_model=WealthXEmailListResponseDTO)
def search_wealthx_emails_endpoint(
    query: str = "",
    limit: int = 500,
    sync_service: Any = Depends(get_wealthx_sync_service),
) -> WealthXEmailListResponseDTO:
    if not sync_service:
        raise HTTPException(status_code=503, detail="WealthX Sync Service is not available")
    with _map_wealthx_exceptions():
        items = sync_service.scan_emails(query=query, limit=limit)
        return WealthXEmailListResponseDTO(
            emails=[
                WealthXEmailMetadataDTO(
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


@router.post("/scan/batch-stream")
async def scan_batch_stream_endpoint(
    payload: WealthXBatchScanRequestDTO,
    request: Request,
    session_id: str = Depends(get_session_id),
    sync_service: Any = Depends(get_wealthx_sync_service),
) -> StreamingResponse:
    if not sync_service:
        raise HTTPException(status_code=503, detail="WealthX Sync Service is not available")

    async def event_generator():
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        cancel_event = threading.Event()

        def sync_worker():
            try:
                for event in sync_service.stream_batch_sync(
                    password=payload.password,
                    force_rescan=payload.force_rescan,
                    portfolio_id=payload.portfolio_id,
                    session_id=session_id,
                ):
                    if cancel_event.is_set():
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, event)
                if not cancel_event.is_set():
                    loop.call_soon_threadsafe(queue.put_nowait, None)
            except Exception as e:
                logger.exception("WealthX batch sync worker failed: %s", e)
                if not cancel_event.is_set():
                    loop.call_soon_threadsafe(
                        queue.put_nowait,
                        {"event": "error", "data": {"detail": "เกิดข้อผิดพลาดภายในระบบระหว่างซิงก์ WealthX"}},
                    )
                    loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=sync_worker, daemon=True).start()

        try:
            while True:
                if await request.is_disconnected():
                    cancel_event.set()
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=3.0)
                    if item is None:
                        break
                    evt_name = item.get("event", "message")
                    data_str = json.dumps(item.get("data", {}), ensure_ascii=False)
                    yield f"event: {evt_name}\ndata: {data_str}\n\n"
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


@router.post("/scan/email", response_model=WealthXScanResponseDTO)
def scan_email_attachment_endpoint(
    payload: WealthXScanEmailRequestDTO,
    session_id: str = Depends(get_session_id),
    sync_service: Any = Depends(get_wealthx_sync_service),
) -> WealthXScanResponseDTO:
    if not sync_service:
        raise HTTPException(status_code=503, detail="WealthX Sync Service is not available")
    with _map_wealthx_exceptions():
        scan_id, items = sync_service.parse_and_stage_email(
            message_id=payload.message_id,
            attachment_id=payload.attachment_id,
            password=payload.password,
            session_id=session_id,
        )
        dto_items = [_item_to_dto(it) for it in items]
        return WealthXScanResponseDTO(
            scan_id=scan_id,
            item_count=len(dto_items),
            items=dto_items,
        )


_MAX_PDF_BYTES = 20 * 1024 * 1024


@router.post("/scan/upload", response_model=WealthXScanResponseDTO)
async def scan_upload_pdf_endpoint(
    pdf_file: UploadFile = File(...),
    password: Optional[str] = Form(None),
    session_id: str = Depends(get_session_id),
    sync_service: Any = Depends(get_wealthx_sync_service),
) -> WealthXScanResponseDTO:
    if not sync_service:
        raise HTTPException(status_code=503, detail="WealthX Sync Service is not available")

    filename = pdf_file.filename or ""
    if filename and Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="Only .pdf files are supported")

    content = await pdf_file.read(_MAX_PDF_BYTES + 1)
    if len(content) > _MAX_PDF_BYTES:
        raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail="PDF file exceeds 20 MB limit")
    with _map_wealthx_exceptions():
        scan_id, items = await run_in_threadpool(
            sync_service.parse_and_stage_upload,
            pdf_bytes=content,
            password=password,
            session_id=session_id,
        )
        dto_items = [_item_to_dto(it) for it in items]
        return WealthXScanResponseDTO(
            scan_id=scan_id,
            item_count=len(dto_items),
            items=dto_items,
        )


@router.get("/staged/{scan_id}", response_model=WealthXScanResponseDTO)
def get_staged_endpoint(
    scan_id: str,
    session_id: str = Depends(get_session_id),
    sync_service: Any = Depends(get_wealthx_sync_service),
) -> WealthXScanResponseDTO:
    if not sync_service:
        raise HTTPException(status_code=503, detail="WealthX Sync Service is not available")
    with _map_wealthx_exceptions():
        items = sync_service.get_staged(scan_id=scan_id, session_id=session_id)
        dto_items = [_item_to_dto(it) for it in items]
        return WealthXScanResponseDTO(
            scan_id=scan_id,
            item_count=len(dto_items),
            items=dto_items,
        )


@router.post("/commit/{scan_id}", response_model=WealthXCommitResponseDTO)
def commit_staged_endpoint(
    scan_id: str,
    payload: WealthXCommitRequestDTO,
    session_id: str = Depends(get_session_id),
    sync_service: Any = Depends(get_wealthx_sync_service),
) -> WealthXCommitResponseDTO:
    if not sync_service:
        raise HTTPException(status_code=503, detail="WealthX Sync Service is not available")
    with _map_wealthx_exceptions():
        items = sync_service.get_staged(scan_id=scan_id, session_id=session_id)
        if payload.selected_item_ids is not None:
            selected_set = set(payload.selected_item_ids)
            items = [item for item in items if item.item_id in selected_set]
        state = sync_service.commit_staged(
            scan_id=scan_id,
            session_id=session_id,
            portfolio_id=payload.portfolio_id,
            selected_item_ids=payload.selected_item_ids,
        )
        return WealthXCommitResponseDTO(
            ok=True,
            imported_count=len(items),
            state=ActualPortfolioStateDTO.model_validate(state.model_dump(exclude_none=True)),
        )


@router.post("/pdf")
def get_wealthx_pdf_endpoint(
    payload: WealthXPdfRequestDTO,
    sync_service: Any = Depends(get_wealthx_sync_service),
) -> Response:
    if not sync_service:
        raise HTTPException(status_code=503, detail="WealthX Sync Service is not available")
    with _map_wealthx_exceptions():
        safe_msg_id = validate_email_identifier(payload.message_id, "message_id")
        safe_att_id = validate_email_identifier(payload.attachment_id, "attachment_id")
        pdf_bytes, filename = sync_service.get_email_pdf(
            message_id=safe_msg_id,
            attachment_id=safe_att_id,
            password=payload.password,
            decrypt=payload.decrypt,
        )
        safe_filename = sanitize_content_disposition_filename(filename, fallback="wealthx_confirmation.pdf")
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'inline; filename="{safe_filename}"',
                "Content-Type": "application/pdf",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "SAMEORIGIN",
                "Content-Security-Policy": "frame-ancestors 'self' http://localhost:5173 http://localhost:8000 http://127.0.0.1:5173 http://127.0.0.1:8000",
            },
        )


@router.post("/pdf-text", response_model=WealthXPdfTextResponseDTO)
def get_wealthx_pdf_text_endpoint(
    payload: WealthXPdfTextRequestDTO,
    sync_service: Any = Depends(get_wealthx_sync_service),
) -> WealthXPdfTextResponseDTO:
    if not sync_service:
        raise HTTPException(status_code=503, detail="WealthX Sync Service is not available")
    with _map_wealthx_exceptions():
        safe_msg_id = validate_email_identifier(payload.message_id, "message_id")
        safe_att_id = validate_email_identifier(payload.attachment_id, "attachment_id")
        data = sync_service.get_email_pdf_text(
            message_id=safe_msg_id,
            attachment_id=safe_att_id,
            password=payload.password,
        )
        return WealthXPdfTextResponseDTO(
            message_id=data["message_id"],
            attachment_id=data["attachment_id"],
            filename=data["filename"],
            page_count=data["page_count"],
            pages=[
                WealthXPdfTextPageDTO(page_number=p["page_number"], text=p["text"])
                for p in data.get("pages", [])
            ],
        )
