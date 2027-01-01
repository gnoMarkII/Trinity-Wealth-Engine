"""Centralized Domain Exception to HTTP Exception Mapping."""
import math
from contextlib import contextmanager
from typing import Iterator
from fastapi import HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from filelock import Timeout
from pydantic import ValidationError

from core.logger import get_logger
from tools.portfolio.domain.errors import (
    PortfolioNotFoundError,
    HoldingNotFoundError,
    IncomeRecordNotFoundError,
    InsufficientCashError,
    InvalidTradeError,
    RecoveryConflictError,
)

logger = get_logger(__name__)


async def invalid_request_response(_request: Request, exc: RequestValidationError) -> JSONResponse:
    """FastAPI's own answer, except that NaN and Infinity are quoted: JSON cannot hold them as numbers."""
    errors = jsonable_encoder(exc.errors(), custom_encoder={float: lambda v: v if math.isfinite(v) else str(v)})
    return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, content={"detail": errors})


@contextmanager
def handle_domain_exceptions(timeout_detail: str = "Portfolio lock timeout") -> Iterator[None]:
    """Translate domain and infrastructure exceptions into structured HTTPExceptions."""
    try:
        yield
    except PortfolioNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except HoldingNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except IncomeRecordNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except InsufficientCashError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except InvalidTradeError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except RecoveryConflictError as exc:
        logger.error("Portfolio database recovery conflict: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database recovery conflict encountered while accessing portfolio state.",
        ) from exc
    except ValidationError as exc:
        logger.error("Internal DTO validation error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal data validation error while assembling response.",
        ) from exc
    except Timeout as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=timeout_detail) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
