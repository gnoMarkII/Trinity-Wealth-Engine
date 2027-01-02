"""FastAPI Aggregating Router for Equity Research."""
from fastapi import APIRouter

from api.routers.equity.router_valuation import router as valuation_router, get_equity_valuation_targets
from api.routers.equity.router_insider import router as insider_router, get_equity_insider_filings
from api.routers.equity.router_analyst import router as analyst_router, get_equity_analyst_context
from api.routers.equity.router_company_profile import router as company_profile_router, get_company_profile
from api.routers.equity.router_margin_cycle import router as margin_cycle_router, get_margin_cycle
from api.routers.equity.router_financials import router as financials_router, get_equity_financial_statements
from api.routers.equity.router_earnings_call import (
    router as earnings_call_router,
    summarize_earnings_call,
    get_earnings_call_run,
    retry_earnings_call_run,
    get_earnings_calls,
    get_promise_ledger,
    sync_promise_ledger,
    get_earnings_bridge,
)
from api.routers.equity.router_event_study import router as event_study_router, get_event_study_presets, execute_event_study
from api.routers.equity.router_position_review import router as position_review_router, get_position_review
from api.routers.equity.router_estimates import router as estimates_router

router = APIRouter()
router.include_router(valuation_router)
router.include_router(insider_router)
router.include_router(analyst_router)
router.include_router(company_profile_router)
router.include_router(margin_cycle_router)
router.include_router(financials_router)
router.include_router(earnings_call_router)
router.include_router(event_study_router)
router.include_router(position_review_router)
router.include_router(estimates_router)

__all__ = [
    "router",
    "get_position_review",
    "get_equity_valuation_targets",
    "get_equity_insider_filings",
    "get_equity_analyst_context",
    "get_company_profile",
    "get_margin_cycle",
    "get_equity_financial_statements",
    "summarize_earnings_call",
    "get_earnings_call_run",
    "retry_earnings_call_run",
    "get_earnings_calls",
    "get_promise_ledger",
    "sync_promise_ledger",
    "get_earnings_bridge",
    "get_event_study_presets",
    "execute_event_study",
]
