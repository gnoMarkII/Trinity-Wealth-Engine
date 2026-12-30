"""FastAPI Controller — entrypoint สำหรับ Web UI (Phase 1)

รัน: uvicorn api.main:app --reload
ต้องตั้งค่าใน .env ก่อน: WEBUI_PASSWORD, SESSION_SECRET_KEY (ห้าม auto-generate — ดู api/auth.py)
"""
from contextlib import asynccontextmanager, closing
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

load_dotenv()

from core.logger import setup_logging

setup_logging()

from api import auth, jobs, notebooklm_worker
from api.db import get_connection, init_schema
from api.routers.agents_router import router as agents_router
from api.routers.arena_router import router as arena_router
from api.routers.debug_router import router as debug_router
from api.routers.kanban_router import router as kanban_router
from api.routers.notebooklm_router import router as notebooklm_router
import tools.telemetry.failure_ledger  # noqa: F401 — wire validator telemetry probe recorder
from api.routers.health_router import router as health_router
from api.routers.portfolio import router as portfolio_router
from api.routers.pvd_sync import router as pvd_sync_router
from api.routers.dime_sync import router as dime_sync_router
from api.routers.wealthx_sync import router as wealthx_sync_router
from api.routers.scb_sync import router as scb_sync_router
from api.routers.arr_gold_sync import router as arr_gold_sync_router
from api.routers.equity import router as equity_router
from api.routers.equity.router_ohlcv import router as ohlcv_router
from api.routers.knowledge_writes import router as knowledge_writes_router
from api.routers.routes_terminal_v2 import router as terminal_v2_router
from api.routers.investor_essence import router as investor_essence_router
from api.routers.manager_chat_router import router as manager_chat_router
from api.routers.pm_review_router import router as pm_review_router
from api.routers.thesis_router import router as thesis_router
from api.routers.governance_router import router as governance_router
from api.routers.resilience_router import router as resilience_router
from api.routers.roundtable_router import router as roundtable_router
from api.routers.net_worth_router import router as net_worth_router
from api.routers.screener_router import router as screener_router

WEB_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI):
    from api import config
    from api.data_health import recording_data_health

    app.state.data_health = None
    if not config.enable_background_workers():
        async with _running(app):
            yield
        return
    with recording_data_health() as app.state.data_health:
        async with _running(app):
            yield


@asynccontextmanager
async def _running(app: FastAPI):
    from api import config
    if not config.get_webui_password():
        raise RuntimeError("WEBUI_PASSWORD must be set in environment variables.")

    session_secret = config.get_session_secret()
    if not session_secret or len(session_secret) < 32:
        raise RuntimeError("SESSION_SECRET_KEY must be set and at least 32 characters long for security.")

    with closing(get_connection()) as conn:
        init_schema(conn)

    workers_enabled = config.enable_background_workers()
    job_workers_enabled = config.enable_job_workers()
    schedulers_enabled = config.schedulers_enabled()

    # คิวหลักกับคิว notebooklm แชร์ WEBUI_STATE_DB_PATH เดียวกัน (kanban_cards ต้องเห็นข้อมูล
    # เดียวกันเสมอ — move_kanban_card ที่ถูกเรียกจาก _run_job ของแต่ละคิวต้องแก้แถวการ์ดจริง
    # ไฟล์เดียวกัน) แยกกันด้วย `flows` allowlist แทน เพื่อกัน reenqueue_pending()/worker loop
    # ของคิวหนึ่งไปกวาดงานอีก flow เข้าคิวตัวเอง (list_jobs_by_status ไม่ filter ตาม flow เอง)
    app.state.job_queue = jobs.JobQueue(
        run_fn=jobs.default_run_fn,
        flows={"manager", "news_youtube", "news_funnel", "equity_refresh"},
    )

    app.state.notebooklm_job_queue = jobs.JobQueue(
        run_fn=notebooklm_worker.notebooklm_run_fn,
        flows={"notebooklm", "macro_notebooklm", "equity_notebooklm", "pvd_notebooklm"},
    )
    from api.dependencies import set_global_app_job_queue
    set_global_app_job_queue(app.state.job_queue)

    # Queue objects remain available to request dependencies for compatibility,
    # but no background task or scheduler is started when explicitly disabled
    # (notably in tests and one-shot CLI deployments).
    if job_workers_enabled:
        if workers_enabled or schedulers_enabled:
            app.state.job_queue.reenqueue_pending()
        app.state.job_queue.start()
        if workers_enabled or schedulers_enabled:
            app.state.notebooklm_job_queue.reenqueue_pending()
        app.state.notebooklm_job_queue.start()

    from api.workers.earnings_call_outbox_worker import EarningsCallOutboxWorker
    from api.workers.investor_workflow_worker import InvestorWorkflowWorker
    from api.workers.notification_outbox_worker import NotificationOutboxWorker
    from api.workers.portfolio_snapshot_worker import PortfolioDailySnapshotWorker
    app.state.earnings_call_outbox_worker = None
    app.state.portfolio_snapshot_worker = None
    app.state.investor_workflow_worker = None
    app.state.notification_outbox_worker = None
    app.state.arena_worker = None
    if workers_enabled:
        from api.dependencies import (
            get_bucket_planning_service,
            get_claim_review_service,
            get_earnings_call_service,
            get_interview_service,
            get_investment_axis_service,
            get_investor_uow_factory,
            get_net_worth_service,
            get_portfolio_service,
            get_second_source_service,
            get_thesis_service,
            get_yearly_report_service,
        )

        app.state.earnings_call_outbox_worker = EarningsCallOutboxWorker(
            service=get_earnings_call_service()
        )
        app.state.earnings_call_outbox_worker.start()

        app.state.portfolio_snapshot_worker = PortfolioDailySnapshotWorker(
            service=get_portfolio_service(),
            rebuild_yearly_reports=get_yearly_report_service().rebuild_all_due,
            refresh_statements=get_thesis_service().refresh_statement_figures,
            record_gold_price=lambda: get_net_worth_service().record_gold_price(),
            compare_second_source=get_second_source_service().compare_all_due,
        )
        app.state.portfolio_snapshot_worker.start()

        app.state.investor_workflow_worker = InvestorWorkflowWorker(
            uow_factory=get_investor_uow_factory(),
            interview_service=get_interview_service(),
            claim_review_service=get_claim_review_service(),
            axis_service=get_investment_axis_service(),
            bucket_service=get_bucket_planning_service(),
        )
        app.state.investor_workflow_worker.start()

        app.state.notification_outbox_worker = NotificationOutboxWorker()
        app.state.notification_outbox_worker.start()

        if schedulers_enabled and config.arena_enabled():
            from api.dependencies import get_arena_service, make_arena_start_reminder
            from api.workers.arena_worker import ArenaWorker
            from tools.arena.adapters.run_process import ArenaProcess

            arena = ArenaProcess()
            app.state.arena_worker = ArenaWorker(
                is_playing=lambda: get_arena_service().is_playing(), run=arena.run, cancel=arena.close,
                remind=make_arena_start_reminder(),
            )
            app.state.arena_worker.start()

    yield
    if app.state.arena_worker is not None:
        await app.state.arena_worker.stop()
    if app.state.notification_outbox_worker is not None:
        await app.state.notification_outbox_worker.stop()
    if app.state.investor_workflow_worker is not None:
        await app.state.investor_workflow_worker.stop()
    if app.state.portfolio_snapshot_worker is not None:
        await app.state.portfolio_snapshot_worker.stop()
    if app.state.earnings_call_outbox_worker is not None:
        await app.state.earnings_call_outbox_worker.stop()
    await app.state.job_queue.stop()
    await app.state.notebooklm_job_queue.stop()


app = FastAPI(title="Invest Agents Web UI", lifespan=lifespan)


@app.middleware("http")
async def security_and_cache_headers(request, call_next):
    response = await call_next(request)
    # security headers พื้นฐาน — ไม่ใส่ CSP เพราะหน้า Macro ฝัง TradingView widget
    # (โหลด script จาก s3.tradingview.com) กับ YouTube embed ซึ่งต้อง allowlist ละเอียด
    # และพังเงียบง่ายถ้าตั้งพลาด (ดู docs ของ widget ก่อนถ้าจะเพิ่มภายหลัง)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    if request.url.path.startswith("/api/portfolio/scb/emails"):
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers["Content-Security-Policy"] = (
            "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data: https:; "
            "frame-ancestors 'self' http://localhost:5173 http://localhost:8000 http://127.0.0.1:5173 http://127.0.0.1:8000"
        )
    elif (
        request.url.path.startswith("/api/portfolio/dime/pdf")
        or request.url.path.startswith("/api/portfolio/wealthx/pdf")
    ):
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault(
            "Content-Security-Policy",
            "frame-ancestors 'self' http://localhost:5173 http://localhost:8000 http://127.0.0.1:5173 http://127.0.0.1:8000",
        )
    else:
        response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    # ไฟล์ใน /assets มี content hash ในชื่อ (vite) — cache ยาวได้แบบ immutable
    if request.url.path.startswith("/assets/"):
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    return response

app.include_router(auth.router)
app.include_router(portfolio_router)
app.include_router(pvd_sync_router)
app.include_router(dime_sync_router)
app.include_router(wealthx_sync_router)
app.include_router(scb_sync_router)
app.include_router(arr_gold_sync_router)
app.include_router(agents_router)
app.include_router(kanban_router)
app.include_router(debug_router)
app.include_router(notebooklm_router)
app.include_router(equity_router)
app.include_router(ohlcv_router)
app.include_router(health_router)
app.include_router(knowledge_writes_router)
app.include_router(terminal_v2_router)
app.include_router(investor_essence_router)
app.include_router(manager_chat_router, prefix="/api/manager", tags=["Manager Chat"])
app.include_router(pm_review_router)
app.include_router(thesis_router)
app.include_router(governance_router)
app.include_router(resilience_router)
app.include_router(roundtable_router)
app.include_router(screener_router)
app.include_router(net_worth_router)
app.include_router(arena_router)


@app.get("/health")
def health() -> dict:
    return {"ok": True}


# Serve Web UI production build (web/dist) ถ้ามี — dev ใช้ Vite proxy อยู่แล้วไม่ต้องมีก็ได้
# ต้องประกาศ "หลัง" router ทุกตัว เพื่อให้ /api/* และ /health จับก่อน catch-all นี้เสมอ
if WEB_DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="webui-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def webui_spa(full_path: str) -> FileResponse:
        """SPA fallback สำหรับ BrowserRouter — deep link เช่น /kanban ต้องได้ index.html
        ส่วนไฟล์จริงใน dist (favicon.svg, landing/*.png) ให้เสิร์ฟตรงตัว"""
        candidate = (WEB_DIST / full_path).resolve()
        # กัน path traversal — เสิร์ฟเฉพาะไฟล์ที่อยู่ใต้ dist จริงเท่านั้น
        if full_path and candidate.is_file() and candidate.is_relative_to(WEB_DIST):
            return FileResponse(candidate)
        # index.html ห้าม cache — ไม่งั้น deploy ใหม่แล้ว browser ยังชี้ asset hash เก่า
        return FileResponse(WEB_DIST / "index.html", headers={"Cache-Control": "no-cache"})
