"""Single-worker job queue — durable (Rev.5 ข้อ 3) + idempotent (software-design review ข้อ 6)
+ human-in-the-loop resume (LangGraph interrupt/Command(resume=...))

Design notes:
- `thread_id` เป็น per-job เสมอ ไม่ผูกกับ session cookie (Rev.5 ข้อ 2) — กัน AgentState
  (task_queue/replan_count/quant_raw ฯลฯ) จากงานหนึ่งรั่วไปงานอื่นที่ไม่เกี่ยวข้องกัน
- ไม่ถือ sqlite3.Connection เดียวข้ามเธรด — แต่ละหน่วยงานเปิด connection ของตัวเองสั้นๆ
  แล้วปิด (WAL mode รองรับหลาย connection พร้อมกันอยู่แล้ว ปลอดภัยกว่าแชร์ Connection object
  เดียวข้าม asyncio.to_thread)
- `flow` เลือกว่าจะรัน graph ไหน: "manager" (pipeline หลักเดิม ไม่แตะเลย) หรือ
  "news_youtube" (กราฟแยกใหม่ที่มี interrupt() รอ human approve ก่อนเจาะลึกข่าว/คลิป)
"""
import asyncio
import json
import sqlite3
import uuid
from typing import Any, Callable, Optional

from api.db.uow import DbUnitOfWork

# run_fn(job_id=..., thread_id=..., instruction=..., flow=..., scope=..., resume_value=...) -> None
RunFn = Callable[..., None]


class JobQueue:
    def __init__(self, run_fn: RunFn, db_path: Optional[str] = None, flows: Optional[set[str]] = None):
        """flows=None (default) = ประมวลผลทุก flow เหมือนเดิม — ใส่ค่าเมื่อ JobQueue ตัวนี้แชร์ DB
        เดียวกับคิวอื่น (เช่น notebooklm_job_queue แชร์กับคิวหลัก) เพื่อกัน reenqueue_pending()
        กวาดงาน flow อื่นเข้าคิวตัวเองโดยไม่ได้ตั้งใจ
        """
        self._run_fn = run_fn
        self._db_path = db_path
        self._flows = list(flows) if flows is not None else None
        self._queue: "asyncio.Queue[str]" = asyncio.Queue()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._worker_task: Optional[asyncio.Task] = None

    def start(self) -> None:
        if self._worker_task is None:
            self._loop = asyncio.get_running_loop()
            self._worker_task = asyncio.create_task(self._worker_loop())

    async def stop(self) -> None:
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None

    def dispatch(
        self,
        instruction: str,
        card_id: Optional[str],
        flow: str = "manager",
        scope: str = "both",
        *,
        require_approval: bool = False,
        approval_metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        """คืน job_id — ถ้ามีงานเดียวกัน (flow เดิม + card_id เดิม + instruction เดิม + scope เดิม)
        กำลัง queued/running/awaiting_approval อยู่แล้ว คืน job_id เดิมแทนการรันซ้ำ (กันลาก/กด dispatch ซ้ำเปลืองงบ LLM)
        เมื่อ require_approval=True งานจะหยุดรอที่ status='awaiting_approval' + คอลัมน์ approval จนกว่าผู้ใช้จะกดยอมรับ
        """
        idempotency_key = f"{flow}:{card_id or 'nocard'}:{instruction.strip()}:{scope}"
        with DbUnitOfWork(db_path=self._db_path) as uow:
            # Check BOTH exact key and suffixed rerun keys (`{base}:{job_id}`) for any in-flight job
            from api.db.repositories import job_repository as _job_dao
            active_existing = _job_dao.find_active_job_by_idempotency_base(uow.conn, idempotency_key)
            if active_existing is not None:
                return active_existing["job_id"]

            existing = uow.jobs.find_job_by_idempotency_key(idempotency_key)
            if existing is not None and existing["status"] in ("queued", "running", "awaiting_approval"):
                return existing["job_id"]

            job_id = str(uuid.uuid4())
            thread_id = str(uuid.uuid4())
            key = idempotency_key
            if existing is not None:
                # เคยมีงานเดิม (done/error) ใช้ key นี้แล้ว — เติม job_id กันชน UNIQUE constraint
                key = f"{idempotency_key}:{job_id}"

            initial_status = "awaiting_approval" if require_approval else "queued"
            target_column = "approval" if require_approval else "executing"
            uow.jobs.create_job(
                job_id,
                thread_id,
                card_id,
                key,
                instruction,
                status=initial_status,
                flow=flow,
                scope=scope,
            )
            if require_approval:
                meta = dict(approval_metadata or {})
                approval_payload = {
                    "type": "pre_run_approval",
                    "title": str(meta.get("title") or instruction.strip()),
                    "instruction": instruction,
                    "flow": flow,
                    "scope": scope,
                    **meta,
                }
                uow.jobs.set_job_awaiting_approval(
                    job_id,
                    json.dumps(approval_payload, ensure_ascii=False),
                )
            if card_id:
                uow.kanban.move_kanban_card(card_id, target_column, job_id)

        if not require_approval:
            self.enqueue(job_id)
        return job_id

    def dispatch_approval_with_card(
        self,
        *,
        source_key: str,
        title: str,
        instruction: str,
        flow: str,
        scope: str,
        approval_metadata: dict[str, Any],
    ) -> str:
        """Atomically upsert a stable prerequisite card and its approval job."""
        clean_source_key = (source_key or "").strip()
        clean_title = (title or "").strip()
        clean_instruction = (instruction or "").strip()
        if not clean_source_key or not clean_instruction:
            raise ValueError("source_key and instruction are required")

        identity_key = f"roundtable:{clean_source_key}"
        with DbUnitOfWork(db_path=self._db_path) as uow:
            card = uow.kanban.find_kanban_card_by_source_key(clean_source_key)
            if card is None:
                # Reuse a legacy card created before stable roundtable source keys
                # were introduced. Restrict the fallback to an exact manager card.
                legacy = next(
                    (
                        row for row in uow.kanban.list_kanban_cards()
                        if row.get("source_key") is None
                        and row.get("flow") == flow
                        and row.get("title") == clean_title
                        and (row.get("prompt") or "") == clean_instruction
                    ),
                    None,
                )
                card = legacy
            if card is None:
                proposed_card_id = str(uuid.uuid4())
                uow.kanban.create_kanban_card(
                    card_id=proposed_card_id,
                    title=clean_title,
                    column_name="backlog",
                    flow=flow,
                    prompt=clean_instruction,
                    source_key=clean_source_key,
                    scope=scope,
                )
                card = uow.kanban.find_kanban_card_by_source_key(clean_source_key)
                if card is None:
                    card = uow.kanban.get_kanban_card(proposed_card_id)
                if card is None:
                    raise RuntimeError("Roundtable prerequisite card could not be persisted")

            card_id = str(card["card_id"])
            active_jobs = uow.jobs.list_jobs_by_status(
                ["queued", "running", "awaiting_approval"], flows=[flow]
            )
            active_for_card = [
                job for job in active_jobs
                if job.get("card_id") == card_id and job.get("scope", "both") == scope
            ]
            if active_for_card:
                existing_job = active_for_card[0]
                if existing_job.get("status") != "awaiting_approval":
                    raise RuntimeError(
                        "Roundtable prerequisite already has an active job outside the approval state"
                    )
                try:
                    existing_payload = json.loads(existing_job.get("interrupt_payload") or "{}")
                except (TypeError, ValueError):
                    existing_payload = {}
                if existing_payload.get("type") != "pre_run_approval":
                    raise RuntimeError("Active roundtable prerequisite is missing approval metadata")
                uow.kanban.move_kanban_card(card_id, "approval", existing_job["job_id"])
                return str(existing_job["job_id"])

            existing_identity_job = uow.jobs.find_job_by_idempotency_key(identity_key)
            job_id = str(uuid.uuid4())
            idempotency_key = identity_key
            if existing_identity_job is not None:
                # Terminal jobs may be explicitly rerun; the suffix preserves
                # the unique index while subsequent active retries still reuse
                # the job by its stable card association above.
                idempotency_key = f"{identity_key}:{job_id}"

            thread_id = str(uuid.uuid4())
            uow.jobs.create_job(
                job_id,
                thread_id,
                card_id,
                idempotency_key,
                clean_instruction,
                status="awaiting_approval",
                flow=flow,
                scope=scope,
            )
            metadata = dict(approval_metadata or {})
            approval_payload = {
                **metadata,
                "type": "pre_run_approval",
                "title": clean_title or clean_instruction,
                "instruction": clean_instruction,
                "flow": flow,
                "scope": scope,
            }
            uow.jobs.set_job_awaiting_approval(
                job_id,
                json.dumps(approval_payload, ensure_ascii=False),
            )
            uow.kanban.move_kanban_card(card_id, "approval", job_id)

        return job_id

    def resume(self, job_id: str, resume_value: dict[str, Any]) -> None:
        """Deprecated: resume claims are owned by the application/API layer."""
        raise NotImplementedError("Use the JobApplicationService resume use case")

    def enqueue(self, job_id: str) -> None:
        """Queue a job whose durable state has already been updated."""
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._queue.put_nowait, job_id)
        else:
            try:
                self._queue.put_nowait(job_id)
            except Exception as exc:
                import logging
                logging.getLogger(__name__).warning("Failed to enqueue job %s into in-process queue: %s", job_id, exc)

    async def _worker_loop(self) -> None:
        while True:
            job_id = await self._queue.get()
            try:
                await self._run_job(job_id)
            except Exception as exc:
                # _run_job เองมี try/except ครอบ run_fn ไว้แล้ว (เขียน status='error' ให้เสมอ) —
                # เผื่อพังนอกเหนือจากนั้น (เช่น sqlite error ระหว่าง update status) ต้องไม่ให้
                # worker loop ตายเงียบทั้งกระบวนการ ไม่งั้นงานถัดไปในคิวจะไม่ถูกประมวลผลเลย
                import logging
                logging.getLogger(__name__).exception("Unexpected error processing job %s", job_id)
                try:
                    with DbUnitOfWork(db_path=self._db_path) as uow:
                        job = uow.jobs.get_job(job_id)
                        if job is not None and job["status"] in ("queued", "running"):
                            uow.jobs.update_job_status(
                                job_id, "error", error_message=f"Unexpected worker error: {exc}"
                            )
                            if job["card_id"]:
                                uow.kanban.move_kanban_card(job["card_id"], "backlog")
                except Exception:
                    logging.getLogger(__name__).exception(
                        "Failed fallback recovery for job %s", job_id
                    )

    async def _run_job(self, job_id: str) -> None:
        with DbUnitOfWork(db_path=self._db_path) as uow:
            job = uow.jobs.get_job(job_id)
            if job is None:
                return
            if job["status"] != "queued":
                return
            if not uow.jobs.cas_job_status(job_id, "queued", "running"):
                return

            if job["card_id"]:
                uow.kanban.move_kanban_card(job["card_id"], "executing", job_id)

            thread_id = job["thread_id"]
            instruction = job["instruction"]
            flow = job["flow"]
            scope = job["scope"]
            resume_value_raw = job["resume_value"]
            resume_value = json.loads(resume_value_raw) if resume_value_raw else None

        try:
            await asyncio.to_thread(
                self._run_fn,
                job_id=job_id,
                thread_id=thread_id,
                instruction=instruction,
                flow=flow,
                scope=scope,
                resume_value=resume_value,
            )
            with DbUnitOfWork(db_path=self._db_path) as uow:
                current = uow.jobs.get_job(job_id)
                if current is not None:
                    if resume_value is not None:
                        uow.jobs.clear_job_resume_value(job_id)

                    if current["status"] == "running":
                        uow.jobs.update_job_status(job_id, "done")
                        if current["card_id"]:
                            uow.kanban.move_kanban_card(current["card_id"], "done", job_id)
                    elif current["status"] in ("done", "done_with_warnings", "done_with_errors", "error"):
                        if current["card_id"]:
                            col = "done" if current["status"] in ("done", "done_with_warnings", "done_with_errors") else "backlog"
                            uow.kanban.move_kanban_card(current["card_id"], col, job_id)
                    elif current["status"] == "awaiting_approval":
                        if current["card_id"]:
                            uow.kanban.move_kanban_card(current["card_id"], "approval", job_id)
        except Exception as e:
            def _extract_msg(ex: BaseException) -> str:
                if isinstance(ex, BaseExceptionGroup) and ex.exceptions:
                    return _extract_msg(ex.exceptions[0])
                return str(ex) or ex.__class__.__name__
            
            error_message = _extract_msg(e)
            with DbUnitOfWork(db_path=self._db_path) as uow:
                uow.jobs.append_job_log(
                    job_id,
                    "system_error",
                    f"Job failed: {error_message}",
                    role="reply",
                    label="System Error",
                )
                uow.jobs.update_job_status(job_id, "error", error_message=error_message)
                current = uow.jobs.get_job(job_id)
                if current and current["card_id"]:
                    uow.kanban.move_kanban_card(current["card_id"], "backlog", job_id)

    def reenqueue_pending(self) -> None:
        """เรียกตอน FastAPI startup — งานที่ยัง `queued` (ไม่ทันเริ่มรันตอน process ตาย)
        ปลอดภัยที่จะ re-push เข้า queue ใหม่ ส่วนงานที่ค้างสถานะ `running` ตอน process
        ตายกลางคัน จะไม่พยายาม resume เพราะไม่รู้ว่า LangGraph รันไปถึงไหนแล้วจริง —
        mark เป็น error ให้ user เห็นและสั่งงานใหม่เอง (ดู Rev.5 ข้อ 3: ห้ามหายเงียบ)

        งานที่ `awaiting_approval` ไม่ต้องแตะ — checkpoint ถูกบันทึกไว้แล้วตอน interrupt()
        เกิดขึ้น (ต้องมี checkpointer เสมอ) ปลอดภัยที่จะรอ user approve ทีหลังได้แม้ restart
        """
        with DbUnitOfWork(db_path=self._db_path) as uow:
            for job in uow.jobs.list_jobs_by_status(["running"], flows=self._flows):
                uow.jobs.update_job_status(
                    job["job_id"], "error",
                    error_message="ถูกขัดจังหวะเพราะ server restart กลางคัน — กรุณาสั่งงานใหม่อีกครั้ง",
                )
                if job["card_id"]:
                    uow.kanban.move_kanban_card(job["card_id"], "backlog", job["job_id"])
            queued = uow.jobs.list_jobs_by_status(["queued"], flows=self._flows)
        for job in queued:
            self._queue.put_nowait(job["job_id"])


def _log_manager_messages(job_repo, job_id: str, event: dict) -> None:
    from langchain_core.messages import HumanMessage
    from core.utils import normalize_content

    for node_name, node_state in event.items():
        if not isinstance(node_state, dict) or "messages" not in node_state:
            continue
        messages = node_state.get("messages")
        if not messages:
            continue
        if not isinstance(messages, list):
            messages = [messages]
        # log ทุกข้อความใน list ไม่ใช่แค่ตัวสุดท้าย — เดิมอ่านแค่ messages[-1] ทำให้ node ที่คืน
        # หลายข้อความในครั้งเดียว (เช่น ingest_node ที่คืน 1 ข้อความต่อ 1 ไฟล์ที่ประมวลผล)
        # โชว์ใน terminal แค่บรรทัดสุดท้ายบรรทัดเดียว (เจอจริงจาก live test)
        for last in messages:
            content = normalize_content(getattr(last, "content", ""))
            if not content:
                continue
            # แยก instruction ที่ Manager ส่งต่อให้ worker (HumanMessage(name=..)) จากคำตอบของ
            # worker เอง (AIMessage) — ให้ terminal เห็นบทสนทนาจริงระหว่าง agent ไม่ใช่แค่
            # output สุดท้าย (ใช้ตรวจ prompting ที่ส่งไปด้วย)
            if isinstance(last, HumanMessage):
                sender = getattr(last, "name", None) or "manager"
                role = "instruction"
                label = f"{sender} → {node_name}"
            else:
                role = "reply"
                label = node_name
            job_repo.append_job_log(job_id, node_name, content, role=role, label=label)


def _append_manager_summary(job_repo, job_id: str, instruction: str, flow: str = "manager") -> None:
    if flow != "manager":
        return

    from agents.research_swarm_flow import generate_manager_summary

    # Private helper compatibility: older callers passed a raw sqlite
    # connection.  New worker code passes the typed connection-bound
    # repository from DbUnitOfWork.
    legacy_conn = job_repo if isinstance(job_repo, sqlite3.Connection) else None
    if legacy_conn is not None:
        from api.db.adapters import SqliteJobRepositoryAdapter

        job_repo = SqliteJobRepositoryAdapter(conn=legacy_conn)

    reply_logs = job_repo.get_job_reply_logs(job_id)
    if any(row["node_name"] == "manager_summary" for row in reply_logs):
        return

    excluded_nodes = {"supervisor", "manager_summary"}
    deliverables = [
        (row["node_name"] or "Specialist", row["content"] or "")
        for row in reply_logs
        if row["node_name"] not in excluded_nodes
        and not (row["node_name"] or "").startswith(("post_", "prepare_"))
    ]
    if not deliverables:
        deliverables = [
            (row["node_name"] or "Supervisor", row["content"] or "")
            for row in reply_logs
            if row["node_name"] == "supervisor"
        ]
    summary = generate_manager_summary(instruction, deliverables)
    if summary:
        job_repo.append_job_log(job_id, "manager_summary", summary, role="reply", label="Executive Research Summary")
        if legacy_conn is not None:
            legacy_conn.commit()


def default_run_fn(
    job_id: str,
    thread_id: str,
    instruction: str,
    flow: str = "manager",
    scope: str = "both",
    resume_value: Optional[dict[str, Any]] = None,
) -> None:
    """Compatibility entry point delegating graph execution to the agent driver."""
    from agents.job_runner import run_job_workflow
    from api.db.adapters import SqliteJobRepositoryAdapter
    from api.dependencies import get_single_stock_cap

    run_job_workflow(
        state=SqliteJobRepositoryAdapter(),
        job_id=job_id,
        thread_id=thread_id,
        instruction=instruction,
        flow=flow,
        scope=scope,
        resume_value=resume_value,
        stock_cap=get_single_stock_cap(),
    )
