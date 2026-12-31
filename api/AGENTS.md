# Backend API & Workers Guidelines (`api/`)

This directory contains FastAPI routers, background saga workers, dependency injection providers, and database adapters.

---

## 1. 🌐 HTTP Status Code Contracts

- **200 OK:** Synchronous operations returning immediate resources.
- **202 Accepted:** Asynchronous background processing (e.g. analysis jobs, queued sagas). Returns `job_id`.
- **404 Not Found:** Resource or job ID not found.
- **422 Unprocessable Content:** Schema or domain validation failure.
- **503 Service Unavailable:** Circuit breaker open or required third-party/LLM service unavailable.

---

## 2. 🔄 Saga State Machine, Workers & Transactional Outbox

1. **Canonical Router & Schema Split:** All production HTTP endpoints live in `api/routers/` (protected by `Depends(require_session)` unless explicitly public like `/health` or `/api/auth/login`), and all request/response Pydantic DTOs live in `api/schemas/`.
2. **Background Workers (`api/workers/`):** Long-running asynchronous workers (`earnings_call_outbox_worker.py`, `investor_workflow_worker.py`, `portfolio_snapshot_worker.py`) plus job queues (`api/jobs.py`, `api/notebooklm_worker.py`) must invoke Application Services and UoW/Repository Ports, never `api.state_db` directly.
3. **Transactional Outbox:** Background jobs and state mutations must be recorded within the same SQLite transaction via `DbUnitOfWork` before notifying workers.
4. **Execution Lease & Optimistic CAS Fencing:** Workers must acquire `owns_execution` lease tokens or atomic CAS claims (`claim_for_execution`) before executing irreversible external calls (LLM, Vault, NotebookLM) to prevent split-brain processing.
5. **No Direct DAOs or Filesystem I/O in Routers:** Routers in `api/routers/` must consume application services via `api/dependencies.py`, never raw filesystem or database connections directly. `api/dependencies.py` is the only entrance to the wiring: its larger parts live in `api/composition/`, are never imported from anywhere else, and ask for other services through `entrance.wiring()` when they run.
6. **Idempotency:** Mutations should support deterministic idempotency keys / content hashes to ensure safe retries from client apps.
