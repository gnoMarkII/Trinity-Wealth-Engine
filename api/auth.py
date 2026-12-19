"""Auth แบบเบา — กันคนนอก ไม่กันเจ้าของ (ดู Rev.3/4/5)

รหัสผ่านเดียวจาก .env, session cookie เซ็นด้วย itsdangerous, อายุยาว 30 วัน
ไม่มีระบบ user/role เพราะเป็นเครื่องมือส่วนตัวคนเดียว
"""
import hmac
import logging
import time
import uuid
from collections import defaultdict, deque

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from core.security import AuthenticatedPrincipal
from api.schemas.auth import LoginRequest

from api.config import (
    SESSION_COOKIE_NAME,
    SESSION_MAX_AGE_SECONDS,
    get_cookie_secure,
    get_session_secret,
    get_webui_password,
    is_local_auth_bypass_enabled,
)

_log = logging.getLogger(__name__)

# Dev-only login bypass: only for a request made directly from this machine. Any proxy/tunnel header
# means the request may come from elsewhere, so it must log in normally.
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_PROXY_HEADERS = ("x-forwarded-for", "x-forwarded-host", "x-real-ip", "forwarded", "cf-connecting-ip", "true-client-ip")
_LOCAL_DEV_SESSION_ID = "local_dev"
_bypass_warned = False


def _is_local_bypass_request(request: Request) -> bool:
    global _bypass_warned
    if not is_local_auth_bypass_enabled():
        return False
    host = request.client.host if request.client else ""
    if host not in _LOOPBACK_HOSTS or any(h in request.headers for h in _PROXY_HEADERS):
        return False
    if not _bypass_warned:
        _bypass_warned = True
        _log.warning("[AUTH BYPASS] | WEBUI_AUTH_BYPASS_LOCAL=1 | loopback requests skip login (dev only)")
    return True

_SESSION_SALT = "invest-agents-session"

# Rate limit ที่ login เท่านั้น (sliding window ต่อ IP, in-memory) — เครื่องมือส่วนตัว
# single-process จึงไม่ต้องพึ่ง redis; กัน brute force กรณี expose ผ่าน tunnel/internet
_LOGIN_WINDOW_SECONDS = 60.0
_LOGIN_MAX_ATTEMPTS_PER_WINDOW = 10
_MAX_TRACKED_IPS = 2048
_login_attempts: dict[str, deque[float]] = defaultdict(deque)


def _prune_stale_login_attempts(now: float) -> None:
    if len(_login_attempts) <= _MAX_TRACKED_IPS:
        return
    stale_keys = [
        ip for ip, dq in list(_login_attempts.items())
        if not dq or (now - dq[-1]) > _LOGIN_WINDOW_SECONDS
    ]
    for ip in stale_keys:
        _login_attempts.pop(ip, None)


def _check_login_rate_limit(client_ip: str) -> None:
    now = time.monotonic()
    _prune_stale_login_attempts(now)
    attempts = _login_attempts[client_ip]
    while attempts and now - attempts[0] > _LOGIN_WINDOW_SECONDS:
        attempts.popleft()
    if len(attempts) >= _LOGIN_MAX_ATTEMPTS_PER_WINDOW:
        raise HTTPException(status_code=429, detail="พยายาม login ถี่เกินไป — รอสักครู่แล้วลองใหม่")
    attempts.append(now)


router = APIRouter()


def _serializer() -> URLSafeTimedSerializer:
    secret = get_session_secret()
    if not secret:
        raise RuntimeError(
            "SESSION_SECRET_KEY ยังไม่ได้ตั้งค่าใน .env — ต้องกำหนดค่าคงที่ก่อนรัน Web UI "
            "(ห้าม auto-generate เพราะจะทำให้ session ทุกใบ invalid ทันทีที่ restart process)"
        )
    return URLSafeTimedSerializer(secret, salt=_SESSION_SALT)


def _set_session_cookie(response: Response) -> str:
    sid = uuid.uuid4().hex
    token = _serializer().dumps({"authenticated": True, "sid": sid})
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_MAX_AGE_SECONDS,
        httponly=True,
        samesite="lax",
        secure=get_cookie_secure(),
    )
    return sid


@router.post("/api/auth/login")
def login(payload: LoginRequest, request: Request, response: Response) -> dict:
    _check_login_rate_limit(request.client.host if request.client else "unknown")
    expected = get_webui_password()
    if not expected:
        raise HTTPException(status_code=500, detail="WEBUI_PASSWORD ยังไม่ได้ตั้งค่าใน .env")
    if not hmac.compare_digest(payload.password.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status_code=401, detail="รหัสผ่านไม่ถูกต้อง")
    _set_session_cookie(response)
    return {"ok": True}


@router.post("/api/auth/logout")
def logout(response: Response) -> dict:
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        httponly=True,
        samesite="lax",
        secure=get_cookie_secure(),
    )
    return {"ok": True}


@router.get("/api/auth/me")
def me(request: Request) -> dict:
    """ให้ frontend เช็คสถานะ login ได้โดยไม่ต้อง 401 กระพริบตอนโหลดหน้าแรก"""
    if _is_local_bypass_request(request):
        return {"authenticated": True}
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not token:
        return {"authenticated": False}
    try:
        _serializer().loads(token, max_age=SESSION_MAX_AGE_SECONDS)
    except (SignatureExpired, BadSignature):
        return {"authenticated": False}
    return {"authenticated": True}


def require_session(request: Request) -> AuthenticatedPrincipal:
    """FastAPI dependency — แปะไว้ที่ทุก route ใต้ /api/* ยกเว้น login/health"""
    if _is_local_bypass_request(request):
        subject = f"session:{_LOCAL_DEV_SESSION_ID}"
        return AuthenticatedPrincipal(
            subject_id=subject,
            session_id=_LOCAL_DEV_SESSION_ID,
            display_name=subject,
            role="PORTFOLIO_MANAGER_HERMES",
            is_authenticated=True,
        )
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not token:
        raise HTTPException(status_code=401, detail="ไม่พบ session — กรุณา login ก่อน")
    try:
        data = _serializer().loads(token, max_age=SESSION_MAX_AGE_SECONDS)
        sid = (data.get("sid") if isinstance(data, dict) else None) or "legacy_session"
        subject = f"session:{sid}"
        return AuthenticatedPrincipal(
            subject_id=subject,
            session_id=str(sid),
            display_name=subject,
            role="PORTFOLIO_MANAGER_HERMES",
            is_authenticated=True,
        )
    except SignatureExpired:
        raise HTTPException(status_code=401, detail="session หมดอายุ — กรุณา login ใหม่")
    except BadSignature:
        raise HTTPException(status_code=401, detail="session ไม่ถูกต้อง")


def get_authenticated_principal(principal: AuthenticatedPrincipal = Depends(require_session)) -> AuthenticatedPrincipal:
    """Dependency for routes requiring trusted identity context."""
    return principal


def get_session_id(principal: AuthenticatedPrincipal = Depends(require_session)) -> str:
    """Extract authenticated session ID for session-bound operations."""
    return principal.session_id
