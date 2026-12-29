# Provider SDKs and langchain_core.language_models (which loads torch) are imported
# only when a model is built, so backend startup does not pay for them.
from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, Any, Optional

from core.ai_usage.tasks import OTHER, task_of_env
from core.logger import get_logger
from core.model_registry import REGISTRY, get_model_name

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel
    from langchain_core.runnables import RunnableWithFallbacks

log = get_logger(__name__)

# Cross-provider fallback — รุ่นที่ถูกเรียกเมื่อ primary fail ใน get_llm(use_fallback=True)
FALLBACK_MODEL = get_model_name("fallback")


def detect_provider(model_name: str) -> str:
    """Auto-detect provider จาก model name (override ได้ผ่าน LLM_PROVIDER env)

    Rules:
      - claude-*              → anthropic
      - gemini-* / models/gemini-*  → google
      - มี '/' ใน name         → openrouter
      - default               → google
    """
    override = os.getenv("LLM_PROVIDER")
    if override:
        return override
    name = model_name.lower()
    if name.startswith("claude"):
        return "anthropic"
    if name.startswith(("gemini", "models/gemini")):
        return "google"
    if "/" in model_name:
        return "openrouter"
    return "google"


def _build_primary(provider: str, model_name: str, temperature: float, max_output_tokens: Optional[int] = None, task: str = OTHER) -> BaseChatModel:
    model_name = model_name.strip()
    from core.ai_usage.model_calls import NoteModelUse
    from core.data_health.model_calls import NoteModelHealth

    callbacks = [NoteModelHealth(model_name), NoteModelUse(model_name, task)]
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model_name, temperature=temperature, max_output_tokens=max_output_tokens, api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"), callbacks=callbacks)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model_name, temperature=temperature, max_tokens=max_output_tokens, callbacks=callbacks)
    if provider == "openrouter":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
            model=model_name,
            temperature=temperature,
            max_tokens=max_output_tokens,
            callbacks=callbacks,
        )
    raise ValueError(f"Unknown provider '{provider}'. Choose 'anthropic', 'google', or 'openrouter'.")


def get_llm(
    provider: str,
    model_name: str,
    temperature: float = 0.0,
    use_fallback: bool = False,
    max_output_tokens: Optional[int] = None,
    task: str = OTHER,
) -> BaseChatModel | RunnableWithFallbacks:
    """สร้าง LLM instance ตาม provider — เลือก wrap ด้วย cross-provider fallback ได้

    Args:
        provider: "google", "anthropic" หรือ "openrouter"
        model_name: ชื่อ model เช่น "gemini-3.1-flash-lite", "claude-sonnet-4-6",
                    "openai/gpt-oss-120b:free"
        temperature: ระดับความสร้างสรรค์ (0.0 = deterministic)
        use_fallback: True = wrap primary ด้วย FALLBACK_MODEL (ข้าม provider ได้)
                      ใช้กับ .invoke()/.stream() ตรงๆ
                      สำหรับ with_structured_output ให้สร้าง fallback chain เองภายนอก
        max_output_tokens: จำนวน token สูงสุดในการตอบกลับ (ใช้สำหรับควบคุม token length / ป้องกัน JSON truncate)
        task: งานที่ใช้รวมค่า AI เป็น key ใน core.ai_usage.tasks.LABELS
    """
    primary = _build_primary(provider, model_name, temperature, max_output_tokens=max_output_tokens, task=task)

    if use_fallback and model_name != FALLBACK_MODEL:
        fallback_provider = detect_provider(FALLBACK_MODEL)
        fallback = _build_primary(fallback_provider, FALLBACK_MODEL, temperature, max_output_tokens=max_output_tokens, task=task)
        return primary.with_fallbacks([fallback])

    return primary


def get_chat_model(
    env_var_or_model: str,
    default: Optional[str] = None,
    temperature: float = 0.0,
    max_output_tokens: Optional[int] = None,
) -> BaseChatModel:
    """Helper สำหรับสร้าง BaseChatModel จากชื่อ env var หรือ model name ตรงๆ"""
    resolved_default = default or REGISTRY["extractor"].default
    model_name = os.getenv(
        env_var_or_model,
        env_var_or_model if ("/" in env_var_or_model or "gemini" in env_var_or_model or "claude" in env_var_or_model) else resolved_default,
    )
    provider = detect_provider(model_name)
    return get_llm(
        provider=provider, model_name=model_name, temperature=temperature, max_output_tokens=max_output_tokens,
        task=task_of_env(env_var_or_model),
    )


def invoke_structured_llm(
    schema: Any,
    model_env: str,
    prompt_lines: list[str],
    purpose: Optional[str] = None,
    max_output_tokens: Optional[int] = None,
    default_model: Optional[str] = None,
    provider: Optional[str] = None,
    task: Optional[str] = None,
    **kwargs: Any,
) -> Any:
    """Helper สำหรับสร้างและเรียกใช้ structured LLM ด้วย schema ที่กำหนด

    Args:
        schema: Pydantic schema class
        model_env: ชื่อ Environment variable สำหรับดึงชื่อ model
        prompt_lines: รายการบรรทัดของ Prompt ที่จะส่งให้ LLM
        purpose: คำอธิบายจุดประสงค์ของ call เพื่อใช้ใน log
        max_output_tokens: จำนวน token สูงสุดในการตอบกลับ
        default_model: ค่าเริ่มต้นของ model หากไม่ได้ตั้งใน env var
        provider: "google", "anthropic", "openrouter" หรือ None เพื่อ auto-detect จากชื่อ model
        task: งานที่ใช้รวมค่า AI (ค่าเริ่มต้นคือ slot ของ model_env)
    """
    resolved_default = default_model or REGISTRY["extractor"].default
    model_name = os.getenv(model_env, resolved_default)
    resolved_provider = provider or detect_provider(model_name)
    call_purpose = purpose or getattr(schema, "__name__", str(schema))
    log.info("LLM Call | purpose=%s | provider=%s | model=%s | max_tokens=%s", call_purpose, resolved_provider, model_name, max_output_tokens)
    llm = get_llm(
        provider=resolved_provider, model_name=model_name, max_output_tokens=max_output_tokens,
        task=task or task_of_env(model_env),
    )
    structured_llm = llm.with_structured_output(schema)
    from core.security import redact_for_egress
    safe_prompt, _ = redact_for_egress("\n".join(prompt_lines))
    return structured_llm.invoke(safe_prompt)


def _fetch_google_models() -> list[str]:
    try:
        import google.genai as genai

        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        client = genai.Client(api_key=api_key)
        return [
            m.name
            for m in client.models.list()
            if "gemini" in m.name.lower()
        ]
    except Exception as e:
        log.warning("Google models fetch failed: %s", e)
        return []


def _fetch_anthropic_models() -> list[str]:
    try:
        import anthropic

        client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        return [m.id for m in client.models.list().data]
    except Exception as e:
        log.warning("Anthropic models fetch failed: %s", e)
        return []


def _fetch_openrouter_models() -> list[str]:
    try:
        import httpx
        api_key = os.getenv("OPENROUTER_API_KEY")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        resp = httpx.get("https://openrouter.ai/api/v1/models", headers=headers, timeout=10)
        resp.raise_for_status()
        return [m["id"] for m in resp.json().get("data", [])]
    except Exception as e:
        log.warning("OpenRouter models fetch failed: %s", e)
        return []


def list_available_models(provider: str | None = None) -> list[str] | dict[str, list[str]]:
    """ดึงรายชื่อโมเดลจาก Server ของ Provider โดยตรง (Dynamic Fetch)

    Args:
        provider: "google", "anthropic", "openrouter" หรือ None เพื่อดึงทั้งหมด

    Returns:
        list[str] ถ้าระบุ provider / dict[str, list[str]] ถ้าไม่ระบุ
    """
    if provider == "google":
        return _fetch_google_models()
    if provider == "anthropic":
        return _fetch_anthropic_models()
    if provider == "openrouter":
        return _fetch_openrouter_models()
    if provider is None:
        return {
            "google": _fetch_google_models(),
            "anthropic": _fetch_anthropic_models(),
            "openrouter": _fetch_openrouter_models(),
        }
    raise ValueError(f"Unknown provider '{provider}'. Choose 'google', 'anthropic', 'openrouter', or None.")


import threading

# Cache for preflight probe (model -> (timestamp, is_ready, message))
_PREFLIGHT_CACHE: dict[str, tuple[float, bool, str]] = {}
_PREFLIGHT_LOCK = threading.Lock()
_PREFLIGHT_CACHE_TTL = 45.0  # 45 seconds cache


def classify_llm_exception(exc: Exception) -> tuple[str, str]:
    """แยกประเภทข้อผิดพลาดของ LLM เป็น Typed Error Taxonomy

    Codes:
    - LLM_MISSING_KEY
    - LLM_CONNECT_REFUSED
    - LLM_TIMEOUT
    - LLM_AUTH_FAILED
    - LLM_RATE_LIMITED
    - LLM_MODEL_NOT_FOUND
    - LLM_UNAVAILABLE
    """
    err_str = str(exc).lower()
    err_type = type(exc).__name__.lower()

    if "api key" in err_str or "apikey" in err_str or "api_key" in err_str:
        if "missing" in err_str or "not set" in err_str:
            return "LLM_MISSING_KEY", "LLM API key is missing"
        return "LLM_AUTH_FAILED", "Authentication failed: invalid or unauthorized API key"

    if "10061" in err_str or "connection refused" in err_str or "connecterror" in err_type or "failed to connect" in err_str:
        return "LLM_CONNECT_REFUSED", "LLM host connection refused (WinError 10061 / ConnectError)"

    if "timeout" in err_str or "timed out" in err_str or "timeouterror" in err_type:
        return "LLM_TIMEOUT", "LLM request timed out"

    if "rate limit" in err_str or "ratelimit" in err_str or "429" in err_str or "quota" in err_str:
        return "LLM_RATE_LIMITED", "LLM rate limit or quota exceeded"

    if "404" in err_str or "not found" in err_str or "unknown model" in err_str or "model not found" in err_str:
        return "LLM_MODEL_NOT_FOUND", "Specified LLM model was not found"

    if "auth" in err_str or "401" in err_str or "403" in err_str:
        return "LLM_AUTH_FAILED", "LLM authentication or permission denied"

    return "LLM_UNAVAILABLE", f"LLM execution error: {type(exc).__name__}"


def check_llm_preflight(model_name: Optional[str] = None) -> tuple[bool, str]:
    """ตรวจสอบความพร้อมของการเชื่อมต่อ LLM endpoint ก่อนเริ่ม dispatch งาน พร้อม TTL cache 45s
    
    Log endpoint alias และ connection class โดยไม่เปิดเผย Secret API Key
    """
    now = time.time()
    target_model = model_name or get_model_name("equity_synthesizer")

    with _PREFLIGHT_LOCK:
        if target_model in _PREFLIGHT_CACHE:
            ts, cached_ready, cached_msg = _PREFLIGHT_CACHE[target_model]
            if now - ts < _PREFLIGHT_CACHE_TTL:
                return cached_ready, cached_msg

    provider = detect_provider(target_model)

    if provider == "google":
        key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not key:
            log.warning("LLM Preflight Failed | provider=%s model=%s reason=missing_api_key", provider, target_model)
            res = (False, "Google Gemini API key is missing (set GOOGLE_API_KEY or GEMINI_API_KEY)")
        else:
            log.info("LLM Preflight Ready | provider=%s model=%s endpoint_class=GoogleGenerativeAI", provider, target_model)
            res = (True, f"Google Gemini endpoint ready (model: {target_model})")
    elif provider == "anthropic":
        key = os.getenv("ANTHROPIC_API_KEY")
        if not key:
            log.warning("LLM Preflight Failed | provider=%s model=%s reason=missing_api_key", provider, target_model)
            res = (False, "Anthropic API key is missing (set ANTHROPIC_API_KEY)")
        else:
            log.info("LLM Preflight Ready | provider=%s model=%s endpoint_class=AnthropicMessages", provider, target_model)
            res = (True, f"Anthropic endpoint ready (model: {target_model})")
    elif provider == "openrouter":
        key = os.getenv("OPENROUTER_API_KEY")
        if not key:
            log.warning("LLM Preflight Failed | provider=%s model=%s reason=missing_api_key", provider, target_model)
            res = (False, "OpenRouter API key is missing (set OPENROUTER_API_KEY)")
        else:
            log.info("LLM Preflight Ready | provider=%s model=%s endpoint_class=OpenRouterOpenAICompat", provider, target_model)
            res = (True, f"OpenRouter endpoint ready (model: {target_model})")
    else:
        res = (True, f"Provider {provider} ready")

    with _PREFLIGHT_LOCK:
        _PREFLIGHT_CACHE[target_model] = (now, res[0], res[1])
    return res

