"""Centralized LLM model configuration registry — single source of truth สำหรับทุก
env var ที่เลือก model ทั้งใน agents/ (orchestration) และ tools/ (extraction/generation)

ใช้ get_model_name() ได้เฉพาะ slot ที่เรียก get_llm() ตรงๆ (agent layer ทั้งหมด + extractor)
ห้ามใช้กับ slot ที่ผ่าน invoke_structured_llm (news_triage,
thai_title_translation) เพราะ invoke_structured_llm รับ model_env เป็น "ชื่อ env var"
ไม่ใช่ "ชื่อ model ที่ resolve แล้ว" — ให้ดึง REGISTRY[key].env_var / REGISTRY[key].default
ไปส่งตรงๆ แทนสำหรับ 2 slot นั้น
"""
from dataclasses import dataclass
import os


@dataclass(frozen=True)
class ModelSlot:
    env_var: str
    default: str
    purpose: str
    layer: str  # "agent" | "tool"


REGISTRY: dict[str, ModelSlot] = {
    # --- Agent Layer ---
    "manager":       ModelSlot("MANAGER_MODEL",             "gemini-3.1-flash-lite", "Manager Agent — routing and orchestration", "agent"),
    "archivist":     ModelSlot("ARCHIVIST_MODEL",             "gemini-3.1-flash-lite", "PKM management agent", "agent"),
    "macro_quant":   ModelSlot("MACRO_QUANT_MODEL",           "gemini-3.1-flash-lite", "Quant Macro Matrix agent", "agent"),
    "economist":     ModelSlot("MACRO_ECONOMIST_MODEL",       "gemini-3.1-flash-lite", "Macroeconomic narrative synthesis agent", "agent"),
    "allocator":     ModelSlot("STRATEGIC_ALLOCATOR_MODEL",   "gemini-3.1-flash-lite", "Strategic Allocator agent", "agent"),
    "equity_quant":       ModelSlot("EQUITY_QUANT_MODEL",       "gemini-3.1-flash-lite", "Equity Quant Signals agent (deterministic)", "agent"),
    "equity_narrative":   ModelSlot("EQUITY_NARRATIVE_MODEL",   "gemini-3.1-flash-lite", "Equity Sentiment/Narrative synthesis agent", "agent"),
    "equity_synthesizer": ModelSlot("EQUITY_SYNTHESIZER_MODEL", "gemini-3.1-flash-lite", "Equity final report synthesis agent", "agent"),
    "portfolio_synthesizer": ModelSlot("PORTFOLIO_SYNTHESIZER_MODEL", "gemini-3.1-flash-lite", "Portfolio Advisory Playbook synthesis agent", "agent"),
    "roundtable":            ModelSlot("ROUNDTABLE_MODEL",            "gemini-3.1-flash-lite", "Multi-persona Guru Roundtable debate & Hermes distillation", "agent"),
    "arena":                 ModelSlot("ARENA_MODEL",                 "gemini-3.5-flash-lite", "AI contestants of the simulated stock league", "agent"),
    "sandbox_default":       ModelSlot("SANDBOX_DEFAULT_MODEL",       "gemini-3.1-flash-lite", "Hermes Sandbox default advisor model", "agent"),
    "sandbox_reasoning":     ModelSlot("SANDBOX_REASONING_MODEL",     "gemini-3.1-pro-preview",        "Hermes Sandbox deep reasoning advisor model", "agent"),
    # --- Tool Layer ---
    "extractor":              ModelSlot("EXTRACTOR_MODEL",              "gemini-3.1-flash-lite", "Article/PDF/YouTube content extraction", "tool"),
    "news_triage":             ModelSlot("NEWS_FUNNEL_TRIAGE_MODEL",     "gemini-3.1-flash-lite", "News impact scoring (batch triage)", "tool"),
    "thai_title_translation":  ModelSlot("NEWS_FUNNEL_SYNTHESIS_MODEL",  "gemini-3.1-flash-lite", "Thai title translation for news", "tool"),
    "news_funnel":             ModelSlot("NEWS_FUNNEL_MODEL",            "gemini-3.1-flash-lite", "News Funnel structured synthesis default", "tool"),
    "earnings_call_summarizer": ModelSlot("EARNINGS_CALL_MODEL",          "gemini-3.1-flash-lite", "Earnings Call Transcript Summarizer", "tool"),
    "promise_extractor":        ModelSlot("PROMISE_EXTRACTOR_MODEL",       "gemini-3.1-flash-lite", "Promise Check earnings commitment extractor", "tool"),
    "company_summary":          ModelSlot("COMPANY_SUMMARY_MODEL",         "gemini-3.5-flash-lite", "Short Thai summary of what a company does", "tool"),
    "company_advantage":        ModelSlot("COMPANY_ADVANTAGE_MODEL",       "gemini-3.5-flash-lite", "Opinion on where a company's advantage comes from", "tool"),
    "investor_essence":         ModelSlot("INVESTOR_ESSENCE_MODEL",        "gemini-3.5-flash-lite",              "Investor Essence adaptive interview, axis, and bucket synthesis", "tool"),
    "roundtable_tts":           ModelSlot("ROUNDTABLE_TTS_MODEL",          "gemini-3.8-flash-lite-tts",  "Gemini TTS voice synthesis for Roundtable turns", "tool"),
    # --- Core / Resilience ---
    "fallback":                 ModelSlot("LLM_FALLBACK_MODEL",            "openai/gpt-oss-120b:free",      "Cross-provider fallback model for get_llm(use_fallback=True)", "core"),
}


def get_model_name(slot_key: str) -> str:
    """Resolve model name from env var with fallback to default."""
    slot = REGISTRY[slot_key]
    return os.getenv(slot.env_var, slot.default)


def get_registry_summary() -> list[dict]:
    """Return all slots with resolved values — สำหรับ /api/debug/models"""
    return [
        {
            "slot": key,
            "env_var": slot.env_var,
            "resolved_model": os.getenv(slot.env_var, slot.default),
            "default": slot.default,
            "is_overridden": os.getenv(slot.env_var) is not None,
            "purpose": slot.purpose,
            "layer": slot.layer,
        }
        for key, slot in REGISTRY.items()
    ]
