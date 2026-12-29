"""The jobs that AI costs are added up by, named as people see them. Several slots can be one job."""
from __future__ import annotations

from core.model_registry import REGISTRY

OTHER = "other"
_ECONOMY, _EQUITY, _HERMES = "รายงานเศรษฐกิจ", "บทวิเคราะห์หุ้น", "คุยกับ Hermes"

LABELS = {
    "manager": "สรุปงานวิจัย",
    "archivist": "จัดการโน้ตความรู้",
    "macro_quant": _ECONOMY,
    "economist": _ECONOMY,
    "allocator": _ECONOMY,
    "equity_quant": _EQUITY,
    "equity_narrative": _EQUITY,
    "equity_synthesizer": _EQUITY,
    "portfolio_synthesizer": "คำแนะนำพอร์ต",
    "roundtable": "สภากูรู: บทสนทนา",
    "roundtable_tts": "สภากูรู: เสียงพูด",
    "arena": "ผู้แข่งในสนามแข่งหุ้น",
    "sandbox_default": _HERMES,
    "sandbox_reasoning": _HERMES,
    "extractor": "อ่านบทความและวิดีโอ",
    "news_triage": "คัดข่าว",
    "thai_title_translation": "แปลหัวข้อข่าว",
    "news_funnel": "สรุปข่าว",
    "news_digest": "สรุปข่าวรายวันและรายสัปดาห์",
    "earnings_call_summarizer": "สรุป Earnings Call",
    "promise_extractor": "ตรวจคำสัญญาผู้บริหาร",
    "company_summary": "บริษัทนี้ทำอะไร",
    "company_advantage": "ความเห็นเรื่องความได้เปรียบ",
    "investor_essence": "ตัวตนนักลงทุน",
    "bucket_assign": "จัดกลุ่มสินทรัพย์",
    "pvd_signals": "กองทุนสำรองเลี้ยงชีพ",
    OTHER: "อื่น ๆ",
}


def task_of_env(env_var: str) -> str:
    """The job of a model that is chosen by the name of its environment variable."""
    return next((slot for slot, about in REGISTRY.items() if about.env_var == env_var), OTHER)
