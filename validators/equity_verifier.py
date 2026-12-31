"""Equity Narrative Verifier & Consistency Checker.

Architecture Layer: validators/
Dependencies: Standard Library + Pydantic. Complies with AST dependency rules.

Compares the text an AI wrote about a stock with the figures it was sent:
1. Minimum content check (analysis and summary non-empty and sufficient).
2. A DCF value must not be quoted when the system has none (or marks it as weak).
3. Cash or debt, cheap or expensive, named figures and buy advice must agree with the figures
   (see core/equity_analytics/narrative_check.py).
4. The language, a one-off gain, a peak, a second value or large insider sales left out, and a number of trades written as a number of people.
Issues in ``blocking_issues`` are contradictions: a text that still has one after the rewrite is hidden.
"""
from dataclasses import dataclass, field
import json
import logging
from typing import Any, Dict, List, Optional

from core.equity_analytics.narrative_check import find_mismatches, find_weak_points, uses_missing_dcf
from schemas.micro_quant_schemas import EquityNarrativeOutput

logger = logging.getLogger(__name__)

# Of the 176 texts kept in 2026 the whole ones had 1,750 characters or more; the others stopped after the first part, below 1,000
LEAST_CHARACTERS = 1200


@dataclass
class EquityVerificationResult:
    """Assessment of EquityNarrativeOutput quality and consistency."""
    issues: List[str] = field(default_factory=list)
    should_retry: bool = False
    retry_feedback: str = ""
    blocking_issues: List[str] = field(default_factory=list)

    @property
    def critical_ids(self) -> List[str]:
        return self.issues

    @property
    def retryable_ids(self) -> List[str]:
        return self.issues

    @property
    def soft_ids(self) -> List[str]:
        return []

    @classmethod
    def from_narrative(
        cls,
        narrative: EquityNarrativeOutput,
        quant_data: Optional[Dict[str, Any]] = None,
        sources: str = "",
    ) -> "EquityVerificationResult":
        """``quant_data`` is the flat object the AI is sent; ``sources`` is all the text it is sent."""
        issues: List[str] = []
        quant_data = quant_data or {}

        narrative_text = (getattr(narrative, "narrative_analysis", "") or "").strip()
        summary_text = (getattr(narrative, "base_case_summary", "") or "").strip()
        combined_text = f"{narrative_text}\n{summary_text}"

        # 1. Minimum content check
        if not narrative_text or len(narrative_text) < 20:
            issues.append("เนื้อหาการวิเคราะห์ (narrative_analysis) สั้นเกินไปหรือว่างเปล่า กรุณาวิเคราะห์ปัจจัยพื้นฐานให้ครอบคลุม")
        elif len(narrative_text) < LEAST_CHARACTERS:
            issues.append(
                "narrative_analysis ไม่ครบ ต้องมี 4-5 ย่อหน้าและครบทั้ง 5 ส่วน: คุณภาพกิจการ, มูลค่า, การซื้อขายของคนในและจังหวะราคา, "
                "คุณภาพข้อมูล, ปัจจัยหนุนและเงื่อนไขที่ทำให้สมมติฐานล้มเหลว ให้เขียนส่วนที่ขาดเพิ่ม"
            )
        if not summary_text or len(summary_text) < 10:
            issues.append("บทสรุปกรณีฐาน (base_case_summary) สั้นเกินไปหรือว่างเปล่า")

        # 2. A DCF value the system does not have, or does not trust
        blocking: List[str] = []
        dcf_gap = uses_missing_dcf(combined_text, quant_data)
        if dcf_gap == "missing":
            blocking.append(
                "ข้อความอ้างมูลค่าจาก DCF แต่ระบบคำนวณ DCF ไม่ได้ (กระแสเงินสดติดลบ หรือไม่มีค่า Beta) "
                "ให้บอกข้อจำกัดนี้แทน"
            )
        elif dcf_gap == "weak":
            issues.append("ข้อความอ้างมูลค่าจาก DCF ทั้งที่ระบบระบุว่าใช้ได้เพียงประกอบข้อมูล ให้บอกข้อจำกัดนี้ให้ชัดเจน")

        # 3. Claims that the figures contradict
        blocking.extend(find_mismatches(combined_text, quant_data, sources))
        issues.extend(find_weak_points(combined_text, quant_data))
        issues.extend(blocking)

        should_retry = len(issues) > 0
        retry_feedback = ""
        if should_retry:
            lines = [
                "[EQUITY VERIFICATION PROBE - RETRY REQUIRED]",
                "ระบบตรวจพบข้อบกพร่องในบทวิเคราะห์หุ้น กรุณาแก้ไขเฉพาะจุดต่อไปนี้ก่อนส่งคืน EquityNarrativeOutput:",
            ]
            for idx, issue in enumerate(issues, 1):
                lines.append(f"  {idx}. {issue}")
            retry_feedback = "\n".join(lines)

        return cls(
            issues=issues,
            should_retry=should_retry,
            retry_feedback=retry_feedback,
            blocking_issues=blocking,
        )


def _badness(quality: EquityVerificationResult) -> tuple[int, int]:
    return len(quality.blocking_issues), len(quality.issues)


def _as_json(narrative: EquityNarrativeOutput) -> str:
    return json.dumps(
        {"narrative_analysis": narrative.narrative_analysis, "base_case_summary": narrative.base_case_summary},
        ensure_ascii=False,
    )


def invoke_equity_with_verifier(
    model: Any,
    messages: list[dict],
    quant_data: Optional[Dict[str, Any]] = None,
    max_retries: int = 1,
    agent_name: str = "equity_synthesizer",
) -> tuple[EquityNarrativeOutput, EquityVerificationResult]:
    """Invoke LLM for EquityNarrativeOutput with verification probe and best-of retry."""
    from core.security import sanitize_messages_for_llm

    structured = model.with_structured_output(EquityNarrativeOutput)
    current_messages = list(sanitize_messages_for_llm(messages))

    sources = "\n".join(str(m.get("content") or "") for m in messages)

    narrative = structured.invoke(current_messages)
    quality = EquityVerificationResult.from_narrative(narrative, quant_data, sources)
    initial_issues = list(quality.issues)
    retries_left = max_retries

    while quality.should_retry and retries_left > 0:
        logger.warning(
            f"Equity verification probe triggered retry ({retries_left} retries left). Issues: {quality.issues}"
        )
        retry_msg = {
            "role": "human",
            "content": f"{quality.retry_feedback}\n\n[ฉบับที่ต้องแก้]\n{_as_json(narrative)}\n\nกรุณาสร้างและส่งคืนอ็อบเจกต์ EquityNarrativeOutput ฉบับแก้ไขให้ถูกต้องตามข้อจำกัดข้างต้น",
        }
        current_messages.append(sanitize_messages_for_llm([retry_msg])[0])
        try:
            new_narrative = structured.invoke(current_messages)
            new_quality = EquityVerificationResult.from_narrative(new_narrative, quant_data, sources)

            # Best-of selection: fewer contradictions first, then fewer issues
            if _badness(new_quality) < _badness(quality):
                narrative = new_narrative
                quality = new_quality
            else:
                logger.info("Equity best-of selection: retry result had equal or more issues, keeping previous candidate.")
                if not quality.should_retry:
                    break
        except Exception as e:
            logger.error(f"Error during equity narrative retry invocation: {e}")
            break
        finally:
            retries_left -= 1

    from validators.telemetry_hook import emit_probe_event

    if initial_issues:
        event_type = "probe_resolved" if not quality.should_retry else "probe_failed"
        resolved = not quality.should_retry
        issues = initial_issues
    else:
        event_type = "probe_clean_first_pass"
        resolved = True
        issues = []

    emit_probe_event(
        domain="equity",
        event_type=event_type,
        issues=issues,
        resolved=resolved,
        retries_count=max_retries - retries_left,
        context_meta={"agent": agent_name, "ticker": quant_data.get("ticker") if quant_data else None},
    )

    return narrative, quality
