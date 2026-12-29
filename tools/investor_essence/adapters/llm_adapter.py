"""LLM driven adapter implementing generator ports for Investor Essence."""
from __future__ import annotations

import json
import logging
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from core.financial_parsers import extract_json_block
from core.llm_factory import detect_provider, get_llm
from core.model_registry import get_model_name
from core.prompt_harness import get_harness
from core.security import sanitize_messages_for_llm
from application.investor_essence.dto import (
    AllocationPlanRowProposal,
    AxisProposal,
    BucketPlanProposal,
    ClaimProposal,
    ContentOptionProposal,
    EssenceSummaryProposal,
    EvidenceSnapshot,
    NumericPolicyFieldProposal,
    PurposeBucketProposal,
    QuestionProposal,
    WeightedAllocationMappingProposal,
)
from application.investor_essence.errors import (
    ProviderUnavailableError,
    ValidationFailedError,
)
from application.investor_essence.ports import (
    AxisGeneratorPort,
    BucketGeneratorPort,
    EssenceGeneratorPort,
    InterviewGeneratorPort,
)

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

logger = logging.getLogger(__name__)

def _read_prompt(filename: str) -> str:
    return get_harness("investor_essence").get_skill_text(filename, strict=False)


def _extract_llm_text(content: Any) -> str:
    """Normalize LangChain/Gemini response content (str or list[dict]) into a single string."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                if item.strip():
                    parts.append(item)
            elif isinstance(item, dict):
                block_type = str(item.get("type") or "").strip().lower()
                if block_type in ("thinking", "thought"):
                    continue
                txt = item.get("text")
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt)
            else:
                txt = getattr(item, "text", None)
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt)
                elif item is not None:
                    s = str(item).strip()
                    if s:
                        parts.append(s)
        return "\n".join(parts).strip()
    return str(content)


def _clean_numeric_str(val: Any) -> str:
    """Strip whitespace and trailing percent signs from LLM numeric fields."""
    return str(val).replace("%", "").strip()


def _safe_json_loads(raw_content: Any) -> Dict[str, Any]:
    text = _extract_llm_text(raw_content)
    parsed = extract_json_block(text)
    if isinstance(parsed, dict):
        return parsed
    # Fallback to json.loads to trigger standard JSONDecodeError if unparseable
    loaded = json.loads(text)
    if isinstance(loaded, dict):
        return loaded
    raise json.JSONDecodeError("Expected JSON object from LLM response", text, 0)


class LlmInvestorEssenceAdapter(
    InterviewGeneratorPort,
    EssenceGeneratorPort,
    AxisGeneratorPort,
    BucketGeneratorPort,
):
    """LangChain-backed adapter invoking models for adaptive interview, summary, axis, and buckets."""

    def __init__(self, llm: Optional[BaseChatModel] = None) -> None:
        self._llm = llm

    def _get_active_llm(self, temperature: float = 0.2) -> BaseChatModel:
        if self._llm is not None:
            return self._llm
        model_name = get_model_name("investor_essence")
        provider = detect_provider(model_name)
        return get_llm(provider, model_name, temperature=temperature, task="investor_essence")

    def _invoke_and_parse(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                temp = 0.2 if attempt == 0 else 0.0
                llm = self._get_active_llm(temperature=temp)
                prompt_text = user_prompt
                if attempt > 0:
                    prompt_text += "\n\nคำเตือน: โปรดส่งผลลัพธ์เป็น JSON ล้วนๆ ที่ถูกต้องตามมาตรฐาน JSON (RFC 8259) เท่านั้น ห้ามใส่คอมเมนต์หรือ trailing comma และ escape double quotes ภายในข้อความอย่างถูกต้อง"
                messages = sanitize_messages_for_llm([
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=prompt_text),
                ])
                response = llm.invoke(messages)
                raw_content = response.content if hasattr(response, "content") else str(response)
                return _safe_json_loads(_extract_llm_text(raw_content))
            except json.JSONDecodeError as exc:
                last_exc = exc
                logger.warning("LLM output JSON decode error (attempt %d/3): %s", attempt + 1, exc)
                continue
            except Exception as exc:
                logger.error("LLM provider invocation failed: %s", exc)
                raise ProviderUnavailableError(f"LLM provider error: {exc}") from exc

        logger.error("LLM failed to output valid JSON after 3 attempts: %s", last_exc)
        raise ValidationFailedError(f"Model output could not be parsed as JSON: {last_exc}") from last_exc



    def generate_next_question(
        self, evidence: EvidenceSnapshot, prompt_version: str
    ) -> QuestionProposal:
        skill_prompt = _read_prompt("SKILL.md")
        stage_prompt = _read_prompt("INTERVIEW_NEXT.md")
        system = f"{skill_prompt}\n\n{stage_prompt}"

        context_data = {
            "session_id": evidence.session_id,
            "branch_id": evidence.branch_id,
            "revision": evidence.revision,
            "context_hash": evidence.context_hash,
            "qa_pairs": evidence.qa_pairs,
            "coverage_topics": evidence.coverage_topics,
            "prompt_version": prompt_version,
        }
        user = f"บริบทการสัมภาษณ์ปัจจุบัน:\n```json\n{json.dumps(context_data, ensure_ascii=False, indent=2)}\n```\n\nกรุณาสร้างคำถามข้อถัดไปพร้อม 4 ตัวเลือกตามข้อกำหนด"

        parsed = self._invoke_and_parse(system, user)
        raw_options = parsed.get("options", [])
        if len(raw_options) != 4:
            raise ValidationFailedError(f"Expected 4 options, got {len(raw_options)}")

        options = [
            ContentOptionProposal(key=opt["key"], text=opt["text"])
            for opt in raw_options
        ]
        return QuestionProposal(
            text=parsed["text"],
            options=options,
            coverage_topics=parsed.get("coverage_topics", []),
            evidence_type=parsed.get("evidence_type", "self_report"),
            is_clarification=False,
        )

    def generate_clarification(
        self, evidence: EvidenceSnapshot, unresolved_topic: str, prompt_version: str
    ) -> QuestionProposal:
        skill_prompt = _read_prompt("SKILL.md")
        stage_prompt = _read_prompt("ESSENCE_CLARIFICATION.md")
        system = f"{skill_prompt}\n\n{stage_prompt}"

        context_data = {
            "session_id": evidence.session_id,
            "unresolved_topic": unresolved_topic,
            "qa_pairs": evidence.qa_pairs,
            "prompt_version": prompt_version,
        }
        user = f"ประเด็นที่ยังไม่ชัดเจน: {unresolved_topic}\n\nบริบทก่อนหน้า:\n```json\n{json.dumps(context_data, ensure_ascii=False, indent=2)}\n```"

        parsed = self._invoke_and_parse(system, user)
        raw_options = parsed.get("options", [])
        options = [
            ContentOptionProposal(key=opt["key"], text=opt["text"])
            for opt in raw_options
        ]
        return QuestionProposal(
            text=parsed["text"],
            options=options,
            coverage_topics=[unresolved_topic],
            evidence_type="self_report",
            is_clarification=True,
        )

    def generate_summary(
        self, evidence: EvidenceSnapshot, prompt_version: str
    ) -> EssenceSummaryProposal:
        skill_prompt = _read_prompt("SKILL.md")
        stage_prompt = _read_prompt("ESSENCE_SUMMARY.md")
        system = f"{skill_prompt}\n\n{stage_prompt}"

        context_data = {
            "session_id": evidence.session_id,
            "qa_pairs": evidence.qa_pairs,
            "context_hash": evidence.context_hash,
            "prompt_version": prompt_version,
        }
        user = f"ประวัติการสัมภาษณ์ครบ 10 ข้อ:\n```json\n{json.dumps(context_data, ensure_ascii=False, indent=2)}\n```\n\nกรุณาสรุปแก่นแท้ในการลงทุนตามข้อกำหนด"

        parsed = self._invoke_and_parse(system, user)
        raw_claims = parsed.get("claims", [])
        claims = [
            ClaimProposal(
                text=c["text"],
                source_kind=c["source_kind"],
                supporting_question_ids=c.get("supporting_question_ids", []),
                quote=c.get("quote", ""),
                evidence_type=c.get("evidence_type", "self_report"),
            )
            for c in raw_claims
        ]

        return EssenceSummaryProposal(
            statement=parsed.get("statement", ""),
            claims=claims,
            unresolved_topics=parsed.get("unresolved_topics", []),
            coverage_report=parsed.get("coverage_report", []),
        )

    def generate_axis(
        self,
        accepted_claims: List[Dict[str, Any]],
        financial_context: Dict[str, Any],
        prompt_version: str,
        goals: Optional[List[Dict[str, Any]]] = None,
    ) -> AxisProposal:
        skill_prompt = _read_prompt("SKILL.md")
        stage_prompt = _read_prompt("INVESTMENT_AXIS.md")
        system = f"{skill_prompt}\n\n{stage_prompt}"

        context_data = {
            "accepted_claims": accepted_claims,
            "financial_context": financial_context,
            "goals": goals or [],
            "prompt_version": prompt_version,
        }
        user = f"ข้อมูลแก่นแท้ที่ยืนยัน บริบทการเงิน และเป้าหมายพอร์ต (Goals):\n```json\n{json.dumps(context_data, ensure_ascii=False, indent=2)}\n```\n\nกรุณาร่างแกนหลักการลงทุนครบทั้ง 8 หัวข้อ โดยผูกโยงกับเป้าหมาย (Goals) และเงื่อนไขที่เป็นรูปธรรมอย่างเคร่งครัด"

        parsed = self._invoke_and_parse(system, user)

        raw_limits = parsed.get("risk_limits", {})
        risk_limits = {}
        for k, v in raw_limits.items():
            val = _clean_numeric_str(v["value"]) if v.get("value") is not None else None
            risk_limits[k] = NumericPolicyFieldProposal(
                field_id=v.get("field_id", k),
                value=val,
                unit=v.get("unit", ""),
                calculation_basis=v.get("calculation_basis", ""),
                origin=v.get("origin", "ai_proposal"),
            )

        raw_rows = parsed.get("allocation_rows", [])
        allocation_rows = [
            AllocationPlanRowProposal(
                allocation_id=r.get("allocation_id", f"alloc_{idx}"),
                category_name=r.get("category_name", ""),
                target_percent=_clean_numeric_str(r.get("target_percent")) if r.get("target_percent") is not None else "0",
                role_description=r.get("role_description", ""),
            )
            for idx, r in enumerate(raw_rows)
        ]

        return AxisProposal(
            basic_policy=parsed.get("basic_policy", ""),
            risk_limits=risk_limits,
            invest_targets=parsed.get("invest_targets", []),
            exclude_targets=parsed.get("exclude_targets", []),
            primary_methods=parsed.get("primary_methods", []),
            secondary_methods=parsed.get("secondary_methods", []),
            investment_horizon=parsed.get("investment_horizon", ""),
            rebalance_frequency=parsed.get("rebalance_frequency", ""),
            allocation_basis=parsed.get("allocation_basis", "asset_class"),
            allocation_rows=allocation_rows,
            role_models=parsed.get("role_models", []),
            non_actions=parsed.get("non_actions", []),
        )

    def generate_buckets(
        self,
        confirmed_axis: Dict[str, Any],
        prompt_version: str,
        portfolio_goals: Optional[List[Dict[str, Any]]] = None,
        portfolio_snapshot: Optional[Dict[str, Any]] = None,
        accepted_claims: Optional[List[Dict[str, Any]]] = None,
    ) -> BucketPlanProposal:
        skill_prompt = _read_prompt("SKILL.md")
        stage_prompt = _read_prompt("BUCKET_PROPOSAL.md")
        system = f"{skill_prompt}\n\n{stage_prompt}"

        context_data = {
            "confirmed_axis": confirmed_axis,
            "portfolio_goals": portfolio_goals or [],
            "portfolio_snapshot": portfolio_snapshot or {},
            "accepted_claims": accepted_claims or [],
            "prompt_version": prompt_version,
        }
        user = f"ข้อมูลแกนหลัก เป้าหมายทางการเงิน และสถานะพอร์ต:\n```json\n{json.dumps(context_data, ensure_ascii=False, indent=2)}\n```\n\nกรุณาร่าง Purpose Buckets ที่ผูกกับเป้าหมายจริง พร้อมกฎปฏิบัติและ matrix การจัดสรร"

        parsed = self._invoke_and_parse(system, user)

        raw_buckets = parsed.get("purpose_buckets", [])
        purpose_buckets = [
            PurposeBucketProposal(
                bucket_id=b.get("bucket_id"),
                name=b.get("name", ""),
                role=b.get("role", ""),
                color=b.get("color") or b.get("color_hex", "#3B82F6"),
                target_percent=str(b.get("target_percent", "0")),
                source_value_ids=b.get("source_value_ids", []),
                source_axis_allocation_ids=b.get("source_axis_allocation_ids", []),
                linked_goal_name=b.get("linked_goal_name"),
                eligible_assets=b.get("eligible_assets", []),
                cash_inflow_routing_pct=str(b.get("cash_inflow_routing_pct")) if b.get("cash_inflow_routing_pct") is not None else None,
                action_rules=b.get("action_rules", []),
            )
            for b in raw_buckets
        ]

        raw_mapping = parsed.get("allocation_mapping") or parsed.get("mapping_weights", [])
        mapping_weights = [
            {
                "axis_allocation_id": m.get("axis_allocation_id", ""),
                "bucket_id": m.get("bucket_id", ""),
                "portfolio_weight_percent": str(m.get("portfolio_weight_percent", "0")),
            }
            for m in raw_mapping
        ]

        return BucketPlanProposal(
            purpose_buckets=purpose_buckets,
            allocation_basis=parsed.get("allocation_basis", "purpose"),
            mapping_weights=mapping_weights,
            constraints=parsed.get("constraints", []),
        )

