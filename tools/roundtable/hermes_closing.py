"""The closing words of a debate: the seats nobody filled, and the plain answer when the model's one cannot be used."""
from __future__ import annotations

from typing import Dict, Mapping, Tuple

from pydantic import BaseModel

from core.roundtable.models import FrozenContextPacket, GuruPersonaSpec, SpeakerId
from schemas.roundtable_schemas import (
    ActionPlaybookOption,
    ActionPlaybookSpec,
    ConsensusTensionAxis,
    DistilledDecisionPlaybook,
    PersonalAxisCheckItem,
    RoundtableTurnPayload,
)
from validators.roundtable_verifier import (
    normalize_5tier_stance,
    sanitize_spoken_dialogue_for_tts,
)


# The model reads the name of this class; a docstring here would be sent to it as well.
class _HermesCombinedOutput(BaseModel):
    closing_turn: RoundtableTurnPayload
    playbook: DistilledDecisionPlaybook


def missing_seats_block(persona_map: Mapping[str, GuruPersonaSpec]) -> str:
    """What Hermes has to check in place of the seats that are switched off."""
    skeptic_spec = persona_map.get(SpeakerId.SKEPTIC_GURU.value)
    skeptic_inactive = skeptic_spec is not None and not skeptic_spec.enabled
    devil_advocate_block = ""
    if skeptic_inactive:
        devil_advocate_block = (
            "\n\n[MANDATORY DEVIL'S ADVOCATE CHECK — SKEPTIC SEAT INACTIVE]\n"
            "หมายเหตุสำคัญ: กูรูสายซักค้าน (skeptic_guru) ถูกปิดการใช้งานในวงประชุมนี้\n"
            "คุณ (Hermes) ต้องทำหน้าที่ตรวจสอบความเสี่ยงด้านลบ (Devil's Advocate) เพิ่มเติมด้วยตนเองก่อนสรุปมติ:\n"
            "1. ตรวจทวน DATA QUALITY FLAGS, ภาระหนี้ (`net_debt_ebitda`) และความสะอาดของกระแสเงินสดใน Packet\n"
            "2. ระบุสมมติฐานที่อาจผิดพลาดได้ (`thesis_falsifiers`) และเหตุการณ์ความเสี่ยงหางอ้วน (`tail_risks`) "
            "ให้ครบถ้วนใน `kill_switches` และ `tension_axes`"
        )

    _missing_lens_duties = (
        ("value_guru", "สาย Value — ตรวจ Intrinsic Value, Margin of Safety และ FCF Yield เทียบ WACC"),
        ("quality_guru", "สาย Quality — ตรวจ ROIC vs WACC, ความแกร่ง Moat, Piotroski F-Score และคุณภาพงบ OCF/NI"),
        ("growth_guru", "สาย Growth — ตรวจ Expectation Gap, EPS Revision 30 วัน และ Guidance/Catalyst 6–18 เดือน"),
        ("macro_tactical_guru", "สาย Macro & Tactical — ตรวจ @Macro Regime, Rate Shock +100bps, Price Stage, Buy Zone และ Stop Loss"),
    )
    missing_seat_lines = [
        f"- ปิดใช้งาน {persona_map[sid].short_name} ({sid}): เติมมุมมองแทน -> {duty}"
        for sid, duty in _missing_lens_duties
        if (sid in persona_map and not persona_map[sid].enabled)
    ]
    if missing_seat_lines:
        devil_advocate_block += (
            "\n\n[MISSING SEAT COVERAGE CHECK — ปิดใช้งานบางสาย]\n"
            "เนื่องจากมีกูรูหลักบางสายปิดใช้งานในรอบนี้ Hermes ต้องประเมินมิติที่ขาดแทนให้ครบก่อนสรุป Playbook:\n"
            + "\n".join(missing_seat_lines)
        )
    return devil_advocate_block


def fallback_speakers(persona_map: Mapping[str, GuruPersonaSpec]) -> Tuple[str, str]:
    """Who speaks for the hopeful side and who for the careful side."""
    active_panel_ids = [
        spec.speaker_id.value
        for spec in sorted(persona_map.values(), key=lambda s: s.debate_order)
        if spec.speaker_id != SpeakerId.HERMES_MODERATOR and spec.enabled
    ]
    bull_fallback_speaker = (
        "growth_guru"
        if "growth_guru" in active_panel_ids
        else (active_panel_ids[0] if active_panel_ids else "hermes_moderator")
    )
    bear_fallback_speaker = (
        "value_guru"
        if "value_guru" in active_panel_ids
        else (active_panel_ids[-1] if active_panel_ids else "hermes_moderator")
    )
    return bull_fallback_speaker, bear_fallback_speaker


def fallback_synthesis(
    raw_text: str, packet: FrozenContextPacket, latest_stances: Dict[str, str], persona_map: Mapping[str, GuruPersonaSpec],
) -> _HermesCombinedOutput:
    """A balanced plan made without the model."""
    bull_fallback_speaker, bear_fallback_speaker = fallback_speakers(persona_map)
    closing_text = sanitize_spoken_dialogue_for_tts(raw_text)[:360] or (
        "ขอบคุณกูรูทุกท่านครับ ผมขอรวบรวมความเห็นและกรอบความเสี่ยงส่วนตัวของผู้ใช้เพื่อสรุปเป็นแผนปฏิบัติการไว้ในการ์ดตัดสินใจด้านขวาแล้วครับ"
    )
    default_rating = (
        packet.action_stance_hint
        if packet.action_stance_hint in ("HOLD", "OVERWEIGHT", "UNDERWEIGHT")
        else "HOLD"
    )
    default_rating = normalize_5tier_stance(default_rating)
    closing_turn = RoundtableTurnPayload(
        speaker_id="hermes_moderator",
        round_stage="synthesis",
        spoken_dialogue=closing_text,
        evidence_bullets=[
            f"[FACT] รวมเสียงกูรู {len(latest_stances)} สาย",
            f"[INFERRED] ประเมินเทียบกรอบความเสี่ยงและพอร์ต ({packet.portfolio_guard.attachment_state.value})",
        ],
        stance_tag=default_rating,  # type: ignore[arg-type]
    )
    playbook = DistilledDecisionPlaybook(
        final_rating=default_rating,  # type: ignore[arg-type]
        action_stance=packet.action_stance_hint or default_rating,
        core_conviction_score=1,
        executive_verdict=closing_text,
        guru_stance_breakdown=latest_stances,  # type: ignore[arg-type]
        consensus_points=["กูรูทุกสายเน้นย้ำเรื่องวินัยบริหารความเสี่ยงและตรวจสอบตัวเลขจาก Fact Packet"],
        tension_axes=[
            ConsensusTensionAxis(
                topic="ความคุ้มค่าด้าน Valuation เทียบแรงส่งการเติบโต",
                bull_side_speaker=bull_fallback_speaker,
                bull_argument="ศักยภาพการเติบโตยังหนุนระยะกลางถึงยาว",
                bear_side_speaker=bear_fallback_speaker,
                bear_argument="ต้องรอส่วนเผื่อความปลอดภัย (Margin of Safety) ให้ชัดขึ้น",
            )
        ],
        personal_axis_alignment=[
            PersonalAxisCheckItem(
                dimension="Portfolio Context Guard",
                status="not_set"
                if packet.portfolio_guard.attachment_state.value == "NOT_ATTACHED_DO_NOT_ASSUME"
                else "aligned",
                detail=packet.portfolio_guard.summary_text,
            )
        ],
        portfolio_context_summary=packet.portfolio_guard.summary_text,
        action_playbook=ActionPlaybookSpec(
            primary_action=ActionPlaybookOption(
                option_id="primary_balanced",
                label=f"ปฏิบัติตามแผนสมดุล ({default_rating})",
                speaker_source="hermes_moderator",
                conviction_level=1,
                action_steps=[
                    "รอจังหวะราคาหรือการยืนยันตัวเลขจากงบไตรมาสถัดไปก่อนเพิ่มน้ำหนัก",
                    "ตั้งจุดเตือนความเสี่ยงตาม Kill-Switch ที่กำหนด",
                ],
            ),
            alternatives=[
                ActionPlaybookOption(
                    option_id="alt_conservative",
                    label="ทางเลือกอนุรักษ์นิยม (Defensive & MOS)",
                    speaker_source=bear_fallback_speaker,
                    conviction_level=2,
                    action_steps=["รอดูแนวรับมูลค่าพื้นฐานหรือ MOS Entry Zone ก่อนทยอยสะสม"],
                ),
                ActionPlaybookOption(
                    option_id="alt_tactical",
                    label="ทางเลือกเชิงรุกแบบแบ่งไม้ (Growth & Flow)",
                    speaker_source=bull_fallback_speaker,
                    conviction_level=1,
                    action_steps=["แบ่งเข้าเป็น Tranche เล็กๆ เมื่อโมเมนตัมและมหภาคสนับสนุน"],
                ),
            ],
        ),
        kill_switches=["งบการเงินหรือ Margin ต่ำกว่าเกณฑ์เฝ้าระวัง / เกิดสัญญาณผิดสัญญาผู้บริหาร"],
        reflection_summary=(
            f"อ้างอิงมติครั้งก่อน ({packet.past_scorecard.previous_date}): Alpha {packet.past_scorecard.alpha_pct or 'N/A'}%"
            if packet.past_scorecard
            else None
        ),
    )
    return _HermesCombinedOutput(closing_turn=closing_turn, playbook=playbook)


def tidy_playbook(
    candidate: DistilledDecisionPlaybook, packet: FrozenContextPacket, latest_stances: Dict[str, str],
) -> DistilledDecisionPlaybook:
    return candidate.model_copy(
        update={
            "final_rating": normalize_5tier_stance(candidate.final_rating),
            "guru_stance_breakdown": {
                k: normalize_5tier_stance(v)
                for k, v in (candidate.guru_stance_breakdown or latest_stances).items()
            },
            "portfolio_context_summary": candidate.portfolio_context_summary
            or packet.portfolio_guard.summary_text,
        }
    )
