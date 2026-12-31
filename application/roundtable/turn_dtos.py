"""Saved turns and sessions in the shape that the web page and the debate read."""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Sequence
from core.roundtable.models import GURU_PERSONA_CATALOG, PRESET_BY_SEAT_AND_ID, GuruPersonaSpec, RoundtableSession, RoundtableTurn, analyze_debate_pillar_coverage, get_seat_ui_context
from schemas.roundtable_schemas import DebatePillarCoverageDTO, DebatePillarStatusDTO, GuruPersonaDTO, RoundtableSessionSummaryDTO, RoundtableTurnDTO, RoundtableTurnPayload


def _turn_model_to_dto(
    turn: RoundtableTurn,
    audio_status: Optional[str] = None,
) -> RoundtableTurnDTO:
    status = audio_status or ("ready" if turn.audio_cache_key else "disabled")
    return RoundtableTurnDTO(
        turn_id=turn.turn_id,
        session_id=turn.session_id,
        seq=turn.seq,
        speaker_id=turn.speaker_id,
        round_stage=turn.round_stage,
        replying_to=turn.replying_to,
        spoken_dialogue=turn.spoken_dialogue,
        evidence_bullets=list(turn.evidence_bullets),
        stance_tag=turn.stance_tag,  # type: ignore[arg-type]
        sizing_posture=turn.sizing_posture,
        audio_cache_key=turn.audio_cache_key,
        audio_status=status,  # type: ignore[arg-type]
        created_at=turn.created_at,
    )


def _turn_model_to_payload(turn: RoundtableTurn) -> RoundtableTurnPayload:
    return RoundtableTurnPayload(
        speaker_id=turn.speaker_id,  # type: ignore[arg-type]
        round_stage=turn.round_stage,  # type: ignore[arg-type]
        replying_to_speaker_id=turn.replying_to,
        spoken_dialogue=turn.spoken_dialogue,
        evidence_bullets=list(turn.evidence_bullets),
        stance_tag=turn.stance_tag,  # type: ignore[arg-type]
        sizing_posture=turn.sizing_posture,
        audio_cache_key=turn.audio_cache_key,
        audio_status="ready" if turn.audio_cache_key else "disabled",
    )


def _session_to_summary_dto(session: RoundtableSession) -> RoundtableSessionSummaryDTO:
    return RoundtableSessionSummaryDTO(
        session_id=session.session_id,
        title=session.title,
        primary_ticker=session.primary_ticker,
        benchmark_ticker=session.benchmark_ticker,
        agenda_prompt=session.agenda_prompt,
        context_refs=list(session.context_refs),
        final_rating=session.final_rating,  # type: ignore[arg-type]
        settlement_status=session.settlement_status,
        settled_return_pct=session.settled_return_pct,
        settled_alpha_pct=session.settled_alpha_pct,
        status=session.status,
        created_at=session.created_at,
        updated_at=session.updated_at,
    )


def _build_persona_dtos(
    prioritized_speakers: Sequence[str],
    personas: Optional[Sequence[GuruPersonaSpec]] = None,
) -> List[GuruPersonaDTO]:
    prio_set = set(prioritized_speakers)
    catalog = list(personas if personas is not None else GURU_PERSONA_CATALOG)
    dtos: List[GuruPersonaDTO] = []
    for spec in sorted(catalog, key=lambda s: s.debate_order):
        ui_ctx = get_seat_ui_context(spec.speaker_id.value, spec.preset_id)
        preset_tmpl = PRESET_BY_SEAT_AND_ID.get((spec.speaker_id.value, spec.preset_id))
        dtos.append(
            GuruPersonaDTO(
                speaker_id=spec.speaker_id.value,
                display_name=spec.display_name,
                short_name=spec.short_name,
                archetype=spec.archetype,
                voice_name=spec.voice_name,
                accent_color=spec.accent_color,
                is_prioritized_role_model=spec.speaker_id.value in prio_set,
                emoji=spec.emoji,
                pitch=spec.pitch,
                rate=spec.rate,
                enabled=spec.enabled,
                debate_order=spec.debate_order,
                preset_id=spec.preset_id,
                preset_label=preset_tmpl.label_th if preset_tmpl else "",
                speaking_style=spec.speaking_style,
                custom_directive=spec.custom_directive,
                role_lens_label=ui_ctx["role_lens_label"],
                focus_summary=ui_ctx["focus_summary"],
                primary_evidence_labels=ui_ctx["primary_evidence_labels"],
                analytical_rubric=ui_ctx["analytical_rubric"],
            )
        )
    return dtos


def _build_pillar_coverage_dto(turns: Sequence[Any]) -> Optional[DebatePillarCoverageDTO]:
    if not turns:
        return None
    cov = analyze_debate_pillar_coverage(turns)
    raised_by: Dict[str, List[str]] = cov.get("raised_by") or {}
    challenged_by: Dict[str, List[str]] = cov.get("challenged_by") or {}
    unchallenged = list(cov.get("unchallenged_pillars") or [])
    pillars = [
        DebatePillarStatusDTO(
            pillar=pillar,
            raised_by=list(raised_by.get(pillar) or []),
            challenged_by=list(challenged_by.get(pillar) or []),
            is_challenged=bool(challenged_by.get(pillar)),
        )
        for pillar in raised_by
    ]
    return DebatePillarCoverageDTO(
        pillars=pillars,
        raised_count=sum(1 for p in pillars if p.raised_by),
        challenged_count=sum(1 for p in pillars if p.is_challenged),
        unchallenged_pillars=unchallenged,
    )
