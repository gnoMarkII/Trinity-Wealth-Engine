"""One debate from where it stopped to its end: who speaks next, what is saved, and the voices that finish meanwhile."""
from __future__ import annotations

import asyncio
from contextlib import aclosing
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Sequence, Tuple
import uuid

from application.roundtable.ports import (
    AudioSynthesisResult,
    RoundtableDebateEnginePort,
    RoundtableSessionRepoPort,
    RoundtableTTSPort,
    RoundtableVerifierPort,
)
from application.roundtable.turn_dtos import (
    _build_pillar_coverage_dto,
    _turn_model_to_dto,
    _turn_model_to_payload,
)
from core.roundtable.models import (
    FrozenContextPacket,
    GuruPersonaSpec,
    RoundStage,
    RoundtableTurn,
    SpeakerId,
    normalize_debate_depth,
    normalize_debate_intensity,
    select_crossfire_duels,
)
from schemas.roundtable_schemas import RoundtableTurnPayload

DebateEvent = Tuple[str, Dict[str, Any]]


class DebateVoices:
    """The spoken turns being made in the background."""

    def __init__(
        self, tts: RoundtableTTSPort, repo: RoundtableSessionRepoPort, persona_map: Dict[str, GuruPersonaSpec],
        enabled: bool,
    ) -> None:
        self._tts = tts
        self._repo = repo
        self._persona_map = persona_map
        self._enabled = enabled
        self.pending: Dict[asyncio.Task[AudioSynthesisResult], Tuple[str, str]] = {}
        self._done_signal: asyncio.Queue[None] = asyncio.Queue()

    def _notify_done(self, _task: asyncio.Task[AudioSynthesisResult]) -> None:
        try:
            self._done_signal.put_nowait(None)
        except Exception:
            pass

    def schedule(self, turn: RoundtableTurn) -> None:
        if not self._enabled:
            return
        speaker_id = turn.speaker_id
        voice_override = self._persona_map[speaker_id].voice_name if speaker_id in self._persona_map else None
        task = asyncio.create_task(
            self._tts.synthesize_turn_audio(
                text=turn.spoken_dialogue,
                speaker_id=speaker_id,
                enabled=True,
                voice_name=voice_override,
            )
        )
        self.pending[task] = (turn.turn_id, speaker_id)
        task.add_done_callback(self._notify_done)

    def drain_finished(self) -> List[DebateEvent]:
        events: List[DebateEvent] = []
        done_tasks = [t for t in list(self.pending.keys()) if t.done()]
        for task in done_tasks:
            turn_id, speaker_id = self.pending.pop(task)
            try:
                res = task.result()
            except Exception as exc:
                res = AudioSynthesisResult(
                    audio_cache_key=None,
                    audio_status="fallback_web_speech",
                    error_message=str(exc),
                )
            if res.audio_cache_key:
                self._repo.update_turn_audio_key(turn_id, res.audio_cache_key)
            events.append(
                (
                    "audio_ready",
                    {
                        "turn_id": turn_id,
                        "speaker_id": speaker_id,
                        "audio_cache_key": res.audio_cache_key,
                        "audio_status": res.audio_status,
                        "error_message": res.error_message,
                    },
                )
            )
        return events

    async def while_waiting_for(self, coro: Any) -> AsyncIterator[Tuple[str, Any]]:
        """Run an LLM turn coroutine while emitting finished TTS audio_ready events immediately."""
        llm_task = asyncio.create_task(coro)
        try:
            while True:
                while not self._done_signal.empty():
                    self._done_signal.get_nowait()
                for audio_ev in self.drain_finished():
                    yield audio_ev
                if llm_task.done():
                    break
                if not self.pending:
                    await asyncio.wait({llm_task})
                    break
                sig_task = asyncio.create_task(self._done_signal.get())
                try:
                    await asyncio.wait({llm_task, sig_task}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    if not sig_task.done():
                        sig_task.cancel()
                        try:
                            await sig_task
                        except asyncio.CancelledError:
                            pass
            for audio_ev in self.drain_finished():
                yield audio_ev
            yield ("_result", await llm_task)
        finally:
            if not llm_task.done():
                llm_task.cancel()
                try:
                    await llm_task
                except (asyncio.CancelledError, Exception):
                    pass

    async def rest(self) -> AsyncIterator[DebateEvent]:
        """Flush any remaining in-flight audio synthesis tasks progressively as each completes."""
        while self.pending:
            await asyncio.wait(list(self.pending.keys()), return_when=asyncio.FIRST_COMPLETED)
            for audio_ev in self.drain_finished():
                yield audio_ev

    def cancel(self) -> None:
        for t in list(self.pending.keys()):
            if not t.done():
                t.cancel()


class DebateRun:
    """The stages of one debate. A stage that was already saved is not held again."""

    def __init__(
        self,
        *,
        session_id: str,
        packet: FrozenContextPacket,
        existing_turns: Sequence[RoundtableTurn],
        ordered_gurus: List[str],
        repo: RoundtableSessionRepoPort,
        engine: RoundtableDebateEnginePort,
        verifier: Optional[RoundtableVerifierPort],
        voices: DebateVoices,
        voice_enabled: bool,
        cancel_ev: asyncio.Event,
        get_lock: Callable[[str], asyncio.Lock],
    ) -> None:
        self._session_id = session_id
        self._packet = packet
        self._history: List[RoundtableTurnPayload] = [_turn_model_to_payload(t) for t in existing_turns]
        self._ordered_gurus = ordered_gurus
        self._repo = repo
        self._engine = engine
        self._verifier = verifier
        self._voices = voices
        self._voice_enabled = voice_enabled
        self._cancel_ev = cancel_ev
        self._get_lock = get_lock
        self._paused = False
        self._completed_intro = any(t.round_stage == RoundStage.STAGE_INTRO.value for t in existing_turns)
        self._completed_opening = {
            t.speaker_id for t in existing_turns if t.round_stage == RoundStage.OPENING.value
        }
        self._completed_rebuttal = {
            t.speaker_id for t in existing_turns if t.round_stage == RoundStage.REBUTTAL.value
        }
        self._completed_crossfire_count = sum(
            1 for t in existing_turns if t.round_stage == RoundStage.CROSSFIRE.value
        )
        self._has_synthesis = any(t.round_stage == RoundStage.SYNTHESIS.value for t in existing_turns)
        self._depth = normalize_debate_depth(packet.debate_depth, default="concise")
        self._intensity = normalize_debate_intensity(packet.debate_intensity, default="balanced")

    async def events(self) -> AsyncIterator[DebateEvent]:
        try:
            for stage in (self._intro, self._guru_rounds, self._crossfire, self._synthesis):
                async with aclosing(stage()) as stage_events:
                    async for event in stage_events:
                        yield event
                if self._paused:
                    return

            async with aclosing(self._voices.rest()) as audio_events:
                async for event in audio_events:
                    yield event

            yield ("done", {"session_id": self._session_id, "status": "completed"})
        finally:
            self._voices.cancel()
            # The public stream wrapper clears its cancel token and releases the stream lock.

    def _pause_asked(self) -> Optional[DebateEvent]:
        """What to tell the listener when the user breaks in; the debate then stops here."""
        if not self._cancel_ev.is_set():
            return None
        self._paused = True
        return ("paused", {"session_id": self._session_id, "reason": "user_interjection"})

    def _append(
        self, payload: RoundtableTurnPayload, *, speaker_id: str, round_stage: str, replying_to: Optional[str],
        stance_tag: Any,
    ) -> RoundtableTurn:
        """Save one spoken turn; the caller holds the lock of the session."""
        seq = self._repo.get_next_seq(self._session_id)
        turn_id = f"turn_{uuid.uuid4().hex[:12]}"
        return self._repo.append_turn(
            turn_id=turn_id,
            session_id=self._session_id,
            seq=seq,
            speaker_id=speaker_id,
            round_stage=round_stage,
            replying_to=replying_to,
            spoken_dialogue=payload.spoken_dialogue,
            evidence_bullets=payload.evidence_bullets,
            stance_tag=stance_tag,
            audio_cache_key=None,
            sizing_posture=payload.sizing_posture,
        )

    def _turn_completed(self, turn: RoundtableTurn) -> DebateEvent:
        dto = _turn_model_to_dto(
            turn,
            audio_status="disabled" if not self._voice_enabled else "fallback_web_speech",
        )
        return ("turn_completed", dto.model_dump())

    async def _intro(self) -> AsyncIterator[DebateEvent]:
        """Stage Intro (YouTube / Deep Debate Cold Open Hook by Hermes)."""
        if self._depth != "deep_youtube" or self._completed_intro or self._has_synthesis:
            return
        if (paused := self._pause_asked()) is not None:
            yield paused
            return

        yield (
            "speaker_started",
            {
                "speaker_id": SpeakerId.HERMES_MODERATOR.value,
                "round_stage": RoundStage.STAGE_INTRO.value,
            },
        )
        if hasattr(self._engine, "generate_hermes_stage_intro"):
            payload = await self._engine.generate_hermes_stage_intro(
                packet=self._packet,
                ordered_gurus=self._ordered_gurus,
                verifier=self._verifier,
            )
        else:
            payload = None
        if payload is None:
            payload = await self._engine.generate_guru_turn(
                speaker_id=SpeakerId.HERMES_MODERATOR.value,
                round_stage=RoundStage.STAGE_INTRO.value,
                packet=self._packet,
                prior_turns=self._history,
                unspoken_speakers=self._ordered_gurus,
                verifier=self._verifier,
            )

        if (paused := self._pause_asked()) is not None:
            yield paused
            return

        async with self._get_lock(self._session_id):
            saved = self._append(
                payload, speaker_id=SpeakerId.HERMES_MODERATOR.value, round_stage=RoundStage.STAGE_INTRO.value,
                replying_to=None, stance_tag=payload.stance_tag,
            )
            self._history.append(payload)

        yield self._turn_completed(saved)
        self._voices.schedule(saved)
        for audio_ev in self._voices.drain_finished():
            yield audio_ev

    async def _guru_rounds(self) -> AsyncIterator[DebateEvent]:
        """Round 1 (Opening Thesis) & Round 2 (Cross-Exam + Sizing Posture)."""
        stage_plans = [
            (RoundStage.OPENING.value, self._completed_opening),
            (RoundStage.REBUTTAL.value, self._completed_rebuttal),
        ]
        for round_stage, completed_set in stage_plans:
            remaining_speakers = [s for s in self._ordered_gurus if s not in completed_set]
            for idx, speaker_id in enumerate(remaining_speakers):
                if (paused := self._pause_asked()) is not None:
                    yield paused
                    return

                unspoken = remaining_speakers[idx + 1 :]
                yield ("speaker_started", {"speaker_id": speaker_id, "round_stage": round_stage})

                payload: Any = None
                async for ev_kind, ev_val in self._voices.while_waiting_for(
                    self._engine.generate_guru_turn(
                        speaker_id=speaker_id,
                        round_stage=round_stage,
                        packet=self._packet,
                        prior_turns=self._history,
                        unspoken_speakers=unspoken,
                        verifier=self._verifier,
                    )
                ):
                    if ev_kind == "_result":
                        payload = ev_val
                    else:
                        yield (ev_kind, ev_val)

                if (paused := self._pause_asked()) is not None:
                    yield paused
                    return

                async with self._get_lock(self._session_id):
                    saved = self._append(
                        payload, speaker_id=payload.speaker_id, round_stage=round_stage,
                        replying_to=payload.replying_to_speaker_id, stance_tag=payload.stance_tag,
                    )
                    self._history.append(payload)

                yield self._turn_completed(saved)
                self._voices.schedule(saved)
                for audio_ev in self._voices.drain_finished():
                    yield audio_ev

    async def _crossfire_turn(self, speaker_id: str, target_id: str) -> Any:
        try:
            return await self._engine.generate_guru_turn(
                speaker_id=speaker_id,
                round_stage=RoundStage.CROSSFIRE.value,
                packet=self._packet,
                prior_turns=self._history,
                unspoken_speakers=[],
                verifier=self._verifier,
                crossfire_target=target_id,
            )
        except TypeError:
            return await self._engine.generate_guru_turn(
                speaker_id=speaker_id,
                round_stage=RoundStage.CROSSFIRE.value,
                packet=self._packet,
                prior_turns=self._history,
                unspoken_speakers=[],
                verifier=self._verifier,
            )

    async def _crossfire(self) -> AsyncIterator[DebateEvent]:
        """Round 2.5: Crossfire Duel Stage (Head-to-Head Right-of-Reply Clash)."""
        if self._intensity not in ("heated", "crossfire") or self._has_synthesis:
            return
        max_duels = 1 if self._intensity == "heated" else 2
        base_turns = [t for t in self._history if t.round_stage != RoundStage.CROSSFIRE.value]
        duel_plan = select_crossfire_duels(base_turns, self._ordered_gurus, max_duels=max_duels)
        for speaker_id, target_id in duel_plan[self._completed_crossfire_count:]:
            if (paused := self._pause_asked()) is not None:
                yield paused
                return

            yield (
                "speaker_started",
                {
                    "speaker_id": speaker_id,
                    "round_stage": RoundStage.CROSSFIRE.value,
                    "replying_to": target_id,
                },
            )
            payload: Any = None
            async for ev_kind, ev_val in self._voices.while_waiting_for(self._crossfire_turn(speaker_id, target_id)):
                if ev_kind == "_result":
                    payload = ev_val
                else:
                    yield (ev_kind, ev_val)

            if (paused := self._pause_asked()) is not None:
                yield paused
                return

            reply_target = payload.replying_to_speaker_id or target_id
            payload_recorded = payload.model_copy(
                update={
                    "round_stage": RoundStage.CROSSFIRE.value,
                    "replying_to_speaker_id": reply_target,
                }
            )
            async with self._get_lock(self._session_id):
                saved = self._append(
                    payload_recorded, speaker_id=payload_recorded.speaker_id,
                    round_stage=RoundStage.CROSSFIRE.value, replying_to=reply_target,
                    stance_tag=payload_recorded.stance_tag,
                )
                self._history.append(payload_recorded)

            yield self._turn_completed(saved)
            self._voices.schedule(saved)
            for audio_ev in self._voices.drain_finished():
                yield audio_ev

    async def _synthesis(self) -> AsyncIterator[DebateEvent]:
        """Round 3: Hermes Distillation Synthesis."""
        if self._has_synthesis:
            return
        if (paused := self._pause_asked()) is not None:
            yield paused
            return

        yield (
            "speaker_started",
            {"speaker_id": SpeakerId.HERMES_MODERATOR.value, "round_stage": RoundStage.SYNTHESIS.value},
        )
        synth_res: Any = None
        async for ev_kind, ev_val in self._voices.while_waiting_for(
            self._engine.generate_hermes_synthesis(
                packet=self._packet,
                all_turns=self._history,
                verifier=self._verifier,
            )
        ):
            if ev_kind == "_result":
                synth_res = ev_val
            else:
                yield (ev_kind, ev_val)
        closing_payload, playbook = synth_res

        if (paused := self._pause_asked()) is not None:
            yield paused
            return

        async with self._get_lock(self._session_id):
            saved = self._append(
                closing_payload, speaker_id=SpeakerId.HERMES_MODERATOR.value, round_stage=RoundStage.SYNTHESIS.value,
                replying_to=closing_payload.replying_to_speaker_id, stance_tag=playbook.final_rating,
            )
            self._repo.update_session_playbook(
                session_id=self._session_id,
                decision_playbook_json=playbook.model_dump_json(),
                final_rating=playbook.final_rating,
                status="completed",
            )

        yield self._turn_completed(saved)
        yield ("playbook_updated", playbook.model_dump())
        cov_dto = _build_pillar_coverage_dto(self._history)
        if cov_dto is not None:
            yield ("pillar_coverage", cov_dto.model_dump())
        self._voices.schedule(saved)
