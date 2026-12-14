import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  TTS_PENDING_WAIT_TIMEOUT_MS,
  TTS_RECOVERY_POLL_MS,
  TTS_RECOVERY_MAX_ATTEMPTS,
  AUDIO_STALL_TIMEOUT_MS,
  clampWebSpeechPitch,
  getMaxPlausibleWavDurationSec,
  getTtsPendingWaitMs,
  prepareTextForWebSpeech,
  splitTextIntoSpeechChunks,
  useRoundtableVoicePlayer,
} from './useRoundtableVoicePlayer'
import type { RoundtableSessionDetailDTO, RoundtableTurnDTO } from '../../api/types'
import { api } from '../../api/client'

function makeTurn(turnId = 'turn_1'): RoundtableTurnDTO {
  return {
    turn_id: turnId,
    session_id: 'rt_voice_test',
    seq: 1,
    speaker_id: 'value_guru',
    round_stage: 'opening',
    replying_to: null,
    spoken_dialogue: 'ราคาปัจจุบันสูงกว่าส่วนเผื่อความปลอดภัยครับ',
    evidence_bullets: ['[FACT] Ref price'],
    stance_tag: 'HOLD',
    sizing_posture: null,
    audio_cache_key: null,
    audio_status: 'fallback_web_speech',
    created_at: 1730000001,
  }
}

describe('useRoundtableVoicePlayer TTS timeout handling & Web Speech safeguards', () => {
  let audioPlayUrls: string[] = []
  let speechSpeakMock: ReturnType<typeof vi.fn>
  let speechCancelMock: ReturnType<typeof vi.fn>
  let spokenUtterances: Array<{
    text: string
    pitch: number
    rate: number
    lang: string
    onend: (() => void) | null
    onerror: (() => void) | null
  }> = []

  beforeEach(() => {
    vi.useFakeTimers()
    vi.spyOn(api, 'getRoundtableSession').mockResolvedValue({ turns: [] } as unknown as RoundtableSessionDetailDTO)
    audioPlayUrls = []
    spokenUtterances = []
    speechCancelMock = vi.fn()
    speechSpeakMock = vi.fn((utter) => {
      spokenUtterances.push(utter)
    })

    class MockAudio {
      src: string
      playbackRate = 1
      preservesPitch = true
      paused = false
      onended: (() => void) | null = null
      onerror: (() => void) | null = null
      constructor(url: string) {
        this.src = url
        audioPlayUrls.push(url)
      }
      play() {
        return Promise.resolve().then(() => {
          this.onended?.()
        })
      }
      pause() {
        this.paused = true
      }
    }

    vi.stubGlobal('Audio', MockAudio)
    vi.stubGlobal(
      'SpeechSynthesisUtterance',
      class MockUtterance {
        lang = 'th-TH'
        pitch = 1
        rate = 1
        voice: SpeechSynthesisVoice | null = null
        onend: (() => void) | null = null
        onerror: (() => void) | null = null
        text: string
        constructor(text: string) {
          this.text = text
        }
      },
    )
    Object.defineProperty(window, 'speechSynthesis', {
      configurable: true,
      value: {
        speak: speechSpeakMock,
        cancel: speechCancelMock,
        getVoices: () => [],
      },
    })
  })

  afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it('waits long enough (15-28s) so slower Gemini TTS (e.g. 17.5s Turn 1) plays WAV instead of falling back', async () => {
    expect(TTS_PENDING_WAIT_TIMEOUT_MS).toBe(15000)
    const { result } = renderHook(() => useRoundtableVoicePlayer())

    act(() => {
      result.current.enqueueTurn(makeTurn('turn_wav_slow'), true)
    })

    // Advance 12000ms (past the old 10s ceiling, still under wait budget): must NOT fall back yet
    await act(async () => {
      vi.advanceTimersByTime(12000)
      await Promise.resolve()
    })
    expect(speechSpeakMock).not.toHaveBeenCalled()
    expect(result.current.isAwaitingTts).toBe(true)

    // Gemini TTS completes -> plays WAV cleanly with zero Web Speech calls
    await act(async () => {
      result.current.notifyAudioReady({
        turn_id: 'turn_wav_slow',
        audio_status: 'ready',
        audio_cache_key: 'wav_key_slow',
      })
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(audioPlayUrls.some((u) => u.includes('wav_key_slow'))).toBe(true)
    expect(speechSpeakMock).not.toHaveBeenCalled()
    expect(result.current.isAwaitingTts).toBe(false)
  })

  it('keeps pending TTS queued after the wait timeout without substituting Web Speech', async () => {
    const { result } = renderHook(() => useRoundtableVoicePlayer())
    const turn = makeTurn('turn_tts_timeout')

    act(() => {
      result.current.enqueueTurn(turn, true)
    })

    await act(async () => {
      vi.advanceTimersByTime(getTtsPendingWaitMs(turn.spoken_dialogue.length) + 50)
      await Promise.resolve()
    })

    expect(audioPlayUrls).toHaveLength(0)
    expect(speechSpeakMock).not.toHaveBeenCalled()
    expect(result.current.isAwaitingTts).toBe(true)
    expect(result.current.queueCount).toBe(1)
  })


  it('plays the original guru WAV when the opening audio arrives after 32 seconds', async () => {
    const { result } = renderHook(() => useRoundtableVoicePlayer())
    const turn = {
      ...makeTurn('slow_real_time_intro'),
      speaker_id: 'hermes_moderator',
      spoken_dialogue: 'วันนี้เราจะวิเคราะห์บทบาทผู้นำและความเสี่ยงของบริษัทอย่างรอบด้านครับ '.repeat(8).slice(0, 351),
    }
    act(() => result.current.enqueueTurn(turn, true))
    expect(result.current.getVoiceEnergy()).toBe(0)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(32000)
    })
    expect(speechSpeakMock).not.toHaveBeenCalled()
    expect(audioPlayUrls).toHaveLength(0)
    expect(result.current.isAwaitingTts).toBe(true)
    expect(result.current.activeTurnId).toBe(turn.turn_id)

    await act(async () => {
      result.current.notifyAudioReady({ turn_id: turn.turn_id, audio_status: 'ready', audio_cache_key: 'original_intro_wav' })
      await Promise.resolve()
      await Promise.resolve()
    })
    expect(audioPlayUrls.filter((url) => url.includes('original_intro_wav'))).toHaveLength(1)
    expect(speechSpeakMock).not.toHaveBeenCalled()
    expect(result.current.isAwaitingTts).toBe(false)
    expect(result.current.queueCount).toBe(0)
  })

  it('preserves playback order when later WAVs arrive before a parked opening turn', async () => {
    const { result } = renderHook(() => useRoundtableVoicePlayer())
    const first = makeTurn('ordered_first')
    act(() => result.current.enqueueTurn(first, true))
    await act(async () => { await vi.advanceTimersByTimeAsync(getTtsPendingWaitMs(first.spoken_dialogue.length) + 1) })

    act(() => result.current.enqueueTurn({ ...makeTurn('ordered_second'), seq: 2, audio_status: 'ready', audio_cache_key: 'second_guru_wav' }))
    expect(audioPlayUrls).toHaveLength(0)
    await act(async () => {
      result.current.notifyAudioReady({ turn_id: first.turn_id, audio_status: 'ready', audio_cache_key: 'first_guru_wav' })
      await Promise.resolve()
      await Promise.resolve()
      await Promise.resolve()
      await Promise.resolve()
    })
    expect(audioPlayUrls.map((url) => url.split('/').pop())).toEqual(['first_guru_wav', 'second_guru_wav'])
    expect(speechSpeakMock).not.toHaveBeenCalled()
  })

  it('does not restart cleared speech when a late audio_ready event arrives', async () => {
    const { result } = renderHook(() => useRoundtableVoicePlayer())
    const turn = makeTurn('cleared_slow_turn')
    act(() => result.current.enqueueTurn(turn, true))
    await act(async () => { await vi.advanceTimersByTimeAsync(getTtsPendingWaitMs(turn.spoken_dialogue.length) + 1) })
    act(() => result.current.clearQueue())
    await act(async () => {
      result.current.notifyAudioReady({ turn_id: turn.turn_id, audio_status: 'ready', audio_cache_key: 'cleared_wav' })
      await Promise.resolve()
    })
    expect(audioPlayUrls).toHaveLength(0)
    expect(speechSpeakMock).not.toHaveBeenCalled()
    expect(result.current.isAwaitingTts).toBe(false)
    expect(result.current.activeTurnId).toBeNull()
  })

  it.each([false, true])('can skip a pending turn before or after its wait timer parks it (%s)', async (parked) => {
    const { result } = renderHook(() => useRoundtableVoicePlayer())
    const first = makeTurn('skipped_pending_turn')
    act(() => result.current.enqueueTurn(first, true))
    if (parked) {
      await act(async () => { await vi.advanceTimersByTimeAsync(getTtsPendingWaitMs(first.spoken_dialogue.length) + 1) })
    }
    await act(async () => {
      result.current.skipCurrent()
      await Promise.resolve()
      await Promise.resolve()
    })
    await act(async () => {
      result.current.enqueueTurn({ ...makeTurn('after_skip'), audio_status: 'ready', audio_cache_key: 'after_skip_wav' })
      result.current.notifyAudioReady({ turn_id: first.turn_id, audio_status: 'ready', audio_cache_key: 'skipped_wav' })
      await Promise.resolve()
      await Promise.resolve()
    })
    expect(audioPlayUrls.map((url) => url.split('/').pop())).toEqual(['after_skip_wav'])
    expect(speechSpeakMock).not.toHaveBeenCalled()
    expect(result.current.isAwaitingTts).toBe(false)
  })

  it('recovers a persisted WAV after a missing audio_ready event and continues the next turn in order', async () => {
    const first = makeTurn('missing_event')
    const second = { ...makeTurn('next_turn'), audio_status: 'ready' as const, audio_cache_key: 'next_wav' }
    vi.mocked(api.getRoundtableSession).mockResolvedValue({
      turns: [{ ...first, audio_cache_key: 'recovered_original_wav', audio_status: 'ready' }],
    } as unknown as RoundtableSessionDetailDTO)
    const { result } = renderHook(() => useRoundtableVoicePlayer())
    act(() => {
      result.current.enqueueTurn(first, true)
      result.current.enqueueTurn(second, false)
    })
    await act(async () => { await vi.advanceTimersByTimeAsync(getTtsPendingWaitMs(first.spoken_dialogue.length) + 100) })
    expect(audioPlayUrls.map((url) => url.split('/').pop())).toEqual(['recovered_original_wav', 'next_wav'])
    expect(speechSpeakMock).not.toHaveBeenCalled()
    expect(result.current.activeTurnId).toBeNull()
    expect(result.current.queueCount).toBe(0)
  })

  it('retries a failed reconciliation request without switching voices or skipping the queued turn', async () => {
    const turn = makeTurn('poll_retry')
    vi.mocked(api.getRoundtableSession)
      .mockRejectedValueOnce(new Error('temporary network error'))
      .mockResolvedValue({ turns: [{ ...turn, audio_cache_key: 'retry_poll_wav' }] } as unknown as RoundtableSessionDetailDTO)
    const { result } = renderHook(() => useRoundtableVoicePlayer())
    act(() => result.current.enqueueTurn(turn, true))
    await act(async () => { await vi.advanceTimersByTimeAsync(getTtsPendingWaitMs(turn.spoken_dialogue.length) + 100) })
    expect(result.current.isAwaitingTts).toBe(true)
    expect(audioPlayUrls).toHaveLength(0)
    await act(async () => { await vi.advanceTimersByTimeAsync(TTS_RECOVERY_POLL_MS) })
    expect(audioPlayUrls[0]).toContain('retry_poll_wav')
    expect(speechSpeakMock).not.toHaveBeenCalled()
  })

  it('ignores a late recovery response after the user clears playback', async () => {
    const turn = makeTurn('cancel_poll')
    let resolvePoll!: (detail: RoundtableSessionDetailDTO) => void
    vi.mocked(api.getRoundtableSession).mockImplementation(() => new Promise((resolve) => { resolvePoll = resolve }))
    const { result } = renderHook(() => useRoundtableVoicePlayer())
    act(() => result.current.enqueueTurn(turn, true))
    await act(async () => { await vi.advanceTimersByTimeAsync(getTtsPendingWaitMs(turn.spoken_dialogue.length) + 100) })
    act(() => result.current.clearQueue())
    await act(async () => {
      resolvePoll({ turns: [{ ...turn, audio_cache_key: 'cancelled_wav' }] } as unknown as RoundtableSessionDetailDTO)
      await Promise.resolve()
    })
    expect(audioPlayUrls).toHaveLength(0)
    expect(result.current.activeTurnId).toBeNull()
    expect(vi.getTimerCount()).toBe(0)
  })

  it('retries the same WAV automatically when the browser stalls without ended or error', async () => {
    const instances: StalledAudio[] = []
    class StalledAudio {
      currentTime = 0
      ended = false
      paused = false
      playbackRate = 1
      src: string
      onended: (() => void) | null = null
      onerror: (() => void) | null = null
      constructor(url: string) { this.src = url; audioPlayUrls.push(url); instances.push(this) }
      play() { this.paused = false; return Promise.resolve() }
      pause() { this.paused = true }
    }
    vi.stubGlobal('Audio', StalledAudio)
    const { result } = renderHook(() => useRoundtableVoicePlayer())
    act(() => result.current.enqueueTurn({ ...makeTurn('stalled_wav'), audio_cache_key: 'original_wav', audio_status: 'ready' }))
    await act(async () => { await vi.advanceTimersByTimeAsync(AUDIO_STALL_TIMEOUT_MS) })
    expect(audioPlayUrls.map((url) => url.split('/').pop())).toEqual(['original_wav', 'original_wav'])
    expect(instances[0]?.paused).toBe(true)
    await act(async () => { instances[1]?.onended?.(); await Promise.resolve() })
    expect(result.current.activeTurnId).toBeNull()
    expect(speechSpeakMock).not.toHaveBeenCalled()
    expect(vi.getTimerCount()).toBe(0)
  })

  it('does not restart audio that is progressing or intentionally paused', async () => {
    const instances: ProgressingAudio[] = []
    class ProgressingAudio {
      currentTime = 0
      ended = false
      paused = false
      playbackRate = 1
      src: string
      onended: (() => void) | null = null
      onerror: (() => void) | null = null
      constructor(url: string) { this.src = url; audioPlayUrls.push(url); instances.push(this) }
      play() { this.paused = false; return Promise.resolve() }
      pause() { this.paused = true }
    }
    vi.stubGlobal('Audio', ProgressingAudio)
    const { result } = renderHook(() => useRoundtableVoicePlayer())
    act(() => result.current.enqueueTurn({ ...makeTurn('progress'), audio_cache_key: 'long_wav', audio_status: 'ready' }))
    const instance = instances[0]!
    for (let i = 1; i <= 4; i += 1) {
      await act(async () => { instance.currentTime = i * 10; await vi.advanceTimersByTimeAsync(10000) })
    }
    act(() => result.current.pauseOrResume())
    await act(async () => { await vi.advanceTimersByTimeAsync(AUDIO_STALL_TIMEOUT_MS * 2) })
    expect(audioPlayUrls).toHaveLength(1)
    act(() => result.current.pauseOrResume())
    await act(async () => { instance.onended?.(); await Promise.resolve() })
    expect(speechSpeakMock).not.toHaveBeenCalled()
    expect(result.current.activeTurnId).toBeNull()
  })

  it('stops recovery polling after max attempts without substituting Web Speech and advances to the next ready turn', async () => {
    const first = makeTurn('never_ready')
    const second = { ...makeTurn('next_ready'), audio_status: 'ready' as const, audio_cache_key: 'next_wav' }
    vi.mocked(api.getRoundtableSession).mockResolvedValue({
      turns: [{ ...first, audio_cache_key: null }],
    } as unknown as RoundtableSessionDetailDTO)
    const { result } = renderHook(() => useRoundtableVoicePlayer())
    act(() => {
      result.current.enqueueTurn(first, true)
      result.current.enqueueTurn(second, false)
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(
        getTtsPendingWaitMs(first.spoken_dialogue.length)
        + TTS_RECOVERY_MAX_ATTEMPTS * TTS_RECOVERY_POLL_MS,
      )
    })
    expect(api.getRoundtableSession).toHaveBeenCalledTimes(TTS_RECOVERY_MAX_ATTEMPTS)
    expect(speechSpeakMock).not.toHaveBeenCalled()
    expect(audioPlayUrls.map((url) => url.split('/').pop())).toEqual(['next_wav'])
    expect(result.current.activeTurnId).toBeNull()
    expect(result.current.isAwaitingTts).toBe(false)
    expect(vi.getTimerCount()).toBe(0)
  })

  it('scales TTS wait up to 28000ms for longer deep_youtube turns and resolves immediately on failure notification', async () => {
    const longText = 'การวิเคราะห์เจาะลึกระยะยาวประกอบด้วยปัจจัยด้านมูลค่าและคูเมืองธุรกิจ '.repeat(12)
    expect(getTtsPendingWaitMs(longText.length)).toBeGreaterThan(20000)
    expect(getTtsPendingWaitMs(longText.length)).toBeLessThanOrEqual(28000)

    const { result } = renderHook(() => useRoundtableVoicePlayer())
    const longTurn = { ...makeTurn('turn_long_yt'), spoken_dialogue: longText }

    act(() => {
      result.current.enqueueTurn(longTurn, true)
    })

    // Immediately resolves without waiting 28s if backend reports fallback_web_speech (e.g. offline/429)
    await act(async () => {
      result.current.notifyAudioReady({
        turn_id: 'turn_long_yt',
        audio_status: 'fallback_web_speech',
        audio_cache_key: null,
      })
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(speechSpeakMock).toHaveBeenCalled()
  })

  it('clamps Thai Web Speech pitch to prevent alien distortion, chunks long text, and cancels on chunk timeout', async () => {
    expect(clampWebSpeechPitch(0.86, true)).toBe(0.97)
    expect(clampWebSpeechPitch(1.08, true)).toBe(1.03)
    expect(prepareTextForWebSpeech('ซื้อแบบอ\u0433\u0440\u0435\u0441ซีฟใน $NVDA 67.1%')).toBe(
      'ซื้อแบบอเกรสซีฟใน NVDA 67.1 เปอร์เซ็นต์',
    )

    const longThai = Array.from({ length: 12 }, (_, idx) => `ประโยคที่ ${idx + 1} หุ้นเทคโนโลยีเติบโตสูงมากครับ`).join(' ')
    const chunks = splitTextIntoSpeechChunks(longThai, 180)
    expect(chunks.length).toBeGreaterThan(1)
    expect(chunks.every((c) => c.length <= 180)).toBe(true)

    const { result } = renderHook(() => useRoundtableVoicePlayer())
    const skepticTurn: RoundtableTurnDTO = {
      ...makeTurn('turn_skeptic_chunked'),
      speaker_id: 'skeptic_guru', // default pitch 0.86 must be clamped for Thai Web Speech
      spoken_dialogue: longThai,
    }

    act(() => {
      result.current.enqueueTurn(skepticTurn, false)
    })

    expect(spokenUtterances.length).toBe(1)
    expect(spokenUtterances[0]?.pitch).toBe(0.97)

    // When chunk 1 times out without firing onend, synthesis.cancel() must run before advancing to chunk 2
    await act(async () => {
      vi.advanceTimersByTime(46000)
      await Promise.resolve()
    })
    expect(speechCancelMock).toHaveBeenCalled()
    expect(spokenUtterances.length).toBe(2)
  })

  it('guards pumpQueue against overlapping loops when clearQueue + playTurnNow interrupts waitForTtsIfPending', async () => {
    const { result } = renderHook(() => useRoundtableVoicePlayer())
    const t1 = makeTurn('turn_waiting')
    const t2: RoundtableTurnDTO = {
      ...makeTurn('turn_manual_play'),
      seq: 2,
      audio_status: 'ready',
      audio_cache_key: 'wav_manual_2',
    }

    act(() => {
      result.current.enqueueTurn(t1, true)
    })
    expect(result.current.activeTurnId).toBe('turn_waiting')

    await act(async () => {
      result.current.playTurnNow(t2)
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(speechSpeakMock).not.toHaveBeenCalled()
    expect(audioPlayUrls.filter((u) => u.includes('wav_manual_2'))).toHaveLength(1)
  })

  it('aborts corrupt oversized WAV playback (> max plausible duration) and falls back cleanly to Web Speech', async () => {
    const longDialogue = 'การวิเคราะห์ความเสี่ยงเชิงโครงสร้างและต้นทุนเงินทุนของบริษัท '.repeat(15).trim()
    expect(getMaxPlausibleWavDurationSec(longDialogue.length)).toBeGreaterThan(200)
    expect(getMaxPlausibleWavDurationSec(longDialogue.length)).toBeLessThan(300)

    class CorruptDurationAudio {
      src: string
      playbackRate = 1
      preservesPitch = true
      paused = false
      duration = 655.13
      currentTime = 0
      onloadedmetadata: (() => void) | null = null
      ontimeupdate: (() => void) | null = null
      onended: (() => void) | null = null
      onerror: (() => void) | null = null
      constructor(url: string) {
        this.src = url
        audioPlayUrls.push(url)
      }
      play() {
        return Promise.resolve().then(() => {
          this.onloadedmetadata?.()
        })
      }
      pause() {
        this.paused = true
      }
    }
    vi.stubGlobal('Audio', CorruptDurationAudio)

    const { result } = renderHook(() => useRoundtableVoicePlayer())
    const turn: RoundtableTurnDTO = {
      ...makeTurn('turn_corrupt_wav'),
      spoken_dialogue: longDialogue,
      audio_status: 'ready',
      audio_cache_key: 'wav_corrupt_655s',
    }

    await act(async () => {
      result.current.enqueueTurn(turn, true)
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(audioPlayUrls.some((u) => u.includes('wav_corrupt_655s'))).toBe(true)
    expect(speechSpeakMock).toHaveBeenCalled()
  })

  it('exposes bounded [0, 1] getVoiceEnergy amplitude during speech and resets cleanly on clearQueue', async () => {
    const { result } = renderHook(() => useRoundtableVoicePlayer())
    expect(result.current.getVoiceEnergy()).toBe(0)

    await act(async () => {
      result.current.enqueueTurn(makeTurn('turn_energy'), false)
      await Promise.resolve()
    })

    const activeEnergy = result.current.getVoiceEnergy()
    expect(Number.isFinite(activeEnergy)).toBe(true)
    expect(activeEnergy).toBeGreaterThan(0)
    expect(activeEnergy).toBeLessThanOrEqual(1)

    act(() => {
      result.current.clearQueue()
    })
    expect(result.current.getVoiceEnergy()).toBe(0)
  })
})

