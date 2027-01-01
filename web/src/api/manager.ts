// Talks with the advisor, morning review and sandbox.
import { request } from './request'
import type {
  AdvisorChatMessageDTO,
  AdvisorSessionDTO,
  HermesSyncStatusDTO,
  MorningReviewPacketDTO,
  PMSignoffRequestDTO,
  PMSignoffResponseDTO,
  SandboxStateSnapshotDTO,
} from './types'

export const managerApi = {
  listAdvisorSessions: (limit: number = 30) =>
    request<AdvisorSessionDTO[]>(`/api/manager/sessions?limit=${limit}`, { cache: 'no-store' }),

  createAdvisorSession: (title?: string) =>
    request<AdvisorSessionDTO>('/api/manager/sessions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: title || 'บทสนทนาใหม่' }),
    }),

  getAdvisorMessages: (sessionId: string) =>
    request<AdvisorChatMessageDTO[]>(`/api/manager/sessions/${encodeURIComponent(sessionId)}/messages`, { cache: 'no-store' }),

  getSandboxState: () =>
    request<SandboxStateSnapshotDTO>('/api/manager/sandbox/state', { cache: 'no-store' }),

  getHermesSyncStatus: () =>
    request<HermesSyncStatusDTO>('/api/manager/hermes/sync-status', { cache: 'no-store' }),

  triggerHermesSync: () =>
    request<{ success: boolean; output: string }>('/api/manager/hermes/sync', { method: 'POST' }),

  promoteSandboxSkill: (skillName: string) =>
    request<{ success: boolean; message: string }>(
      `/api/manager/sandbox/skills/${encodeURIComponent(skillName)}/promote`,
      { method: 'POST' }
    ),

  getMorningReviewToday: (portfolioId: string = 'default') =>
    request<MorningReviewPacketDTO>(`/api/manager/pm-review/today?portfolio_id=${encodeURIComponent(portfolioId)}`, { cache: 'no-store' }),

  signOffMorningReview: (req: PMSignoffRequestDTO) =>
    request<PMSignoffResponseDTO>('/api/manager/pm-review/sign-off', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
    }),
}

export async function streamAdvisorChat(
  sessionId: string,
  message: string,
  contextRefs: string[],
  onDelta: (delta: string) => void,
  onDone: (donePayload?: { message_id?: string; citations?: string[] }) => void,
  onError: (err: string) => void,
  signal?: AbortSignal,
  onJobDispatched?: (job: { job_id: string; ticker: string; job_type: string }) => void,
  onEvolutionNotice?: (evo: { event: string; target: string; summary: string }) => void,
  onToolActivity?: (activity: { tool: string; status: string; detail?: string }) => void,
): Promise<void> {
  let doneCalled = false
  let lastDonePayload: { message_id?: string; citations?: string[] } | undefined = undefined
  const notifyDone = (payload?: { message_id?: string; citations?: string[] }) => {
    if (!doneCalled) {
      doneCalled = true
      onDone(payload || lastDonePayload)
    }
  }

  try {
    const res = await fetch(`/api/manager/sessions/${encodeURIComponent(sessionId)}/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message, context_refs: contextRefs }),
      signal,
    })
    if (!res.ok) {
      onError(`HTTP error: ${res.status}`)
      return
    }
    const reader = res.body?.getReader()
    if (!reader) {
      onError('ReadableStream not supported')
      return
    }
    const decoder = new TextDecoder()
    let buffer = ''
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split('\n\n')
      buffer = lines.pop() || ''
      for (const block of lines) {
        if (!block.trim()) continue
        const eventMatch = block.match(/event:\s*([^\n]+)/)
        const dataMatch = block.match(/data:\s*([^\n]+)/)
        const eventType = (eventMatch && eventMatch[1]) ? eventMatch[1].trim() : ''
        const dataStr = (dataMatch && dataMatch[1]) ? dataMatch[1].trim() : ''
        if (eventType === 'text_delta') {
          try {
            const parsed = JSON.parse(dataStr)
            if (parsed.delta) onDelta(parsed.delta)
          } catch {}
        } else if (eventType === 'tool_activity') {
          try {
            const parsed = JSON.parse(dataStr)
            onToolActivity?.(parsed)
          } catch {}
        } else if (eventType === 'evolution_notice') {
          try {
            const parsed = JSON.parse(dataStr)
            onEvolutionNotice?.(parsed)
          } catch {}
        } else if (eventType === 'job_dispatched') {
          try {
            const parsed = JSON.parse(dataStr)
            onJobDispatched?.(parsed)
          } catch {}
        } else if (eventType === 'done') {
          try {
            lastDonePayload = JSON.parse(dataStr)
          } catch {}
          notifyDone(lastDonePayload)
        } else if (eventType === 'error') {
          try {
            const parsed = JSON.parse(dataStr)
            onError(parsed.error || 'Stream error')
          } catch {
            onError('Stream error')
          }
        }
      }
    }
    notifyDone()
  } catch (err: unknown) {
    if (!(err instanceof Error && err.name === 'AbortError')) {
      onError(err instanceof Error ? err.message : 'Network error')
    }
  }
}
