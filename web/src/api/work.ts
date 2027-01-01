// Agent jobs, the Kanban board and NotebookLM audio.
import { request } from './request'
import type {
  ActiveAgentStatusDTO,
  JobOutputsDTO,
  JobStatusDTO,
  KanbanCardDTO,
  NotebookLMAvailableSourceDTO,
  NotebookLMGenerateResponse,
  NotebookLMStatusDTO,
} from './types'

export const workApi = {
  listKanbanCards: () => request<KanbanCardDTO[]>('/api/kanban/cards'),

  createKanbanCard: (title: string, flow: string = 'manager', prompt?: string, scope: string = 'both') =>
    request<{ card: KanbanCardDTO; created: boolean }>('/api/kanban/cards', {
      method: 'POST',
      body: JSON.stringify({ title, flow, prompt: prompt ?? null, scope }),
    }),

  updateKanbanCard: (cardId: string, title: string, prompt: string, flow: string, scope: string) =>
    request<KanbanCardDTO>(`/api/kanban/cards/${cardId}`, {
      method: 'PATCH',
      body: JSON.stringify({ title, prompt: prompt || null, flow, scope }),
    }),

  moveKanbanCard: (cardId: string, columnName: string, jobId?: string) =>
    request<KanbanCardDTO>('/api/kanban/move', {
      method: 'PUT',
      body: JSON.stringify({ card_id: cardId, column_name: columnName, job_id: jobId }),
    }),

  deleteKanbanCard: (cardId: string) =>
    request<{ ok: boolean }>(`/api/kanban/cards/${cardId}`, { method: 'DELETE' }),

  toggleCardDiscord: (cardId: string, enabled: boolean) =>
    request<KanbanCardDTO>(`/api/kanban/cards/${cardId}/discord`, {
      method: 'PATCH',
      body: JSON.stringify({ enabled }),
    }),

  dispatchJob: (
    instruction: string,
    cardId?: string,
    flow: string = 'manager',
    scope: string = 'both',
    requireApproval?: boolean
  ) =>
    request<JobStatusDTO>('/api/agents/dispatch', {
      method: 'POST',
      body: JSON.stringify({
        instruction,
        card_id: cardId,
        flow,
        scope,
        ...(requireApproval !== undefined ? { require_approval: requireApproval } : {}),
      }),
    }),

  getJobStatus: (jobId: string) => request<JobStatusDTO>(`/api/agents/jobs/${jobId}`),

  openAgentJobStream: (jobId: string): EventSource =>
    new EventSource(`/api/agents/stream/${encodeURIComponent(jobId)}`),

  getJobOutputs: (jobId: string) => request<JobOutputsDTO>(`/api/agents/jobs/${jobId}/outputs`),

  getActiveAgentStatus: () => request<ActiveAgentStatusDTO>('/api/agents/active'),

  resumeJob: (
    jobId: string,
    approvedNewsLinks: string[] = [],
    approvedYoutubeLinks: string[] = [],
    approvedEventIds?: string[],
    action: 'approve' | 'reject' = 'approve',
  ) =>
    request<JobStatusDTO>(`/api/agents/jobs/${jobId}/resume`, {
      method: 'POST',
      body: JSON.stringify({
        approved_news_links: approvedNewsLinks,
        approved_youtube_links: approvedYoutubeLinks,
        approved_event_ids: approvedEventIds,
        action,
      }),
    }),

  // NotebookLM Audio Overview (การ์ด flow="notebooklm" สร้างเองผ่าน Create Card ปกติ —
  // เลือกไฟล์ Briefing Book ทีหลังใน Drawer)
  getNotebookLMAvailableSources: () =>
    request<NotebookLMAvailableSourceDTO[]>('/api/notebooklm/available-sources'),

  generateNotebookLMAudio: (cardId: string, briefingFilePath?: string) =>
    request<NotebookLMGenerateResponse>('/api/notebooklm/generate', {
      method: 'POST',
      body: JSON.stringify({ card_id: cardId, briefing_file_path: briefingFilePath ?? null }),
    }),

  getNotebookLMStatus: (jobId: string) =>
    request<NotebookLMStatusDTO>(`/api/notebooklm/status/${encodeURIComponent(jobId)}`),
}
