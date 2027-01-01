// State of the system and what the AI costs.
import { request } from './request'
import type {
  AiBudgetDTO,
  AiCostsDTO,
  DataHealthDTO,
  DataProblemCountDTO,
  HarnessTelemetryDTO,
} from './types'

export const systemApi = {
  getHarnessTelemetry: () =>
    request<HarnessTelemetryDTO>('/api/health/harness-telemetry', { cache: 'no-store' }),

  getAiCosts: (month?: string) =>
    request<AiCostsDTO>(`/api/health/ai-costs${month ? `?month=${encodeURIComponent(month)}` : ''}`, { cache: 'no-store' }),

  getAiBudget: () => request<AiBudgetDTO>('/api/health/ai-costs/budget', { cache: 'no-store' }),

  setAiBudget: (usd: number | null) =>
    request<AiBudgetDTO>('/api/health/ai-costs/budget', { method: 'PUT', body: JSON.stringify({ usd }) }),

  getDataHealth: () => request<DataHealthDTO>('/api/health/data', { cache: 'no-store' }),

  getDataProblemCount: () => request<DataProblemCountDTO>('/api/health/data/problems', { cache: 'no-store' }),
}
