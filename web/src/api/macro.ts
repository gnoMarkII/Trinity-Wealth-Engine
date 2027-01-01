// Economy: dashboard, sectors, news, digests, and the files for NotebookLM.
import { cachedGet, request } from './request'
import type {
  DailyDigestResponseDTO,
  DailyDigestSynthesizeRequestDTO,
  DigestCandidatesResponseDTO,
  DigestReadStateRequestDTO,
  DigestReadStateResponseDTO,
  MacroDashboardDTO,
  MacroNotebookLMExportRequestDTO,
  MacroNotebookLMExportResponseDTO,
  MacroNotebookLMExportStatusDTO,
  SectorRotationHistoryDTO,
  SectorRotationResponseDTO,
  WeeklyDigestResponseDTO,
  WeeklyDigestSynthesizeRequestDTO,
} from './types'

export const macroApi = {
  getMacroDashboard: () => request<MacroDashboardDTO>('/api/macro/dashboard'),
  getSectorRotation: (timeframe: 'daily' | 'weekly' = 'weekly', tail = 12) =>
    request<SectorRotationResponseDTO>(`/api/macro/sector-rotation/latest?timeframe=${timeframe}&tail=${tail}`, { cache: 'no-store' }),
  refreshSectorRotation: (timeframe: 'daily' | 'weekly' = 'weekly', tail = 12) =>
    request<SectorRotationResponseDTO>(`/api/macro/sector-rotation/refresh?timeframe=${timeframe}&tail=${tail}`, { method: 'POST' }),
  getSectorRotationSnapshot: (snapshotId: string, timeframe: 'daily' | 'weekly' = 'weekly', tail = 12) =>
    request<SectorRotationResponseDTO>(`/api/macro/sector-rotation/snapshots/${encodeURIComponent(snapshotId)}?timeframe=${timeframe}&tail=${tail}`, { cache: 'no-store' }),
  getSectorRotationHistory: (snapshotId: string, timeframe: 'daily' | 'weekly', range: '3m' | '6m' | '1y' | '2y') =>
    request<SectorRotationHistoryDTO>(
      `/api/macro/sector-rotation/history?snapshot_id=${encodeURIComponent(snapshotId)}&timeframe=${timeframe}&range=${range}`,
      { cache: 'no-store' },
    ),

  getEconomicCalendar: () =>
    cachedGet<import('./types').EconomicCalendarDTO>('/api/macro/economic-calendar', 300_000),

  getMacroIndicatorSeries: (indicatorId: string, range: '1m' | '3m' | '1y') =>
    request<import('./types').MacroIndicatorSeriesDTO>(
      `/api/macro/indicators/${encodeURIComponent(indicatorId)}/series?range=${range}`
    ),

  getThaiHardData: () =>
    request<import('./types').ThaiHardDataSnapshotDTO>('/api/macro/thailand/hard-data'),

  syncThaiHardData: () =>
    request<import('./types').ThaiHardDataSnapshotDTO>('/api/macro/thailand/hard-data/sync', {
      method: 'POST',
    }),

  recordThaiHardData: (payload: import('./types').ThaiHardDataRecordRequestDTO) =>
    request<import('./types').ThaiHardDataSnapshotDTO>('/api/macro/thailand/hard-data/record', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getNewsFunnelPending: () => request<import('./types').NewsFunnelPendingItem[]>('/api/macro/news_funnel/pending'),

  getNewsFunnelFiltered: () => request<import('./types').NewsFunnelFilteredItem[]>('/api/macro/news_funnel/filtered'),

  exportMacroToNotebookLM: (payload?: MacroNotebookLMExportRequestDTO) =>
    request<MacroNotebookLMExportResponseDTO>('/api/macro/notebooklm/exports', {
      method: 'POST',
      body: JSON.stringify(payload ?? {}),
    }),

  getLatestMacroNotebookLMExport: () =>
    request<MacroNotebookLMExportStatusDTO | null>('/api/macro/notebooklm/exports/latest'),

  getMacroNotebookLMExport: (exportId: string) =>
    request<MacroNotebookLMExportStatusDTO>(`/api/macro/notebooklm/exports/${encodeURIComponent(exportId)}`),

  retryMacroNotebookLMExport: (exportId: string) =>
    request<MacroNotebookLMExportResponseDTO>(`/api/macro/notebooklm/exports/${encodeURIComponent(exportId)}/retry`, {
      method: 'POST',
    }),

  getDigestCandidates: (days: number = 1, forceRefresh: boolean = false, maxAgeHours?: number) =>
    request<DigestCandidatesResponseDTO>(
      `/api/macro/digest/candidates?days=${days}&force_refresh=${forceRefresh}${
        maxAgeHours !== undefined ? `&max_news_age_hours=${maxAgeHours}` : ''
      }`,
      { cache: 'no-store' }
    ),

  getDailyDigest: (date?: string) =>
    request<DailyDigestResponseDTO>(
      `/api/macro/digest/daily${date ? `?date=${encodeURIComponent(date)}` : ''}`,
      { cache: 'no-store' }
    ),

  synthesizeDailyDigest: (payload: DailyDigestSynthesizeRequestDTO) =>
    request<DailyDigestResponseDTO>('/api/macro/digest/daily/synthesize', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  getWeeklyDigest: (date?: string) =>
    request<WeeklyDigestResponseDTO>(
      `/api/macro/digest/weekly${date ? `?date=${encodeURIComponent(date)}` : ''}`,
      { cache: 'no-store' }
    ),

  synthesizeWeeklyDigest: (payload: WeeklyDigestSynthesizeRequestDTO) =>
    request<WeeklyDigestResponseDTO>('/api/macro/digest/weekly/synthesize', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  updateDigestReadState: (payload: DigestReadStateRequestDTO) =>
    request<DigestReadStateResponseDTO>('/api/macro/digest/read-state', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
}
