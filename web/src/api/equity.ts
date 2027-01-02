// One stock: accounts, notes, insiders, earnings calls, theses, and the files for NotebookLM.
import { cachedGet, request } from './request'
import type {
  CatalystExceptionDTO,
  EnterFigureRequestDTO,
  EquityNotebookLMExportRequestDTO,
  EquityNotebookLMExportResponseDTO,
  EquityNotebookLMExportStatusDTO,
  EventPresetItemDTO,
  EventStudyRequestDTO,
  EventStudyResponseDTO,
  PositionReviewResponseDTO,
  RuleReadingDTO,
  ThesisClaimDTO,
  VariantPerceptionSnapshotDTO,
} from './types'

export const equityApi = {
  getEquityLatest: () => cachedGet<import('./types').EquitySummaryDTO[]>('/api/equity/latest', 30_000),

  getEquityDetail: (ticker: string) => cachedGet<import('./types').EquityDetailDTO>(`/api/equity/${encodeURIComponent(ticker)}`, 60_000),

  getEquityNews: (ticker: string) => cachedGet<import('./types').EquityNewsDTO>(`/api/equity/${encodeURIComponent(ticker)}/news`, 45_000),

  getEquityNotes: (ticker: string) => cachedGet<import('./types').EquityNotesDTO>(`/api/equity/${encodeURIComponent(ticker)}/notes`, 60_000),

  getEquityNoteContent: (relPath: string) => cachedGet<import('./types').EquityNoteContentDTO>(`/api/equity/notes/content?rel_path=${encodeURIComponent(relPath)}`, 120_000),

  getEquityOHLCV: (ticker: string, range: string = '6mo', interval: string = '1d', signal?: AbortSignal) =>
    cachedGet<import('./types').OHLCVResponseDTO>(
      `/api/equity/${encodeURIComponent(ticker)}/ohlcv?range=${encodeURIComponent(range)}&interval=${encodeURIComponent(interval)}`,
      60_000,
      { signal }
    ),

  getValuationTargets: (ticker: string, signal?: AbortSignal) =>
    cachedGet<import('./types').ValuationTargetsDTO>(
      `/api/equity/${encodeURIComponent(ticker)}/valuation-targets`,
      60_000,
      { signal }
    ),

  getInsiderFilings: (ticker: string, range: string = '1y', interval: string = '1d', signal?: AbortSignal) =>
    cachedGet<import('./types').InsiderFilingsResponseDTO>(
      `/api/equity/${encodeURIComponent(ticker)}/insider-filings?range=${encodeURIComponent(range)}&interval=${encodeURIComponent(interval)}`,
      60_000,
      { signal }
    ),

  getAnalystContext: (ticker: string, signal?: AbortSignal) =>
    cachedGet<import('./types').AnalystContextDTO>(
      `/api/equity/${encodeURIComponent(ticker)}/analyst-context`,
      60_000,
      { signal }
    ),

  getCompanyProfile: (ticker: string, signal?: AbortSignal) =>
    cachedGet<import('./types').CompanyProfileDTO>(`/api/equity/${encodeURIComponent(ticker)}/company-profile`, 60_000, { signal }),

  getMarginCycle: (ticker: string, signal?: AbortSignal) =>
    cachedGet<import('./types').MarginCycleDTO>(`/api/equity/${encodeURIComponent(ticker)}/margin-cycle`, 60_000, { signal }),

  getEquityFinancials: (ticker: string, market?: 'US' | 'TH', forceRefresh = false, signal?: AbortSignal) => {
    const params = new URLSearchParams({ force_refresh: String(forceRefresh) })
    if (market) params.set('market', market)
    const url = `/api/equity/${encodeURIComponent(ticker)}/financials?${params.toString()}`
    if (forceRefresh) {
      return request<import('./types').FinancialStatementsDTO>(url, { signal })
    }
    return cachedGet<import('./types').FinancialStatementsDTO>(url, 60_000, { signal })
  },

  summarizeEarningsCall: (ticker: string, period: string, transcript: string, signal?: AbortSignal) =>
    request<import('./types').EarningsCallSummarizeResponse>(
      `/api/equity/${encodeURIComponent(ticker)}/earnings-call/summarize`,
      {
        method: 'POST',
        body: JSON.stringify({ period, transcript }),
        signal,
      }
    ),

  getEarningsCallRun: (ticker: string, runId: string, signal?: AbortSignal) =>
    request<import('./types').EarningsCallRunResponse>(
      `/api/equity/${encodeURIComponent(ticker)}/earnings-call/runs/${encodeURIComponent(runId)}`,
      { signal }
    ),

  retryEarningsCallRun: (ticker: string, runId: string, signal?: AbortSignal) =>
    request<import('./types').EarningsCallRunResponse>(
      `/api/equity/${encodeURIComponent(ticker)}/earnings-call/runs/${encodeURIComponent(runId)}/retry`,
      {
        method: 'POST',
        signal,
      }
    ),

  getEarningsCalls: (ticker: string, signal?: AbortSignal) =>
    request<import('./types').EarningsCallListResponse>(
      `/api/equity/${encodeURIComponent(ticker)}/earnings-calls`,
      { signal }
    ),

  getPromiseLedger: (ticker: string, signal?: AbortSignal) =>
    request<import('./types').PromiseSyncResponseDTO>(
      `/api/equity/${encodeURIComponent(ticker)}/earnings-call/ledger`,
      { signal }
    ),

  syncPromiseLedger: (ticker: string, forceRefresh: boolean = false, limitCalls: number = 8, signal?: AbortSignal) =>
    request<import('./types').PromiseSyncResponseDTO>(
      `/api/equity/${encodeURIComponent(ticker)}/earnings-call/sync?force_refresh=${forceRefresh}&limit_calls=${limitCalls}`,
      { method: 'POST', signal }
    ),

  getEarningsBridge: (ticker: string, period?: string, signal?: AbortSignal) =>
    request<import('./types').EarningsBridgeDTO>(
      `/api/equity/${encodeURIComponent(ticker)}/earnings-bridge${period ? `?period=${encodeURIComponent(period)}` : ''}`,
      { signal }
    ),

  exportEquityToNotebookLM: (ticker: string, payload?: EquityNotebookLMExportRequestDTO) =>
    request<EquityNotebookLMExportResponseDTO>(`/api/equity/${encodeURIComponent(ticker)}/notebooklm/exports`, {
      method: 'POST',
      body: JSON.stringify(payload ?? {}),
    }),

  getLatestEquityNotebookLMExport: (ticker: string, market: string = 'US') =>
    request<EquityNotebookLMExportStatusDTO | null>(
      `/api/equity/${encodeURIComponent(ticker)}/notebooklm/exports/latest?market=${encodeURIComponent(market)}`
    ),

  getEquityNotebookLMExport: (exportId: string) =>
    request<EquityNotebookLMExportStatusDTO>(`/api/equity/notebooklm/exports/${encodeURIComponent(exportId)}`),

  retryEquityNotebookLMExport: (exportId: string) =>
    request<EquityNotebookLMExportResponseDTO>(`/api/equity/notebooklm/exports/${encodeURIComponent(exportId)}/retry`, {
      method: 'POST',
    }),

  getEventStudyPresets: () =>
    request<EventPresetItemDTO[]>('/api/equity/event-study/presets'),

  postEventStudy: (ticker: string, payload: EventStudyRequestDTO) =>
    request<EventStudyResponseDTO>(`/api/equity/${encodeURIComponent(ticker)}/event-study`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getPositionReview: (ticker: string, market: string = 'US', portfolioId: string = 'default') => {
    const params = new URLSearchParams()
    if (market) params.set('market', market)
    if (portfolioId) params.set('portfolio_id', portfolioId)
    return request<PositionReviewResponseDTO>(
      `/api/equity/${encodeURIComponent(ticker)}/position-review?${params.toString()}`
    )
  },

  reviewCatalystException: (exceptionId: string, humanAssessment: string) =>
    request<CatalystExceptionDTO>(`/api/thesis/catalyst-exceptions/${encodeURIComponent(exceptionId)}/review`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ human_assessment: humanAssessment }),
    }),

  getVariantPerception: (ticker: string, period: string = '2026Q2', metricName: string = 'revenue', reported?: string) => {
    // The endpoint rejects a request without the reported result (422); with nothing to compare there is no snapshot.
    if (!reported || !reported.trim()) return Promise.resolve<VariantPerceptionSnapshotDTO | null>(null)
    const params = new URLSearchParams({ period, metric_name: metricName, reported })
    return request<VariantPerceptionSnapshotDTO>(`/api/equity/${encodeURIComponent(ticker)}/variant-perception?${params.toString()}`, { cache: 'no-store' })
  },

  getActiveThesis: (ticker: string) =>
    request<ThesisClaimDTO | null>(`/api/thesis/${encodeURIComponent(ticker)}`, { cache: 'no-store' }),

  getThesisReadings: (ticker: string) =>
    request<RuleReadingDTO[]>(`/api/thesis/${encodeURIComponent(ticker)}/readings`, { cache: 'no-store' }),

  enterThesisFigure: (ticker: string, figure: EnterFigureRequestDTO) =>
    request<RuleReadingDTO[]>(`/api/thesis/${encodeURIComponent(ticker)}/figures`, {
      method: 'POST',
      body: JSON.stringify(figure),
    }),
}
