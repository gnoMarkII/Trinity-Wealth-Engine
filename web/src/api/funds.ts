// Funds and the provident fund.
import { cachedGet, invalidateApiCache, request } from './request'
import type {
  FundCompareRequestDTO,
  FundCompareResponseDTO,
  FundConstituentsDTO,
  FundPerformanceDTO,
  FundSearchItemDTO,
  PvdBulkParseResponseDTO,
  PvdFundSearchItemDTO,
  PvdNotebookLMExportRequestDTO,
  PvdNotebookLMExportResponseDTO,
  PvdNotebookLMExportStatusDTO,
  PvdPlanConfigDTO,
  PvdRecommendRequestDTO,
  PvdRecommendationResponseDTO,
  PvdSeedRequestDTO,
} from './types'

export const fundsApi = {
  invalidateFundApiCache: () => invalidateApiCache('/api/portfolio/funds/'),

  getFundConstituents: (symbol: string, portfolioId?: string, forceRefresh: boolean = false) => {
    const params = new URLSearchParams()
    if (portfolioId) params.set('portfolio_id', portfolioId)
    const qs = params.toString()
    const url = `/api/portfolio/funds/${encodeURIComponent(symbol)}/constituents${qs ? `?${qs}` : ''}`
    return forceRefresh ? request<FundConstituentsDTO>(url) : cachedGet<FundConstituentsDTO>(url, 60_000)
  },

  getFundPerformance: (
    symbol: string,
    timeframe: string = '3Y',
    portfolioId?: string,
    forceRefresh: boolean = false,
    includeBenchmark: boolean = false,
  ) => {
    const params = new URLSearchParams({ timeframe })
    if (portfolioId) params.set('portfolio_id', portfolioId)
    if (includeBenchmark) params.set('include_benchmark', 'true')
    const url = `/api/portfolio/funds/${encodeURIComponent(symbol)}/performance?${params.toString()}`
    return forceRefresh ? request<FundPerformanceDTO>(url) : cachedGet<FundPerformanceDTO>(url, 60_000)
  },

  searchFunds: (q: string, limit: number = 20) => {
    const params = new URLSearchParams({ q, limit: String(limit) })
    return request<FundSearchItemDTO[]>(`/api/portfolio/funds/search?${params.toString()}`)
  },

  compareFunds: (payload: FundCompareRequestDTO) =>
    request<FundCompareResponseDTO>('/api/portfolio/funds/compare', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  analyzePvdUpload: async (pdfFile: File, portfolioId: string, password: string, vestingPercent: number) => {
    const formData = new FormData()
    formData.append('file', pdfFile)
    formData.append('portfolio_id', portfolioId)
    formData.append('vesting_percent', String(vestingPercent))
    if (password !== '') formData.append('password', password)
    const res = await fetch('/api/portfolio/pvd/analyze-upload', {
      method: 'POST',
      body: formData,
      credentials: 'same-origin',
    })
    if (!res.ok) {
      let msg = 'PVD statement analysis failed'
      try {
        const err = await res.json()
        msg = err.detail || msg
      } catch {}
      throw new Error(msg)
    }
    return (await res.json()) as import('./types').PvdAnalyzeResponseDTO
  },

  commitPvdStatement: (payload: {
    scan_id: string
    idempotency_key: string
    portfolio_id: string
    vesting_percent: number
    selected_item_ids?: string[]
  }) =>
    request<import('./types').PvdCommitResponseDTO>('/api/portfolio/pvd/commit', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getPvdDocumentUrl: (archiveId: string, portfolioId: string = 'default') => {
    const params = new URLSearchParams({ portfolio_id: portfolioId })
    return `/api/portfolio/pvd/documents/${encodeURIComponent(archiveId)}?${params.toString()}`
  },

  searchPvdProxyFunds: (query: string, limit: number = 20) => {
    const params = new URLSearchParams({ q: query, limit: String(limit) })
    return request<PvdFundSearchItemDTO[]>(`/api/portfolio/pvd/funds/search?${params.toString()}`)
  },

  getPvdMenu: (portfolioId: string = 'default') =>
    request<PvdPlanConfigDTO>(`/api/portfolio/${encodeURIComponent(portfolioId)}/pvd/menu`),

  savePvdMenu: (payload: PvdPlanConfigDTO, portfolioId: string = 'default') =>
    request<PvdPlanConfigDTO>(`/api/portfolio/${encodeURIComponent(portfolioId)}/pvd/menu`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),

  seedPvdMenu: (payload: PvdSeedRequestDTO = {}, portfolioId: string = 'default') =>
    request<PvdPlanConfigDTO>(`/api/portfolio/${encodeURIComponent(portfolioId)}/pvd/menu/seed`, {
      method: 'POST',
      body: JSON.stringify({ preset: 'both', overwrite: false, ...payload }),
    }),

  bulkParsePvdMenu: (rawText: string, portfolioId: string = 'default') =>
    request<PvdBulkParseResponseDTO>(`/api/portfolio/${encodeURIComponent(portfolioId)}/pvd/menu/bulk-parse`, {
      method: 'POST',
      body: JSON.stringify({ raw_text: rawText }),
    }),

  recommendPvdQuant: (payload: PvdRecommendRequestDTO = {}, portfolioId: string = 'default') =>
    request<PvdRecommendationResponseDTO>(`/api/portfolio/${encodeURIComponent(portfolioId)}/pvd/recommend`, {
      method: 'POST',
      body: JSON.stringify({ force_refresh_ai: false, ...payload }),
    }),

  recommendPvdAiAssisted: (payload: PvdRecommendRequestDTO = {}, portfolioId: string = 'default') =>
    request<PvdRecommendationResponseDTO>(
      `/api/portfolio/${encodeURIComponent(portfolioId)}/pvd/recommend/ai-assisted`,
      {
        method: 'POST',
        body: JSON.stringify({ force_refresh_ai: false, ...payload }),
      },
    ),

  exportPvdToNotebookLM: (portfolioId: string = 'default', payload?: PvdNotebookLMExportRequestDTO) =>
    request<PvdNotebookLMExportResponseDTO>(`/api/portfolio/${encodeURIComponent(portfolioId)}/pvd/notebooklm/exports`, {
      method: 'POST',
      body: JSON.stringify(payload ?? {}),
    }),

  getLatestPvdNotebookLMExport: (portfolioId: string = 'default') =>
    request<PvdNotebookLMExportStatusDTO | null>(
      `/api/portfolio/${encodeURIComponent(portfolioId)}/pvd/notebooklm/exports/latest`,
    ),

  getPvdNotebookLMExport: (exportId: string) =>
    request<PvdNotebookLMExportStatusDTO>(`/api/portfolio/pvd/notebooklm/exports/${encodeURIComponent(exportId)}`),
}
