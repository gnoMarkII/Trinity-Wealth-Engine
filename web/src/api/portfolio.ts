// Portfolios: holdings, trades, cash, goals, watchlist and advice.
import { cachedGet, invalidateApiCache, request } from './request'
import type {
  ActualGoalsResponseDTO,
  ActualPortfolioStateDTO,
  ActualWatchlistStateDTO,
  AppendJournalPayload,
  AssignBucketPayload,
  BatchAssignBucketPayload,
  BatchReassignHoldingsRequestDTO,
  BatchRemoveHoldingsPayload,
  BucketAllocationResponseDTO,
  BucketSimulationDTO,
  CashFlowItemDTO,
  CashFlowPayload,
  ConfirmDividendPayload,
  EditHoldingPayload,
  EditIncomePayload,
  FXRateResponseDTO,
  GoalSimulationDTO,
  HoldingsBucketRecommendationResponseDTO,
  IncomePayload,
  JournalEntryDTO,
  PerformanceSnapshotDTO,
  PortfolioAdvisoryNarrativeDTO,
  PortfolioAdvisoryResponseDTO,
  SimulateBucketsRequestDTO,
  SimulateGoalRequestDTO,
  SyncDividendsResponseDTO,
  TradePayload,
  UpsertAllocationTargetsPayload,
  UpsertGoalPayload,
  UpsertWatchlistItemPayload,
  YearlyReportDTO,
} from './types'

export const portfolioApi = {
  getPortfolioCalendar: (portfolioId: string = 'default') =>
    request<import('./types').PortfolioCalendarDTO>(`/api/portfolio/calendar?portfolio_id=${encodeURIComponent(portfolioId)}`),

  listPortfolios: () => cachedGet<import('./types').PortfolioMetaDTO[]>('/api/portfolio/list', 45_000),

  createPortfolio: (name: string, portfolioId?: string) =>
    request<import('./types').PortfolioMetaDTO>('/api/portfolio/create', {
      method: 'POST',
      body: JSON.stringify({ name, portfolio_id: portfolioId }),
    }),

  deletePortfolio: (portfolioId: string) =>
    request<{ status: string }>(`/api/portfolio/${encodeURIComponent(portfolioId)}`, {
      method: 'DELETE',
    }),

  renamePortfolio: (portfolioId: string, name: string) =>
    request<import('./types').PortfolioMetaDTO>(`/api/portfolio/${encodeURIComponent(portfolioId)}/rename`, {
      method: 'PUT',
      body: JSON.stringify({ name }),
    }),

  getActualPortfolioState: (refreshPrices: boolean = false, fetchFundamentals: boolean = false, portfolioId: string = 'default') => {
    const url = `/api/portfolio/actual/state?refresh_prices=${refreshPrices}&fetch_fundamentals=${fetchFundamentals}&portfolio_id=${encodeURIComponent(portfolioId)}`
    if (refreshPrices || fetchFundamentals) {
      invalidateApiCache('/api/portfolio')
      return request<ActualPortfolioStateDTO>(url)
    }
    return cachedGet<ActualPortfolioStateDTO>(url, 45_000)
  },

  getPortfolioAdvisory: (refreshPrices: boolean = false, portfolioId: string = 'default') => {
    const url = `/api/portfolio/advisory?refresh_prices=${refreshPrices}&portfolio_id=${encodeURIComponent(portfolioId)}`
    if (refreshPrices) {
      invalidateApiCache('/api/portfolio/advisory')
      return request<PortfolioAdvisoryResponseDTO>(url)
    }
    return cachedGet<PortfolioAdvisoryResponseDTO>(url, 45_000)
  },

  synthesizeAdvisoryPlaybook: (forceRefresh: boolean = false, portfolioId: string = 'default') => {
    invalidateApiCache('/api/portfolio/advisory')
    return request<PortfolioAdvisoryNarrativeDTO>('/api/portfolio/advisory/synthesize', {
      method: 'POST',
      body: JSON.stringify({ force_refresh: forceRefresh, portfolio_id: portfolioId }),
    })
  },

  getActualBucketAllocations: (portfolioId: string = 'default') =>
    cachedGet<BucketAllocationResponseDTO>(`/api/portfolio/actual/allocations?portfolio_id=${encodeURIComponent(portfolioId)}`, 45_000),

  getActualWatchlist: (portfolioId: string = 'default') =>
    cachedGet<ActualWatchlistStateDTO>(`/api/portfolio/actual/watchlist?portfolio_id=${encodeURIComponent(portfolioId)}`, 45_000),

  getActualGoals: (portfolioId?: string) => {
    const params = portfolioId ? `?portfolio_id=${encodeURIComponent(portfolioId)}` : ''
    return cachedGet<ActualGoalsResponseDTO>(`/api/portfolio/actual/goals${params}`, 45_000)
  },

  getActualPerformance: (days?: number, portfolioId: string = 'default') => {
    // Without a range the endpoint would answer with its default 30 days; 0 asks for the whole history.
    const params = new URLSearchParams({ portfolio_id: portfolioId, days: (days ?? 0).toString() })
    return cachedGet<PerformanceSnapshotDTO[]>(`/api/portfolio/actual/performance?${params.toString()}`, 45_000)
  },

  /** Not cached: the page asks again until `refreshing` is over. */
  getYearlyReport: (portfolioId: string = 'default') =>
    request<YearlyReportDTO>(`/api/portfolio/actual/yearly?portfolio_id=${encodeURIComponent(portfolioId)}`),

  /** Reads the prices again in the background; `getYearlyReport` tells when it is done. */
  refreshYearlyReport: (portfolioId: string = 'default') =>
    request<YearlyReportDTO>(`/api/portfolio/actual/yearly/refresh?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'POST',
    }),

  getActualJournal: (days: number = 365, keyword?: string, limit: number = 100, portfolioId: string = 'default') => {
    const params = new URLSearchParams({ days: days.toString(), limit: limit.toString(), portfolio_id: portfolioId })
    if (keyword) params.append('keyword', keyword)
    return request<JournalEntryDTO[]>(`/api/portfolio/actual/journal?${params.toString()}`)
  },

  upsertAllocationTargets: (payload: UpsertAllocationTargetsPayload, portfolioId: string) =>
    request<ActualPortfolioStateDTO>(`/api/portfolio/actual/allocations/targets?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),

  assignHoldingBucket: (symbol: string, payload: AssignBucketPayload, portfolioId: string) =>
    request<ActualPortfolioStateDTO>(`/api/portfolio/actual/holdings/${encodeURIComponent(symbol)}/bucket?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),

  batchAssignHoldingBuckets: (payload: BatchAssignBucketPayload, portfolioId: string) =>
    request<ActualPortfolioStateDTO>(`/api/portfolio/actual/holdings/batch-bucket?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),

  recommendHoldingBuckets: (portfolioId: string = 'default') =>
    request<HoldingsBucketRecommendationResponseDTO>(
      `/api/portfolio/actual/holdings/ai-recommend-buckets?portfolio_id=${encodeURIComponent(portfolioId)}`,
      { method: 'POST' }
    ),

  batchReassignHoldingBuckets: (payload: BatchReassignHoldingsRequestDTO, portfolioId: string = 'default') =>
    request<ActualPortfolioStateDTO>(
      `/api/portfolio/actual/holdings/batch-bucket-map?portfolio_id=${encodeURIComponent(portfolioId)}`,
      {
        method: 'PUT',
        body: JSON.stringify(payload),
      }
    ),

  batchRemoveHoldings: (payload: BatchRemoveHoldingsPayload, portfolioId: string) =>
    request<ActualPortfolioStateDTO>(`/api/portfolio/actual/holdings/batch-delete?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  resetPortfolioCleanSlate: (portfolioId: string) =>
    request<ActualPortfolioStateDTO>(`/api/portfolio/actual/reset?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'POST',
    }),

  executeTrade: (payload: TradePayload, portfolioId: string) =>
    request<ActualPortfolioStateDTO>(`/api/portfolio/actual/trade?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  manageCashFlow: (payload: CashFlowPayload, portfolioId: string) =>
    request<ActualPortfolioStateDTO>(`/api/portfolio/actual/cashflow?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  listCashFlows: (portfolioId: string) =>
    request<CashFlowItemDTO[]>(`/api/portfolio/actual/cashflows?portfolio_id=${encodeURIComponent(portfolioId)}`),

  undoCashFlow: (eventId: string, portfolioId: string) =>
    request<ActualPortfolioStateDTO>(`/api/portfolio/actual/cashflows/${encodeURIComponent(eventId)}/undo?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'POST',
    }),

  recordIncome: (payload: IncomePayload, portfolioId: string) =>
    request<ActualPortfolioStateDTO>(`/api/portfolio/actual/income?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  confirmDividend: (payload: ConfirmDividendPayload, portfolioId: string) =>
    request<ActualPortfolioStateDTO>(`/api/portfolio/actual/dividends/confirm?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  setCoopDividendYear: (symbol: string, yearEnd: string, payload: { rate_percent: number; pay_date: string }, portfolioId: string) =>
    request<ActualPortfolioStateDTO>(`/api/portfolio/actual/holdings/${encodeURIComponent(symbol)}/coop-dividends/${yearEnd}?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),

  removeCoopDividendYear: (symbol: string, yearEnd: string, portfolioId: string) =>
    request<ActualPortfolioStateDTO>(`/api/portfolio/actual/holdings/${encodeURIComponent(symbol)}/coop-dividends/${yearEnd}?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'DELETE',
    }),

  editIncome: (incomeId: string, payload: EditIncomePayload, portfolioId: string) =>
    request<ActualPortfolioStateDTO>(`/api/portfolio/actual/income/${encodeURIComponent(incomeId)}?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),

  deleteIncome: (incomeId: string, portfolioId: string) =>
    request<ActualPortfolioStateDTO>(`/api/portfolio/actual/income/${encodeURIComponent(incomeId)}?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'DELETE',
    }),

  editHolding: (symbol: string, payload: EditHoldingPayload, portfolioId: string) =>
    request<ActualPortfolioStateDTO>(`/api/portfolio/actual/holdings/${encodeURIComponent(symbol)}/edit?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),

  removeHolding: (symbol: string, portfolioId: string) =>
    request<ActualPortfolioStateDTO>(`/api/portfolio/actual/holdings/${encodeURIComponent(symbol)}?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'DELETE',
    }),

  upsertWatchlistItem: (symbol: string, payload: UpsertWatchlistItemPayload, portfolioId: string) =>
    request<ActualWatchlistStateDTO>(`/api/portfolio/actual/watchlist/${encodeURIComponent(symbol)}?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),

  removeWatchlistItem: (symbol: string, portfolioId: string) =>
    request<ActualWatchlistStateDTO>(`/api/portfolio/actual/watchlist/${encodeURIComponent(symbol)}?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'DELETE',
    }),

  /** Tries out a plan; nothing is stored. */
  simulateGoal: (payload: SimulateGoalRequestDTO) =>
    request<GoalSimulationDTO>('/api/portfolio/actual/goals/simulate', { method: 'POST', body: JSON.stringify(payload) }),

  /** Tries out bucket shares; nothing is stored. */
  simulateBucketShares: (payload: SimulateBucketsRequestDTO, portfolioId: string) =>
    request<BucketSimulationDTO>(`/api/portfolio/actual/allocations/simulate?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  upsertGoal: (name: string, payload: UpsertGoalPayload) =>
    request<ActualGoalsResponseDTO>(`/api/portfolio/actual/goals/${encodeURIComponent(name)}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),

  removeGoal: (name: string, portfolioId?: string) => {
    const params = portfolioId ? `?portfolio_id=${encodeURIComponent(portfolioId)}` : ''
    return request<ActualGoalsResponseDTO>(`/api/portfolio/actual/goals/${encodeURIComponent(name)}${params}`, {
      method: 'DELETE',
    })
  },

  appendJournal: (payload: AppendJournalPayload, portfolioId: string) =>
    request<JournalEntryDTO[]>(`/api/portfolio/actual/journal?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getTransactions: (portfolioId: string = 'default', symbol?: string) => {
    const params = new URLSearchParams()
    params.set('portfolio_id', portfolioId)
    if (symbol) params.set('symbol', symbol)
    return request<import('./types').TransactionListResponseDTO>(`/api/portfolio/actual/transactions?${params.toString()}`)
  },

  updateTransactionNote: (txId: string, notes: string, portfolioId: string = 'default') =>
    request<import('./types').TransactionItemDTO>(`/api/portfolio/actual/transactions/${encodeURIComponent(txId)}/note?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'PATCH',
      body: JSON.stringify({ notes }),
    }),

  editTransaction: (txId: string, payload: import('./types').EditTransactionPayload, portfolioId: string = 'default') =>
    request<import('./types').ActualPortfolioStateDTO>(`/api/portfolio/actual/transactions/${encodeURIComponent(txId)}?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),

  voidTransaction: (txId: string, portfolioId: string = 'default') =>
    request<import('./types').ActualPortfolioStateDTO>(`/api/portfolio/actual/transactions/${encodeURIComponent(txId)}/void?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'POST',
    }),

  // 503 when no live/historical rate is available: the caller must ask the user to type one.
  getFxRate: (date?: string) => {
    const params = new URLSearchParams()
    if (date) params.set('date', date)
    return request<FXRateResponseDTO>(`/api/portfolio/actual/fx-rate?${params.toString()}`)
  },

  syncDividends: (portfolioId: string = 'default') =>
    request<SyncDividendsResponseDTO>(`/api/portfolio/actual/sync-dividends?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'POST',
    }),
}
