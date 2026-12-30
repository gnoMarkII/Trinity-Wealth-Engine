import type {
  NetWorthDTO,
  BucketSimulationDTO,
  GoalSimulationDTO,
  SimulateBucketsRequestDTO,
  SimulateGoalRequestDTO,
  FinancialStressResponseDTO,
  MetalsCotResponseDTO,
  GlobalPolicyRatesResponseDTO,
  NasdaqConsensusResponseDTO,
  ThaiYieldCurveResponseDTO,
  ThaiPublicDebtResponseDTO,
  HarnessTelemetryDTO,
  AiBudgetDTO,
  AiCostsDTO,
  DataHealthDTO,
  DataProblemCountDTO,
  DigestCandidatesResponseDTO,
  DailyDigestResponseDTO,
  DailyDigestSynthesizeRequestDTO,
  WeeklyDigestResponseDTO,
  WeeklyDigestSynthesizeRequestDTO,
  DigestReadStateRequestDTO,
  DigestReadStateResponseDTO,
  AdvisorSessionDTO,
  AdvisorChatMessageDTO,
  SandboxStateSnapshotDTO,
  HermesSyncStatusDTO,
  MorningReviewPacketDTO,
  PMSignoffRequestDTO,
  PMSignoffResponseDTO,
  MacroVintageWalkResponseDTO,
  FactorExposureSnapshotDTO,
  ThesisClaimDTO,
  RuleReadingDTO,
  EnterFigureRequestDTO,
  ActiveAgentStatusDTO,
  JobOutputsDTO,
  JobStatusDTO,
  KanbanCardDTO,
  MacroDashboardDTO,
  SectorRotationResponseDTO,
  SectorRotationHistoryDTO,
  ActualPortfolioStateDTO,
  BucketAllocationResponseDTO,
  ActualWatchlistStateDTO,
  ActualGoalsResponseDTO,
  PerformanceSnapshotDTO,
  YearlyReportDTO,
  JournalEntryDTO,
  UpsertAllocationTargetsPayload,
  AssignBucketPayload,
  BatchAssignBucketPayload,
  BatchReassignHoldingsRequestDTO,
  HoldingsBucketRecommendationResponseDTO,
  BatchRemoveHoldingsPayload,
  TradePayload,
  CashFlowItemDTO,
  CashFlowPayload,
  IncomePayload,
  EditHoldingPayload,
  ConfirmDividendPayload,
  EditIncomePayload,
  UpsertWatchlistItemPayload,
  UpsertGoalPayload,
  AppendJournalPayload,
  NotebookLMAvailableSourceDTO,
  NotebookLMGenerateResponse,
  NotebookLMStatusDTO,
  FXRateResponseDTO,
  SyncDividendsResponseDTO,
  MacroNotebookLMExportRequestDTO,
  MacroNotebookLMExportResponseDTO,
  MacroNotebookLMExportStatusDTO,
  EquityNotebookLMExportRequestDTO,
  EquityNotebookLMExportResponseDTO,
  EquityNotebookLMExportStatusDTO,
  PvdNotebookLMExportRequestDTO,
  PvdNotebookLMExportResponseDTO,
  PvdNotebookLMExportStatusDTO,
  SessionResponseDTO,
  StartSessionRequestDTO,
  RecordAnswerRequestDTO,
  AdvanceQuestionRequestDTO,
  ClarificationRequestDTO,
  GeneratedQuestionDTO,
  InterviewConfigDTO,
  SummaryResponseDTO,
  ReviewClaimRequestDTO,
  ConfirmEssenceRequestDTO,
  ConfirmationResponseDTO,
  ConfirmedEssenceDTO,
  FinancialContextDTO,
  UpdateFinancialContextRequestDTO,
  AxisDraftDTO,
  UpdateAxisDraftRequestDTO,
  ConfirmAxisRequestDTO,
  ConfirmedAxisDTO,
  BucketPlanDraftDTO,
  UpdateBucketPlanRequestDTO,
  ApplyBucketPlanRequestDTO,
  AllocationPreviewDTO,
  AllocationApplyReceiptDTO,
  PortfolioAdvisoryResponseDTO,
  PortfolioAdvisoryNarrativeDTO,
  FundConstituentsDTO,
  PortfolioLookThroughReportDTO,
  EventPresetItemDTO,
  EventStudyRequestDTO,
  EventStudyResponseDTO,
  PositionReviewResponseDTO,
  CatalystExceptionDTO,
  VariantPerceptionSnapshotDTO,
  EstimateRecordDTO,
  TaskRouteRecordDTO,
  RoutineStatusReportDTO,
  RoundtableSessionSummaryDTO,
  RoundtableSessionDetailDTO,
  CreateRoundtableSessionRequestDTO,
  InterjectRequestDTO,
  RoundtableInterjectResponseDTO,
  SaveToVaultResponseDTO,
  RoundtableDispatchPrerequisiteResponseDTO,
  RoundtableTurnDTO,
  DistilledDecisionPlaybookDTO,
  AudioStatusType,
  GuruPersonaDTO,
  CoreGuruIdType,
  RoundtableGuruConfigCatalogDTO,
  UpdateGuruPersonaInputDTO,
  VoicePreviewRequestDTO,
  VoicePreviewResponseDTO,
  PvdPlanConfigDTO,
  PvdFundSearchItemDTO,
  PvdBulkParseResponseDTO,
  PvdSeedRequestDTO,
  PvdRecommendRequestDTO,
  PvdRecommendationResponseDTO,
  FundPerformanceDTO,
  FundSearchItemDTO,
  FundCompareRequestDTO,
  FundCompareResponseDTO,
} from './types'

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

let unauthorizedHandler: (() => void) | null = null

export function setUnauthorizedHandler(handler: (() => void) | null): void {
  unauthorizedHandler = handler
}

interface CacheEntry<T = unknown> {
  data: T
  timestamp: number
  ttlMs: number
}

export const apiCache = new Map<string, CacheEntry>()
export const inFlightGet = new Map<string, Promise<unknown>>()

const isTestMode =
  typeof import.meta !== 'undefined' && import.meta.env?.MODE === 'test'

export function invalidateApiCache(pathPrefix?: string): void {
  if (!pathPrefix) {
    apiCache.clear()
    return
  }
  for (const key of apiCache.keys()) {
    if (key.startsWith(pathPrefix)) {
      apiCache.delete(key)
    }
  }
}

export async function cachedGet<T>(
  path: string,
  ttlMs: number = 45_000,
  init?: RequestInit,
  forceCacheInTest = false
): Promise<T> {
  if ((isTestMode && !forceCacheInTest) || init?.cache === 'no-store') {
    return request<T>(path, init)
  }

  const now = Date.now()
  const hit = apiCache.get(path)
  if (hit && now - hit.timestamp < hit.ttlMs) {
    return hit.data as T
  }

  if (!init?.signal) {
    const existing = inFlightGet.get(path)
    if (existing) {
      return existing as Promise<T>
    }
  }

  const promise = request<T>(path, init)
    .then((data) => {
      apiCache.set(path, { data, timestamp: Date.now(), ttlMs })
      return data
    })
    .finally(() => {
      inFlightGet.delete(path)
    })

  if (!init?.signal) {
    inFlightGet.set(path, promise)
  }
  return promise
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const method = (init?.method ?? 'GET').toUpperCase()
  let res: Response
  try {
    res = await fetch(path, {
      ...init,
      credentials: 'include',
      headers: {
        'Content-Type': 'application/json',
        ...(init?.headers ?? {}),
      },
    })
  } catch (err) {
    // fetch reports an unreachable server as a TypeError; a cancelled request is not one
    if (err instanceof TypeError) {
      throw new Error('ติดต่อเซิร์ฟเวอร์ไม่ได้ กรุณาตรวจว่าระบบหลังบ้านเปิดอยู่ แล้วลองใหม่', { cause: err })
    }
    throw err
  }
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      detail = body.detail ?? detail
    } catch {
      // ignore — ไม่มี JSON body
    }
    if (res.status === 401 && path !== '/api/auth/login') {
      unauthorizedHandler?.()
    }
    throw new ApiError(res.status, detail)
  }
  // Trying something out stores nothing, so what was read before is still right.
  if (method !== 'GET' && !/\/simulate(\?|$)/.test(path)) {
    invalidateApiCache()
  }
  // An order that was only taken in (202) has no body either
  if (res.status === 204 || res.headers?.get('content-length') === '0') return undefined as T
  return (await res.json()) as T
}

export const api = {
  login: (password: string) =>
    request<{ ok: boolean }>('/api/auth/login', {
      method: 'POST',
      body: JSON.stringify({ password }),
    }),

  logout: () => request<{ ok: boolean }>('/api/auth/logout', { method: 'POST' }),

  me: () => request<{ authenticated: boolean }>('/api/auth/me'),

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

  prefetchEquityTicker: (ticker: string) => {
    if (!ticker) return
    void api.getEquityDetail(ticker).catch(() => {})
    void api.getEquityNews(ticker).catch(() => {})
  },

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






  getPortfolioCalendar: (portfolioId: string = 'default') =>
    request<import('./types').PortfolioCalendarDTO>(`/api/portfolio/calendar?portfolio_id=${encodeURIComponent(portfolioId)}`),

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

  deleteNewsFunnelPending: (eventId: string) =>
    request<{ ok: boolean; remaining_count: number }>(`/api/macro/news_funnel/pending/${encodeURIComponent(eventId)}`, {
      method: 'DELETE',
    }),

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

  // ---------------------------------------------------------
  // Actual Portfolio Hub Endpoints (Phase 1 & Multi-Portfolio)
  // ---------------------------------------------------------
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

  getPortfolioLookThrough: (portfolioId: string = 'default') =>
    cachedGet<PortfolioLookThroughReportDTO>(`/api/portfolio/${encodeURIComponent(portfolioId)}/look-through`, 45_000),

  getActualBucketAllocations: (portfolioId: string = 'default') =>
    cachedGet<BucketAllocationResponseDTO>(`/api/portfolio/actual/allocations?portfolio_id=${encodeURIComponent(portfolioId)}`, 45_000),

  getScreenerRanking: (recipe: import('./types').ScreenerRecipe, sector?: string) => {
    const params = new URLSearchParams({ recipe })
    if (sector) params.set('sector', sector)
    return request<import('./types').ScreenerRankingDTO>(`/api/screener/us?${params.toString()}`)
  },

  getFundHeldRanking: (recipe: import('./types').ScreenerRecipe, sector: string | undefined, portfolioId: string) => {
    const params = new URLSearchParams({ recipe, portfolio_id: portfolioId })
    if (sector) params.set('sector', sector)
    return request<import('./types').FundHeldRankingDTO>(`/api/screener/us/fund-held?${params.toString()}`)
  },

  getStockBuzz: () => request<import('./types').StockBuzzDTO>('/api/screener/us/buzz'),

  refreshScreener: () => request<{ started: boolean }>('/api/screener/us/refresh', { method: 'POST' }),

  getArena: () => request<import('./types').ArenaOverviewDTO>('/api/arena'),

  getArenaContestant: (id: string) =>
    request<import('./types').ArenaContestantDTO>(`/api/arena/contestants/${encodeURIComponent(id)}`),

  getArenaTalk: (round: number) => request<import('./types').ArenaTalkDTO>(`/api/arena/rounds/${round}/talk`),

  getArenaHistory: () => request<import('./types').ArenaHistoryDTO>('/api/arena/history'),

  getArenaTrail: (season: number, round: number, who: string) =>
    request<import('./types').ArenaTrailDTO>(`/api/arena/history/${season}/rounds/${round}/${encodeURIComponent(who)}`),

  getArenaStockTrail: (season: number, who: string, symbol: string) =>
    request<import('./types').ArenaStockTrailDTO>(`/api/arena/history/${season}/stocks/${encodeURIComponent(who)}/${encodeURIComponent(symbol)}`),

  getArenaEvents: () => request<import('./types').ArenaEventsDTO>('/api/arena/events'),

  getArenaCalendar: (month?: string) =>
    request<import('./types').ArenaCalendarDTO>(`/api/arena/calendar${month ? `?month=${month}` : ''}`),

  seeToArenaData: (wish: import('./types').ArenaReadinessRequest) =>
    request<void>('/api/arena/readiness', { method: 'POST', body: JSON.stringify(wish) }),

  runArena: () => request<void>('/api/arena/run', { method: 'POST' }),

  getArenaReview: () => request<import('./types').ArenaReviewDTO>('/api/arena/review'),

  announceArenaNews: (news: { title: string; detail: string; link: string }) =>
    request<import('./types').ArenaNewsDTO>('/api/arena/events', { method: 'POST', body: JSON.stringify(news) }),

  guessArenaRound: (guess: import('./types').ArenaGuessRequest) =>
    request<import('./types').ArenaGuessedDTO>('/api/arena/predictions', { method: 'POST', body: JSON.stringify(guess) }),

  startArenaSeason: (practice: boolean) =>
    request<import('./types').ArenaStartedDTO>('/api/arena/season', { method: 'POST', body: JSON.stringify({ practice }) }),

  stopArenaSeason: () => request<void>('/api/arena/season/stop', { method: 'POST' }),

  settleArenaStock: (settlement: { symbol: string; price: string; source: string }) =>
    request<import('./types').ArenaSettlementDTO>('/api/arena/settlements', { method: 'POST', body: JSON.stringify(settlement) }),

  getScreenerPortfolioFit: (symbols: string[], portfolioId: string) => {
    const params = new URLSearchParams({ symbols: symbols.join(','), portfolio_id: portfolioId })
    return request<import('./types').PortfolioFitDTO>(`/api/screener/us/portfolio-fit?${params.toString()}`)
  },

  getScreenerWatchlistChanges: (portfolioId: string) =>
    request<import('./types').WatchlistChangesDTO>(`/api/screener/us/watchlist-changes?portfolio_id=${encodeURIComponent(portfolioId)}`),

  checkScreenerAccounts: (symbol: string) =>
    request<import('./types').AccountsCheckDTO>(`/api/screener/us/${encodeURIComponent(symbol)}/verify`),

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

  triggerPerformanceSnapshot: (refreshPrices: boolean = false, portfolioId: string = 'default') =>
    request<PerformanceSnapshotDTO[]>(`/api/portfolio/actual/performance/snapshot?refresh_prices=${refreshPrices}&portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'POST',
    }),

  triggerPerformanceSnapshotAll: (refreshPrices: boolean = false) =>
    request<Record<string, string>>(`/api/portfolio/actual/performance/snapshot-all?refresh_prices=${refreshPrices}`, {
      method: 'POST',
    }),

  getActualJournal: (days: number = 365, keyword?: string, limit: number = 100, portfolioId: string = 'default') => {
    const params = new URLSearchParams({ days: days.toString(), limit: limit.toString(), portfolio_id: portfolioId })
    if (keyword) params.append('keyword', keyword)
    return request<JournalEntryDTO[]>(`/api/portfolio/actual/journal?${params.toString()}`)
  },

  // ---------------------------------------------------------
  // Actual Portfolio Hub Mutation Endpoints (Phase 2.1 & 2.2)
  // ---------------------------------------------------------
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

  getNetWorth: () => request<NetWorthDTO>('/api/net-worth'),

  addNetWorthItem: (payload: { kind: 'asset' | 'debt'; name: string; category: string; amount_thb: number; day: string }) =>
    request<NetWorthDTO>('/api/net-worth/items', { method: 'POST', body: JSON.stringify(payload) }),

  addNetWorthGold: (name: string, goldBaht: number) =>
    request<NetWorthDTO>('/api/net-worth/gold', { method: 'POST', body: JSON.stringify({ name, gold_baht: goldBaht }) }),

  setNetWorthGold: (itemId: string, goldBaht: number) =>
    request<NetWorthDTO>(`/api/net-worth/items/${itemId}/gold`, { method: 'PUT', body: JSON.stringify({ gold_baht: goldBaht }) }),

  describeNetWorthItem: (itemId: string, payload: { name: string; category: string }) =>
    request<NetWorthDTO>(`/api/net-worth/items/${itemId}`, { method: 'PUT', body: JSON.stringify(payload) }),

  /** A null day opens the item again. */
  closeNetWorthItem: (itemId: string, day: string | null) =>
    request<NetWorthDTO>(`/api/net-worth/items/${itemId}/closed`, { method: 'PUT', body: JSON.stringify({ closed_on: day }) }),

  deleteNetWorthItem: (itemId: string) => request<NetWorthDTO>(`/api/net-worth/items/${itemId}`, { method: 'DELETE' }),

  setNetWorthAmount: (itemId: string, day: string, amount: number) =>
    request<NetWorthDTO>(`/api/net-worth/items/${itemId}/amounts/${day}`, { method: 'PUT', body: JSON.stringify({ amount_thb: amount }) }),

  removeNetWorthAmount: (itemId: string, day: string) =>
    request<NetWorthDTO>(`/api/net-worth/items/${itemId}/amounts/${day}`, { method: 'DELETE' }),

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

  deleteTransaction: (txId: string, _payload?: import('./types').DeleteTransactionPayload, portfolioId: string = 'default') => {
    // Void strictly replaces delete
    return request<import('./types').ActualPortfolioStateDTO>(`/api/portfolio/actual/transactions/${encodeURIComponent(txId)}/void?portfolio_id=${encodeURIComponent(portfolioId)}`, {
      method: 'POST',
    })
  },

  getDimeEmails: (query?: string, limit?: number) => {
    const params = new URLSearchParams()
    if (query) params.set('query', query)
    if (limit) params.set('limit', String(limit))
    return request<import('./types').DimeEmailListResponseDTO>(`/api/portfolio/dime/emails?${params.toString()}`)
  },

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

  scanDimeEmail: (messageId: string, attachmentId: string, password?: string) =>
    request<import('./types').DimeScanResponseDTO>('/api/portfolio/dime/scan/email', {
      method: 'POST',
      body: JSON.stringify({ message_id: messageId, attachment_id: attachmentId, password }),
    }),

  scanDimeUpload: async (pdfFile: File, password?: string) => {
    const formData = new FormData()
    formData.append('pdf_file', pdfFile)
    if (password) formData.append('password', password)
    const res = await fetch('/api/portfolio/dime/scan/upload', {
      method: 'POST',
      body: formData,
      credentials: 'same-origin',
    })
    if (!res.ok) {
      let msg = 'Upload failed'
      try {
        const err = await res.json()
        msg = err.detail || msg
      } catch {}
      throw new Error(msg)
    }
    return (await res.json()) as import('./types').DimeScanResponseDTO
  },

  getStagedDimeTrades: (scanId: string) =>
    request<import('./types').DimeScanResponseDTO>(`/api/portfolio/dime/staged/${encodeURIComponent(scanId)}`),

  commitDimeTrades: (scanId: string, portfolioId: string = 'default', selectedItemIds?: string[]) =>
    request<import('./types').DimeCommitResponseDTO>(`/api/portfolio/dime/commit/${encodeURIComponent(scanId)}`, {
      method: 'POST',
      body: JSON.stringify({ portfolio_id: portfolioId, selected_item_ids: selectedItemIds }),
    }),

  fetchDimePdfBlob: async (messageId: string, attachmentId: string, password?: string, decrypt: boolean = true): Promise<Blob> => {
    const res = await fetch('/api/portfolio/dime/pdf', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message_id: messageId, attachment_id: attachmentId, password: password || null, decrypt }),
      credentials: 'same-origin',
    })
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: Failed to load PDF`)
    }
    return res.blob()
  },

  getDimePdfText: (messageId: string, attachmentId: string, password?: string) =>
    request<import('./types').DimePdfTextResponseDTO>('/api/portfolio/dime/pdf-text', {
      method: 'POST',
      body: JSON.stringify({ message_id: messageId, attachment_id: attachmentId, password: password || null }),
    }),

  streamBatchDimeSync: async (
    payload: { password?: string; force_rescan?: boolean; portfolio_id?: string },
    callbacks: {
      onProgress?: (data: import('./types').DimeBatchScanProgressEvent) => void
      onWarning?: (data: import('./types').DimeBatchScanWarningEvent) => void
      onComplete?: (data: import('./types').DimeBatchScanCompleteEvent) => void
      onError?: (err: Error) => void
    },
    signal?: AbortSignal
  ) => {
    const res = await fetch('/api/portfolio/dime/scan/batch-stream', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
      credentials: 'same-origin',
      signal,
    })

    if (!res.ok) {
      let msg = 'Sync failed'
      try {
        const err = await res.json()
        msg = err.detail || msg
      } catch {}
      throw new Error(msg)
    }

    if (!res.body) {
      throw new Error('ReadableStream not supported')
    }

    const reader = res.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''

    try {
      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        buffer += decoder.decode(value, { stream: true })
        const blocks = buffer.split('\n\n')
        buffer = blocks.pop() || ''

        for (const block of blocks) {
          if (!block.trim() || block.startsWith(':')) continue // Ignore keep-alive heartbeats

          let eventType = 'message'
          let eventDataStr = ''

          const lines = block.split('\n')
          for (const line of lines) {
            if (line.startsWith('event:')) {
              eventType = line.replace('event:', '').trim()
            } else if (line.startsWith('data:')) {
              eventDataStr += line.replace('data:', '').trim()
            }
          }

          if (!eventDataStr) continue

          try {
            const data = JSON.parse(eventDataStr)
            if (eventType === 'progress') {
              callbacks.onProgress?.(data)
            } else if (eventType === 'warning') {
              callbacks.onWarning?.(data)
            } else if (eventType === 'complete') {
              callbacks.onComplete?.(data)
            } else if (eventType === 'error') {
              callbacks.onError?.(new Error(data.detail || 'Sync encountered an error'))
            }
          } catch (err) {
            console.error('Failed to parse SSE event:', err, block)
          }
        }
      }
    } finally {
      reader.releaseLock()
    }
  },

  getWealthXEmails: (query?: string, limit?: number) => {
    const params = new URLSearchParams()
    if (query) params.set('query', query)
    if (limit) params.set('limit', String(limit))
    return request<import('./types').WealthXEmailListResponseDTO>(`/api/portfolio/wealthx/emails?${params.toString()}`)
  },

  scanWealthXEmail: (messageId: string, attachmentId: string, password?: string) =>
    request<import('./types').WealthXScanResponseDTO>('/api/portfolio/wealthx/scan/email', {
      method: 'POST',
      body: JSON.stringify({ message_id: messageId, attachment_id: attachmentId, password }),
    }),

  scanWealthXUpload: async (pdfFile: File, password?: string) => {
    const formData = new FormData()
    formData.append('pdf_file', pdfFile)
    if (password) formData.append('password', password)
    const res = await fetch('/api/portfolio/wealthx/scan/upload', {
      method: 'POST',
      body: formData,
      credentials: 'same-origin',
    })
    if (!res.ok) {
      let msg = 'Upload failed'
      try {
        const err = await res.json()
        msg = err.detail || msg
      } catch {}
      throw new Error(msg)
    }
    return (await res.json()) as import('./types').WealthXScanResponseDTO
  },

  getStagedWealthXTrades: (scanId: string) =>
    request<import('./types').WealthXScanResponseDTO>(`/api/portfolio/wealthx/staged/${encodeURIComponent(scanId)}`),

  commitWealthXTrades: (scanId: string, portfolioId: string = 'default', selectedItemIds?: string[]) =>
    request<import('./types').WealthXCommitResponseDTO>(`/api/portfolio/wealthx/commit/${encodeURIComponent(scanId)}`, {
      method: 'POST',
      body: JSON.stringify({ portfolio_id: portfolioId, selected_item_ids: selectedItemIds }),
    }),

  fetchWealthXPdfBlob: async (messageId: string, attachmentId: string, password?: string, decrypt: boolean = true): Promise<Blob> => {
    const res = await fetch('/api/portfolio/wealthx/pdf', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message_id: messageId, attachment_id: attachmentId, password: password || null, decrypt }),
      credentials: 'same-origin',
    })
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: Failed to load PDF`)
    }
    return res.blob()
  },

  getWealthXPdfText: (messageId: string, attachmentId: string, password?: string) =>
    request<import('./types').WealthXPdfTextResponseDTO>('/api/portfolio/wealthx/pdf-text', {
      method: 'POST',
      body: JSON.stringify({ message_id: messageId, attachment_id: attachmentId, password: password || null }),
    }),

  streamBatchWealthXSync: async (
    payload: { password?: string; force_rescan?: boolean; portfolio_id?: string },
    callbacks: {
      onProgress?: (data: import('./types').WealthXBatchScanProgressEvent) => void
      onWarning?: (data: import('./types').WealthXBatchScanWarningEvent) => void
      onComplete?: (data: import('./types').WealthXBatchScanCompleteEvent) => void
      onError?: (err: Error) => void
    },
    signal?: AbortSignal
  ) => {
    const res = await fetch('/api/portfolio/wealthx/scan/batch-stream', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
      credentials: 'same-origin',
      signal,
    })

    if (!res.ok) {
      let msg = 'Sync failed'
      try {
        const err = await res.json()
        msg = err.detail || msg
      } catch {}
      throw new Error(msg)
    }

    if (!res.body) {
      throw new Error('ReadableStream not supported')
    }

    const reader = res.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''

    try {
      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n\n')
        buffer = lines.pop() || ''

        for (const block of lines) {
          if (!block.trim()) continue
          let eventType = 'message'
          let dataStr = ''

          for (const line of block.split('\n')) {
            if (line.startsWith('event: ')) {
              eventType = line.replace('event: ', '').trim()
            } else if (line.startsWith('data: ')) {
              dataStr = line.replace('data: ', '').trim()
            }
          }

          if (!dataStr) continue
          try {
            const data = JSON.parse(dataStr)
            if (eventType === 'progress') {
              callbacks.onProgress?.(data)
            } else if (eventType === 'warning') {
              callbacks.onWarning?.(data)
            } else if (eventType === 'complete') {
              callbacks.onComplete?.(data)
            } else if (eventType === 'error') {
              callbacks.onError?.(new Error(data.detail || 'Sync encountered an error'))
            }
          } catch (err) {
            console.error('Failed to parse SSE event:', err, block)
          }
        }
      }
    } finally {
      reader.releaseLock()
    }
  },

  getScbEmails: (query?: string, limit?: number) => {
    const params = new URLSearchParams()
    if (query) params.set('query', query)
    if (limit) params.set('limit', String(limit))
    return request<import('./types').SCBAMEmailListResponseDTO>(`/api/portfolio/scb/emails?${params.toString()}`)
  },

  scanScbEmail: (messageId: string, portfolioId: string = 'default') =>
    request<import('./types').SCBAMScanResponseDTO>('/api/portfolio/scb/scan/email', {
      method: 'POST',
      body: JSON.stringify({ message_id: messageId, portfolio_id: portfolioId }),
    }),

  getStagedScbTrades: (scanId: string) =>
    request<import('./types').SCBAMScanResponseDTO>(`/api/portfolio/scb/staged/${encodeURIComponent(scanId)}`),

  commitScbTrades: (scanId: string, portfolioId: string = 'default', selectedItemIds?: string[]) =>
    request<import('./types').SCBAMCommitResponseDTO>(`/api/portfolio/scb/commit/${encodeURIComponent(scanId)}`, {
      method: 'POST',
      body: JSON.stringify({ portfolio_id: portfolioId, selected_item_ids: selectedItemIds }),
    }),

  getScbEmailHtmlUrl: (messageId: string) => {
    return `/api/portfolio/scb/emails/${encodeURIComponent(messageId)}/html`
  },

  streamBatchScbSync: async (
    payload: { portfolio_id?: string; since_date?: string; limit?: number },
    callbacks: {
      onProgress?: (data: import('./types').SCBAMBatchScanProgressEvent) => void
      onWarning?: (data: import('./types').SCBAMBatchScanWarningEvent) => void
      onComplete?: (data: import('./types').SCBAMBatchScanCompleteEvent) => void
      onError?: (err: Error) => void
    },
    signal?: AbortSignal
  ) => {
    const res = await fetch('/api/portfolio/scb/scan/batch-stream', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
      credentials: 'same-origin',
      signal,
    })

    if (!res.ok) {
      let msg = 'Sync failed'
      try {
        const err = await res.json()
        msg = err.detail || msg
      } catch {}
      throw new Error(msg)
    }

    if (!res.body) {
      throw new Error('ReadableStream not supported')
    }

    const reader = res.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''

    try {
      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n\n')
        buffer = lines.pop() || ''

        for (const block of lines) {
          if (!block.trim() || block.startsWith(':')) continue
          let eventType = 'message'
          let dataStr = ''

          for (const line of block.split('\n')) {
            if (line.startsWith('event:')) {
              eventType = line.replace('event:', '').trim()
            } else if (line.startsWith('data:')) {
              dataStr = line.replace('data:', '').trim()
            }
          }

          if (!dataStr) continue
          try {
            const data = JSON.parse(dataStr)
            if (eventType === 'progress') {
              callbacks.onProgress?.(data)
            } else if (eventType === 'warning') {
              callbacks.onWarning?.(data)
            } else if (eventType === 'complete') {
              callbacks.onComplete?.(data)
            } else if (eventType === 'error') {
              callbacks.onError?.(new Error(data.message || data.detail || 'Sync encountered an error'))
            }
          } catch (err) {
            console.error('Failed to parse SSE event:', err, block)
          }
        }
      }
    } finally {
      reader.releaseLock()
    }
  },

  getArrGoldEmails: (query?: string, limit?: number) => {
    const params = new URLSearchParams()
    if (query) params.set('query', query)
    if (limit) params.set('limit', String(limit))
    return request<import('./types').ArrGoldEmailListResponseDTO>(`/api/portfolio/arr-gold/emails?${params.toString()}`)
  },

  scanArrGoldEmail: (messageId: string, attachmentId?: string, subject?: string) =>
    request<import('./types').ArrGoldScanResponseDTO>('/api/portfolio/arr-gold/scan/email', {
      method: 'POST',
      body: JSON.stringify({ message_id: messageId, attachment_id: attachmentId, subject }),
    }),

  getStagedArrGoldTrades: (scanId: string) =>
    request<import('./types').ArrGoldScanResponseDTO>(`/api/portfolio/arr-gold/staged/${encodeURIComponent(scanId)}`),

  commitArrGoldTrades: (scanId: string, portfolioId: string = 'default', selectedItemIds?: string[]) =>
    request<import('./types').ArrGoldCommitResponseDTO>(`/api/portfolio/arr-gold/commit/${encodeURIComponent(scanId)}`, {
      method: 'POST',
      body: JSON.stringify({ portfolio_id: portfolioId, selected_item_ids: selectedItemIds }),
    }),

  streamBatchArrGoldSync: async (
    payload: { portfolio_id?: string; force_rescan?: boolean },
    callbacks: {
      onProgress?: (data: { message?: string; current?: number; total?: number; percent?: number; subject?: string }) => void
      onWarning?: (data: { type?: string; message?: string; subject?: string }) => void
      onComplete?: (data: { message?: string; total?: number; imported?: number }) => void
      onError?: (err: Error) => void
    },
    signal?: AbortSignal
  ) => {
    const res = await fetch('/api/portfolio/arr-gold/scan/batch-stream', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
      credentials: 'same-origin',
      signal,
    })

    if (!res.ok) {
      let msg = 'Sync failed'
      try {
        const err = await res.json()
        msg = err.detail || msg
      } catch {}
      throw new Error(msg)
    }

    if (!res.body) {
      throw new Error('ReadableStream not supported')
    }

    const reader = res.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''

    try {
      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n\n')
        buffer = lines.pop() || ''

        for (const block of lines) {
          if (!block.trim() || block.startsWith(':')) continue
          let eventType = 'message'
          let dataStr = ''

          for (const line of block.split('\n')) {
            if (line.startsWith('event:')) {
              eventType = line.replace('event:', '').trim()
            } else if (line.startsWith('data:')) {
              dataStr = line.replace('data:', '').trim()
            }
          }

          if (!dataStr) continue
          try {
            const data = JSON.parse(dataStr)
            if (eventType === 'progress') {
              callbacks.onProgress?.(data)
            } else if (eventType === 'warning') {
              callbacks.onWarning?.(data)
            } else if (eventType === 'complete') {
              callbacks.onComplete?.(data)
            } else if (eventType === 'error') {
              callbacks.onError?.(new Error(data.message || data.detail || 'Sync encountered an error'))
            }
          } catch (err) {
            console.error('Failed to parse SSE event:', err, block)
          }
        }
      }
    } finally {
      reader.releaseLock()
    }
  },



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

  // ---------------------------------------------------------
  // NotebookLM Audio Overview (การ์ด flow="notebooklm" สร้างเองผ่าน Create Card ปกติ —
  // เลือกไฟล์ Briefing Book ทีหลังใน Drawer)
  // ---------------------------------------------------------
  getNotebookLMAvailableSources: () =>
    request<NotebookLMAvailableSourceDTO[]>('/api/notebooklm/available-sources'),

  generateNotebookLMAudio: (cardId: string, briefingFilePath?: string) =>
    request<NotebookLMGenerateResponse>('/api/notebooklm/generate', {
      method: 'POST',
      body: JSON.stringify({ card_id: cardId, briefing_file_path: briefingFilePath ?? null }),
    }),

  getNotebookLMStatus: (jobId: string) =>
    request<NotebookLMStatusDTO>(`/api/notebooklm/status/${encodeURIComponent(jobId)}`),

  // ---------------------------------------------------------
  // Terminal V2 Institutional Market Intelligence (Phase 1, 2, 3)
  // ---------------------------------------------------------
  getFinancialStress: () =>
    cachedGet<FinancialStressResponseDTO>('/api/v2/market/macro/financial-stress', 60_000),

  getMetalsCot: (commodity: string = 'gold') =>
    cachedGet<MetalsCotResponseDTO>(`/api/v2/market/commodities/metals/cot?commodity=${encodeURIComponent(commodity)}`, 60_000),

  getGlobalPolicyRates: () =>
    cachedGet<GlobalPolicyRatesResponseDTO>('/api/v2/market/macro/global-policy-rates', 60_000),

  getNasdaqConsensus: (symbol: string) =>
    cachedGet<NasdaqConsensusResponseDTO>(`/api/v2/market/equity/consensus/${encodeURIComponent(symbol)}`, 60_000),

  getOptionsChain: (symbol: string, expiry?: string) => {
    const params = expiry ? `?expiry=${encodeURIComponent(expiry)}` : ''
    return cachedGet<import('./types').OptionsChainResponseDTO>(
      `/api/v2/market/equity/options/${encodeURIComponent(symbol)}${params}`,
      60_000
    )
  },

  getOptionsMaxPain: (symbol: string, expiry?: string) => {
    const params = expiry ? `?expiry=${encodeURIComponent(expiry)}` : ''
    return cachedGet<import('./types').OptionsMaxPainResponseDTO>(
      `/api/v2/market/equity/max-pain/${encodeURIComponent(symbol)}${params}`,
      60_000
    )
  },

  // ---------------------------------------------------------
  // Terminal V2 Phase 4 Endpoints (Non-Crypto)
  // ---------------------------------------------------------
  getCommodityVolatility: (symbol?: string) => {
    const params = symbol ? `?symbol=${encodeURIComponent(symbol)}` : ''
    return cachedGet<import('./types').CommodityVolSnapshotDTO[]>(
      `/api/v2/market/commodities/volatility${params}`,
      60_000
    )
  },

  getTreasuryAuctionDemand: (securityType: string, securityTerm: string) =>
    cachedGet<import('./types').AuctionDemandSnapshotDTO>(
      `/api/v2/market/macro/treasury/auction-demand?security_type=${encodeURIComponent(securityType)}&security_term=${encodeURIComponent(securityTerm)}`,
      60_000
    ),

  getSecFinancials: (symbol: string) =>
    cachedGet<import('./types').SecCompanyFactsSnapshotDTO>(
      `/api/v2/market/equity/sec/financials/${encodeURIComponent(symbol)}`,
      60_000
    ),

  getSecInsiderTrades: (symbol: string, limit: number = 20) =>
    cachedGet<import('./types').SecInsiderTradeSnapshotDTO>(
      `/api/v2/market/equity/sec/insider-trades/${encodeURIComponent(symbol)}?limit=${limit}`,
      60_000
    ),

  getEquityNewsDiscovery: (symbol: string, limit: number = 15, signal?: AbortSignal) =>
    cachedGet<import('./types').NewsDiscoverySnapshotDTO>(
      `/api/v2/market/equity/news/${encodeURIComponent(symbol)}?limit=${limit}`,
      60_000,
      { signal }
    ),

  getNationalDebt: (limit: number = 30) =>
    cachedGet<import('./types').UsNationalDebtDTO[]>(
      `/api/v2/market/macro/treasury/debt?limit=${limit}`,
      60_000
    ),

  // ---------------------------------------------------------
  // Terminal V2 Thailand & Rates Radar
  // ---------------------------------------------------------
  getThaiInvestorFlow: (market: string = 'SET') =>
    cachedGet<import('./types').ThaiFundFlowDTO>(
      `/api/v2/market/thailand/flow?market=${encodeURIComponent(market)}`,
      60_000
    ),

  getThaiRetailGold: () =>
    cachedGet<import('./types').ThaiRetailGoldDTO>('/api/v2/market/thailand/gold', 60_000),

  getThaiMarketValuation: (market: string = 'SET') =>
    cachedGet<import('./types').MarketValuationDTO>(
      `/api/v2/market/thailand/valuation?market=${encodeURIComponent(market)}`,
      60_000
    ),

  getThaiMarketBreadth: (market: string = 'SET') =>
    cachedGet<import('./types').MarketBreadthDTO>(
      `/api/v2/market/thailand/breadth?market=${encodeURIComponent(market)}`,
      60_000
    ),

  getTreasuryYieldCurve: (month?: string) => {
    const params = month ? `?month=${encodeURIComponent(month)}` : ''
    return cachedGet<import('./types').TreasuryYieldCurveDTO>(
      `/api/v2/market/macro/treasury/yield-curve${params}`,
      60_000
    )
  },

  getCryptoMacroLiquidity: () =>
    cachedGet<import('./types').CryptoMacroLiquidityDTO>(
      '/api/v2/market/macro/crypto-liquidity',
      60_000
    ),

  getStablecoinSupply: () =>
    cachedGet<import('./types').StablecoinSupplyDTO>(
      '/api/v2/market/crypto/stablecoins',
      60_000
    ),

  // ---------------------------------------------------------
  // Macro NotebookLM Research Companion Export
  // ---------------------------------------------------------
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

  // ---------------------------------------------------------
  // Equity NotebookLM Research Companion Export
  // ---------------------------------------------------------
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

  // ---------------------------------------------------------
  // PVD Allocation NotebookLM Research Companion Export
  // ---------------------------------------------------------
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

  retryPvdNotebookLMExport: (exportId: string) =>
    request<PvdNotebookLMExportResponseDTO>(
      `/api/portfolio/pvd/notebooklm/exports/${encodeURIComponent(exportId)}/retry`,
      {
        method: 'POST',
      },
    ),

  // ---------------------------------------------------------
  // Investor Essence & Investment Axis (Milestones 1-3)
  // ---------------------------------------------------------
  getInterviewConfig: () =>
    request<InterviewConfigDTO>('/api/investor/essence/interview-config'),

  startEssenceSession: (payload?: StartSessionRequestDTO) =>
    request<SessionResponseDTO>('/api/investor/essence/sessions', {
      method: 'POST',
      body: JSON.stringify(payload ?? {}),
    }),

  resetPrinciples: (portfolioId?: string) =>
    request<{ ok: boolean; message: string }>(
      portfolioId
        ? `/api/investor/reset-principles?portfolio_id=${encodeURIComponent(portfolioId)}`
        : '/api/investor/reset-principles',
      { method: 'POST' },
    ),

  getCurrentEssenceSession: (scope: string = 'workspace') =>
    request<SessionResponseDTO>(`/api/investor/essence/sessions/current?scope=${encodeURIComponent(scope)}`),

  getEssenceSession: (sessionId: string) =>
    request<SessionResponseDTO>(`/api/investor/essence/sessions/${encodeURIComponent(sessionId)}`),

  recordEssenceAnswer: (sessionId: string, questionId: string, payload: RecordAnswerRequestDTO) =>
    request<SessionResponseDTO>(
      `/api/investor/essence/sessions/${encodeURIComponent(sessionId)}/answers/${encodeURIComponent(questionId)}`,
      {
        method: 'PUT',
        body: JSON.stringify(payload),
      },
    ),

  advanceEssenceQuestion: (sessionId: string, payload?: AdvanceQuestionRequestDTO) =>
    request<SessionResponseDTO>(
      `/api/investor/essence/sessions/${encodeURIComponent(sessionId)}/next-question`,
      {
        method: 'POST',
        body: JSON.stringify(payload ?? {}),
      },
    ),

  summarizeEssence: (sessionId: string, payload?: { expected_revision?: number | null; prompt_version?: string }) =>
    request<SummaryResponseDTO>(
      `/api/investor/essence/sessions/${encodeURIComponent(sessionId)}/summarize`,
      {
        method: 'POST',
        body: JSON.stringify(payload ?? {}),
      },
    ),

  getEssenceSummary: (sessionId: string) =>
    request<SummaryResponseDTO>(`/api/investor/essence/sessions/${encodeURIComponent(sessionId)}/summary`),

  requestClarification: (sessionId: string, payload: ClarificationRequestDTO) =>
    request<GeneratedQuestionDTO>(
      `/api/investor/essence/sessions/${encodeURIComponent(sessionId)}/clarification`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
    ),

  reviewEssenceClaim: (sessionId: string, claimId: string, payload: ReviewClaimRequestDTO) =>
    request<SummaryResponseDTO>(
      `/api/investor/essence/sessions/${encodeURIComponent(sessionId)}/summary/claims/${encodeURIComponent(claimId)}`,
      {
        method: 'PUT',
        body: JSON.stringify(payload),
      },
    ),

  confirmEssence: (sessionId: string, payload: ConfirmEssenceRequestDTO) =>
    request<ConfirmationResponseDTO>(
      `/api/investor/essence/sessions/${encodeURIComponent(sessionId)}/confirm`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
    ),

  getCurrentConfirmedEssence: () =>
    request<ConfirmedEssenceDTO>('/api/investor/essence/current'),

  getFinancialContext: (portfolioId: string) =>
    request<FinancialContextDTO>(`/api/investor/financial-context?portfolio_id=${encodeURIComponent(portfolioId)}`),

  updateFinancialContext: (portfolioId: string, payload: UpdateFinancialContextRequestDTO) =>
    request<FinancialContextDTO>(
      `/api/investor/financial-context?portfolio_id=${encodeURIComponent(portfolioId)}`,
      {
        method: 'PUT',
        body: JSON.stringify(payload),
      },
    ),

  syncFinancialContextFromGoals: (portfolioId: string) =>
    request<FinancialContextDTO>(
      `/api/investor/financial-context/sync-goals?portfolio_id=${encodeURIComponent(portfolioId)}`,
      {
        method: 'POST',
      },
    ),

  createAxisDraft: (portfolioId: string, promptVersion: string = '1.0') =>
    request<AxisDraftDTO>('/api/investor/investment-axis/drafts', {
      method: 'POST',
      body: JSON.stringify({ portfolio_id: portfolioId, prompt_version: promptVersion }),
    }),

  getLatestAxisDraft: (portfolioId: string) =>
    request<AxisDraftDTO | null>(
      `/api/investor/investment-axis/drafts/latest?portfolio_id=${encodeURIComponent(portfolioId)}`,
    ),

  getAxisDraft: (draftId: string) =>
    request<AxisDraftDTO>(`/api/investor/investment-axis/drafts/${encodeURIComponent(draftId)}`),

  updateAxisDraft: (draftId: string, payload: UpdateAxisDraftRequestDTO) =>
    request<AxisDraftDTO>(
      `/api/investor/investment-axis/drafts/${encodeURIComponent(draftId)}`,
      {
        method: 'PUT',
        body: JSON.stringify(payload),
      },
    ),

  confirmInvestmentAxis: (draftId: string, payload?: ConfirmAxisRequestDTO) =>
    request<ConfirmationResponseDTO>(
      `/api/investor/investment-axis/drafts/${encodeURIComponent(draftId)}/confirm`,
      {
        method: 'POST',
        body: JSON.stringify(payload ?? {}),
      },
    ),

  getCurrentConfirmedAxis: (portfolioId: string) =>
    request<ConfirmedAxisDTO>(`/api/investor/investment-axis/current?portfolio_id=${encodeURIComponent(portfolioId)}`),

  createBucketPlan: (portfolioId: string, promptVersion: string = '1.0') =>
    request<BucketPlanDraftDTO>('/api/investor/bucket-plans', {
      method: 'POST',
      body: JSON.stringify({ portfolio_id: portfolioId, prompt_version: promptVersion }),
    }),

  getLatestBucketPlan: (portfolioId: string) =>
    request<BucketPlanDraftDTO | null>(
      `/api/investor/bucket-plans/latest?portfolio_id=${encodeURIComponent(portfolioId)}`,
    ),

  getBucketPlan: (draftId: string) =>
    request<BucketPlanDraftDTO>(`/api/investor/bucket-plans/${encodeURIComponent(draftId)}`),

  updateBucketPlan: (draftId: string, payload: UpdateBucketPlanRequestDTO) =>
    request<BucketPlanDraftDTO>(
      `/api/investor/bucket-plans/${encodeURIComponent(draftId)}`,
      {
        method: 'PUT',
        body: JSON.stringify(payload),
      },
    ),

  previewBucketPlan: (draftId: string) =>
    request<AllocationPreviewDTO>(`/api/investor/bucket-plans/${encodeURIComponent(draftId)}/preview`),

  applyBucketPlan: (draftId: string, req?: string | ApplyBucketPlanRequestDTO) => {
    const payload = typeof req === 'string' ? { idempotency_key: req } : req || {}
    return request<AllocationApplyReceiptDTO>(
      `/api/investor/bucket-plans/${encodeURIComponent(draftId)}/apply`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
    )
  },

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

  pinSandboxSkill: (skillName: string, pinned: boolean = true) =>
    request<{ success: boolean; pinned: boolean; message: string }>(
      `/api/manager/sandbox/skills/${encodeURIComponent(skillName)}/pin`,
      { method: 'POST', body: JSON.stringify({ pinned }) }
    ),

  restoreSandboxSkill: (skillName: string) =>
    request<{ success: boolean; message: string }>(
      `/api/manager/sandbox/skills/${encodeURIComponent(skillName)}/restore`,
      { method: 'POST' }
    ),

  getMorningReviewToday: (portfolioId: string = 'default') =>
    request<MorningReviewPacketDTO>(`/api/manager/pm-review/today?portfolio_id=${encodeURIComponent(portfolioId)}`, { cache: 'no-store' }),

  getMacroVintageWalk: (cutoffDate?: string) => {
    const qs = cutoffDate ? `?cutoff_date=${encodeURIComponent(cutoffDate)}` : ''
    return request<MacroVintageWalkResponseDTO>(`/api/macro/vintage-walk${qs}`, { cache: 'no-store' })
  },

  getFactorExposure: (portfolioId: string = 'default') =>
    request<FactorExposureSnapshotDTO>(`/api/portfolio/factor-exposure?portfolio_id=${encodeURIComponent(portfolioId)}`, { cache: 'no-store' }),

  getCatalystExceptions: () =>
    request<CatalystExceptionDTO[]>('/api/thesis/catalyst-exceptions', { cache: 'no-store' }),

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

  getEstimatesLedger: (ticker: string) =>
    request<EstimateRecordDTO[]>(`/api/equity/${encodeURIComponent(ticker)}/estimates-ledger`, { cache: 'no-store' }),

  routeTaskGovernance: (payload: { task_id: string; task_description: string; work_shape: string; has_authoritative_calculator?: boolean; touches_capital_or_policy?: boolean; contains_mnpi_risk?: boolean }) =>
    request<TaskRouteRecordDTO>('/api/governance/route-task', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  getRoutineStatus: (targetDate?: string) => {
    const qs = targetDate ? `?target_date=${encodeURIComponent(targetDate)}` : ''
    return request<RoutineStatusReportDTO>(`/api/resilience/routine-status${qs}`, { cache: 'no-store' })
  },

  signOffMorningReview: (req: PMSignoffRequestDTO) =>
    request<PMSignoffResponseDTO>('/api/manager/pm-review/sign-off', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
    }),

  getMorningReviewHistory: (limit: number = 30) =>
    request<PMSignoffResponseDTO[]>(`/api/manager/pm-review/history?limit=${limit}`, { cache: 'no-store' }),

  getActiveThesis: (ticker: string) =>
    request<ThesisClaimDTO | null>(`/api/thesis/${encodeURIComponent(ticker)}`, { cache: 'no-store' }),

  getThesisReadings: (ticker: string) =>
    request<RuleReadingDTO[]>(`/api/thesis/${encodeURIComponent(ticker)}/readings`, { cache: 'no-store' }),

  enterThesisFigure: (ticker: string, figure: EnterFigureRequestDTO) =>
    request<RuleReadingDTO[]>(`/api/thesis/${encodeURIComponent(ticker)}/figures`, {
      method: 'POST',
      body: JSON.stringify(figure),
    }),

  getThesisAsOf: (ticker: string, asOfUtc: string) =>
    request<ThesisClaimDTO | null>(`/api/thesis/${encodeURIComponent(ticker)}/as-of?as_of_utc=${encodeURIComponent(asOfUtc)}`, { cache: 'no-store' }),
  getHarnessTelemetry: () =>
    request<HarnessTelemetryDTO>('/api/health/harness-telemetry', { cache: 'no-store' }),

  getAiCosts: (month?: string) =>
    request<AiCostsDTO>(`/api/health/ai-costs${month ? `?month=${encodeURIComponent(month)}` : ''}`, { cache: 'no-store' }),

  getAiBudget: () => request<AiBudgetDTO>('/api/health/ai-costs/budget', { cache: 'no-store' }),

  setAiBudget: (usd: number | null) =>
    request<AiBudgetDTO>('/api/health/ai-costs/budget', { method: 'PUT', body: JSON.stringify({ usd }) }),

  getDataHealth: () => request<DataHealthDTO>('/api/health/data', { cache: 'no-store' }),

  getDataProblemCount: () => request<DataProblemCountDTO>('/api/health/data/problems', { cache: 'no-store' }),

  getThaiYieldCurve: () =>
    request<ThaiYieldCurveResponseDTO>('/api/v2/market/thailand/yield-curve', { cache: 'no-store' }),

  getThaiPublicDebt: () =>
    request<ThaiPublicDebtResponseDTO>('/api/v2/market/thailand/public-debt', { cache: 'no-store' }),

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

  // ---------------------------------------------------------
  // Trinity Guru Roundtable Studio API
  // ---------------------------------------------------------
  getRoundtableGuruProfiles: (options?: { signal?: AbortSignal }) =>
    request<RoundtableGuruConfigCatalogDTO>(
      '/api/roundtable/guru-profiles',
      options?.signal ? { cache: 'no-store', signal: options.signal } : { cache: 'no-store' },
    ),

  updateRoundtableGuruProfiles: (profiles: UpdateGuruPersonaInputDTO[]) =>
    request<RoundtableGuruConfigCatalogDTO>('/api/roundtable/guru-profiles', {
      method: 'PUT',
      body: JSON.stringify({ profiles }),
    }),

  resetRoundtableGuruProfiles: (speakerId?: CoreGuruIdType) =>
    request<RoundtableGuruConfigCatalogDTO>('/api/roundtable/guru-profiles/reset', {
      method: 'POST',
      body: JSON.stringify(speakerId ? { speaker_id: speakerId } : {}),
    }),

  previewRoundtableVoice: (payload: VoicePreviewRequestDTO) =>
    request<VoicePreviewResponseDTO>('/api/roundtable/voices/preview', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  listRoundtableSessions: (limit: number = 30, options?: { signal?: AbortSignal }) =>
    request<RoundtableSessionSummaryDTO[]>(
      `/api/roundtable/sessions?limit=${limit}`,
      options?.signal ? { cache: 'no-store', signal: options.signal } : { cache: 'no-store' },
    ),

  createRoundtableSession: (payload: CreateRoundtableSessionRequestDTO) =>
    request<RoundtableSessionDetailDTO>('/api/roundtable/sessions', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getRoundtableSession: (
    sessionId: string,
    options?: { checkDrift?: boolean; signal?: AbortSignal },
  ) => {
    const qs = options?.checkDrift === false ? '?check_drift=false' : ''
    const init: RequestInit = options?.signal
      ? { cache: 'no-store', signal: options.signal }
      : { cache: 'no-store' }
    return request<RoundtableSessionDetailDTO>(
      `/api/roundtable/sessions/${encodeURIComponent(sessionId)}${qs}`,
      init,
    )
  },

  interjectRoundtableSession: (sessionId: string, payload: InterjectRequestDTO) =>
    request<RoundtableInterjectResponseDTO>(`/api/roundtable/sessions/${encodeURIComponent(sessionId)}/interject`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getRoundtableAudioUrl: (audioCacheKey: string) =>
    `/api/roundtable/audio/${encodeURIComponent(audioCacheKey)}`,

  saveRoundtableToVault: (sessionId: string, payload?: { note_title?: string; also_update_thesis?: boolean }) =>
    request<SaveToVaultResponseDTO>(`/api/roundtable/sessions/${encodeURIComponent(sessionId)}/save-to-vault`, {
      method: 'POST',
      body: JSON.stringify(payload ?? {}),
    }),

  updateThesisFromRoundtable: (sessionId: string, payload?: { ticker?: string; claim_statement?: string }) =>
    request<Record<string, unknown>>(`/api/roundtable/sessions/${encodeURIComponent(sessionId)}/update-thesis`, {
      method: 'POST',
      body: JSON.stringify(payload ?? {}),
    }),

  dispatchRoundtablePrerequisite: (ticker: string) =>
    request<RoundtableDispatchPrerequisiteResponseDTO>(
      `/api/roundtable/prerequisites/${encodeURIComponent(ticker)}/dispatch`,
      { method: 'POST' },
    ),

  downloadRoundtableYoutubePack: async (
    sessionId: string,
  ): Promise<{ blob: Blob; filename: string }> => {
    const res = await fetch(
      `/api/roundtable/sessions/${encodeURIComponent(sessionId)}/youtube-pack`,
      {
        method: 'GET',
        credentials: 'include',
        cache: 'no-store',
      },
    )
    if (!res.ok) {
      let detail = res.statusText
      try {
        const body = await res.json()
        detail = body.detail ?? detail
      } catch {
        // ignore — ไม่มี JSON body
      }
      if (res.status === 401) {
        unauthorizedHandler?.()
      }
      throw new ApiError(res.status, detail)
    }
    const cd = res.headers.get('content-disposition') ?? ''
    const match = cd.match(/filename="?([^"]+)"?/i)
    const filename = match?.[1] || `roundtable_youtube_${sessionId}.zip`
    const blob = await res.blob()
    return { blob, filename }
  },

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

export interface RoundtableStreamCallbacks {
  onSessionMeta?: (meta: {
    session_id: string
    primary_ticker?: string | null
    portfolio_attachment_state: string
    prioritized_speakers: string[]
    missing_prerequisite_tickers: string[]
    packet_fingerprint_sha256: string
    context_refreshed?: boolean
    debate_intensity?: import('./types').DebateIntensityType
    debate_depth?: import('./types').DebateDepthType
    personas?: GuruPersonaDTO[]
  }) => void
  onSpeakerStarted?: (ev: { speaker_id: string; round_stage: string }) => void
  onTurnCompleted?: (turn: RoundtableTurnDTO) => void
  onAudioReady?: (ev: {
    turn_id: string
    speaker_id: string
    audio_cache_key?: string | null
    audio_status: AudioStatusType
    error_message?: string | null
  }) => void
  onPlaybookUpdated?: (playbook: DistilledDecisionPlaybookDTO) => void
  onPillarCoverage?: (coverage: import('./types').DebatePillarCoverageDTO) => void
  onPaused?: (ev: { session_id: string; reason: string }) => void
  onDone?: (ev?: { session_id: string; status: string }) => void
  onError?: (err: string) => void
}

export async function streamRoundtableDebate(
  sessionId: string,
  options: { voiceEnabled?: boolean; refreshContextOnDrift?: boolean; signal?: AbortSignal },
  callbacks: RoundtableStreamCallbacks,
): Promise<void> {
  let doneCalled = false
  const notifyDone = (payload?: { session_id: string; status: string }) => {
    if (!doneCalled) {
      doneCalled = true
      callbacks.onDone?.(payload)
    }
  }

  try {
    const res = await fetch(`/api/roundtable/sessions/${encodeURIComponent(sessionId)}/stream`, {
      method: 'POST',
      credentials: 'include',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        voice_enabled: options.voiceEnabled ?? true,
        refresh_context_on_drift: options.refreshContextOnDrift ?? false,
      }),
      signal: options.signal,
    })
    if (!res.ok) {
      callbacks.onError?.(`HTTP error: ${res.status}`)
      return
    }
    const reader = res.body?.getReader()
    if (!reader) {
      callbacks.onError?.('ReadableStream not supported')
      return
    }
    const decoder = new TextDecoder()
    let buffer = ''

    const handleBlock = (block: string) => {
      if (!block.trim()) return
      const eventMatch = block.match(/^event:\s*([^\r\n]+)/m)
      const dataLines = [...block.matchAll(/^data:\s*(.*)$/gm)].map((m) => m[1])
      const eventType = eventMatch?.[1]?.trim() ?? ''
      const dataStr = dataLines.join('\n').trim()
      if (!dataStr) return
      let parsed: unknown
      try {
        parsed = JSON.parse(dataStr)
      } catch {
        return
      }
      if (eventType === 'session_meta') {
        callbacks.onSessionMeta?.(parsed as Parameters<NonNullable<RoundtableStreamCallbacks['onSessionMeta']>>[0])
      } else if (eventType === 'speaker_started') {
        callbacks.onSpeakerStarted?.(parsed as Parameters<NonNullable<RoundtableStreamCallbacks['onSpeakerStarted']>>[0])
      } else if (eventType === 'turn_completed') {
        callbacks.onTurnCompleted?.(parsed as RoundtableTurnDTO)
      } else if (eventType === 'audio_ready') {
        callbacks.onAudioReady?.(parsed as Parameters<NonNullable<RoundtableStreamCallbacks['onAudioReady']>>[0])
      } else if (eventType === 'playbook_updated') {
        callbacks.onPlaybookUpdated?.(parsed as DistilledDecisionPlaybookDTO)
      } else if (eventType === 'pillar_coverage') {
        callbacks.onPillarCoverage?.(parsed as Parameters<NonNullable<RoundtableStreamCallbacks['onPillarCoverage']>>[0])
      } else if (eventType === 'paused') {
        doneCalled = true
        callbacks.onPaused?.(parsed as Parameters<NonNullable<RoundtableStreamCallbacks['onPaused']>>[0])
      } else if (eventType === 'done') {
        notifyDone(parsed as { session_id: string; status: string })
      } else if (eventType === 'error') {
        doneCalled = true
        const errObj = parsed && typeof parsed === 'object' ? (parsed as { error?: string }) : null
        callbacks.onError?.(errObj?.error || 'Roundtable stream error')
      }
    }

    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const blocks = buffer.split(/\r?\n\r?\n/)
      buffer = blocks.pop() ?? ''
      for (const block of blocks) {
        handleBlock(block)
      }
    }
    if (buffer.trim()) handleBlock(buffer)
    notifyDone()
  } catch (err: unknown) {
    if (!(err instanceof Error && err.name === 'AbortError')) {
      callbacks.onError?.(err instanceof Error ? err.message : 'Network error')
    }
  }
}


