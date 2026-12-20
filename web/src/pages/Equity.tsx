import { useState, useEffect, useMemo, useCallback, useRef } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import { api } from '../api/client'
import type { EquitySummaryDTO, EquityDetailDTO } from '../api/types'
import type { StockOption } from '../components/equity/RunEquityAnalysisModal'
import { EquityDetail } from '../components/equity/EquityDetail'
import { sentimentClass } from '../lib/sentiment'
import { formatThaiShortDate } from '../lib/dateFormat'
import { getStanceBadgeStyle } from '../components/equity/executiveThesisHelpers'
import TextInput from '../components/ui/TextInput'
import ScoreRing from '../components/equity/ScoreRing'
import RunEquityAnalysisModal from '../components/equity/RunEquityAnalysisModal'
import Toast from '../components/common/Toast'
import {
  BoltStrategyIcon,
  BriefcasePortfolioIcon,
  ChartTrendIcon,
  SidebarCollapseIcon,
  SidebarExpandIcon,
  StarIcon,
} from '../components/ui/AppIcons'

import { normalizeTicker } from './equityTickerUtils'

// For explicit mock mode
const isMockMode = import.meta.env.VITE_EQUITY_MOCK === 'true' && import.meta.env.DEV

const STAGGER_STEP_MS = 30
const STAGGER_CAP_MS = 240

export interface SidebarStockItem {
  symbol: string
  normalizedSymbol: string
  label?: string
  market: 'US' | 'TH'
  source: 'portfolio' | 'watchlist' | 'other'
  hasReport: boolean
  report?: EquitySummaryDTO
}

export default function Equity() {
  const { ticker } = useParams<{ ticker?: string }>()
  const navigate = useNavigate()

  const [summaries, setSummaries] = useState<EquitySummaryDTO[]>([])
  const [loadingList, setLoadingList] = useState(true)
  const [listError, setListError] = useState<string | null>(null)
  const [searchQuery, setSearchQuery] = useState('')
  const [sortBy, setSortBy] = useState<'ticker' | 'score_desc'>('ticker')
  const [activeFilter, setActiveFilter] = useState<'all' | 'portfolio' | 'watchlist'>('all')

  const [portfolioStocks, setPortfolioStocks] = useState<StockOption[]>([])
  const [watchlistStocks, setWatchlistStocks] = useState<StockOption[]>([])

  const [detailData, setDetailData] = useState<EquityDetailDTO | undefined>(undefined)
  const [detailStatus, setDetailStatus] = useState<'idle' | 'loading' | 'success' | 'error' | 'not-found'>('idle')
  const [detailError, setDetailError] = useState<string | undefined>(undefined)

  const [modalTicker, setModalTicker] = useState<string | undefined>(undefined)
  const [modalMarket, setModalMarket] = useState<'US' | 'TH' | undefined>(undefined)
  const [isModalOpen, setIsModalOpen] = useState(false)
  const [activeDispatchedJob, setActiveDispatchedJob] = useState<{
    jobId: string
    cardId?: string
    ticker: string
  } | null>(null)
  const [toastState, setToastState] = useState<{ message: string; actionLabel?: string; onAction?: () => void } | null>(null)

  const prefetchTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const handleStockHover = useCallback((stockTicker?: string) => {
    if (!stockTicker) return
    if (prefetchTimerRef.current) clearTimeout(prefetchTimerRef.current)
    prefetchTimerRef.current = setTimeout(() => {
      api.prefetchEquityTicker(stockTicker)
    }, 120)
  }, [])
  const handleStockLeave = useCallback(() => {
    if (prefetchTimerRef.current) {
      clearTimeout(prefetchTimerRef.current)
      prefetchTimerRef.current = null
    }
  }, [])

  const selectedSummary = useMemo(
    () => (ticker ? summaries.find((s) => normalizeTicker(s.ticker) === normalizeTicker(ticker)) : undefined),
    [summaries, ticker]
  )

  const refetchList = useCallback(async () => {
    try {
      if (isMockMode) {
        const { mockEquitySummary } = await import('../mocks/equity')
        setSummaries(mockEquitySummary)
      } else {
        const data = await api.getEquityLatest()
        setSummaries(data)
      }
    } catch (err: any) {
      console.error('Failed to refetch equity list:', err)
    }
  }, [])

  const refetchDetail = useCallback(async (targetTicker?: string) => {
    const t = targetTicker || ticker
    if (!t) return
    try {
      if (isMockMode) {
        const { mockEquityDetailAAPL } = await import('../mocks/equity')
        if (t.toUpperCase() === 'AAPL') {
          setDetailData(mockEquityDetailAAPL)
          setDetailStatus('success')
        }
      } else {
        const data = await api.getEquityDetail(t)
        setDetailData(data)
        setDetailStatus('success')
      }
    } catch (err: any) {
      console.error('Failed to refetch equity detail:', err)
    }
  }, [ticker])

  // 1. Fetch analyzed equity summaries
  useEffect(() => {
    const fetchList = async () => {
      try {
        setLoadingList(true)
        if (isMockMode) {
          const { mockEquitySummary } = await import('../mocks/equity')
          setSummaries(mockEquitySummary)
        } else {
          const data = await api.getEquityLatest()
          setSummaries(data)
        }
        setListError(null)
      } catch (err: any) {
        console.error('Failed to fetch equity list:', err)
        setListError(err.message || 'Failed to load list')
      } finally {
        setLoadingList(false)
      }
    }
    fetchList()
  }, [])

  // Poll for completion of active dispatched job and automatically reload data
  useEffect(() => {
    if (!activeDispatchedJob) return
    let cancelled = false

    const checkJob = async () => {
      try {
        const job = await api.getJobStatus(activeDispatchedJob.jobId)
        if (cancelled) return false

        if (['done', 'done_with_warnings', 'done_with_errors'].includes(job.status)) {
          const finishedTicker = activeDispatchedJob.ticker
          setActiveDispatchedJob(null)

          await refetchList()
          if (ticker && normalizeTicker(ticker) === normalizeTicker(finishedTicker)) {
            await refetchDetail(finishedTicker)
          }

          setToastState({
            message: `อัปเดตบทวิเคราะห์หุ้น ${finishedTicker} เรียบร้อยแล้ว`,
            actionLabel: 'ดูข้อมูลล่าสุด',
            onAction: () => {
              navigate(`/equity/${finishedTicker.toLowerCase()}`)
            },
          })
          return true
        } else if (job.status === 'error') {
          const failedTicker = activeDispatchedJob.ticker
          const failedJobId = activeDispatchedJob.jobId
          const failedCardId = activeDispatchedJob.cardId
          setActiveDispatchedJob(null)
          const params = new URLSearchParams({ view: 'kanban', job: failedJobId, tab: 'log' })
          if (failedCardId) params.set('card', failedCardId)
          setToastState({
            message: `การวิเคราะห์หุ้น ${failedTicker} ล้มเหลว: ${job.error_message || 'เกิดข้อผิดพลาด'}`,
            actionLabel: 'ดูสถานะใน Kanban',
            onAction: () => navigate(`/manager?${params.toString()}`),
          })
          return true
        }
      } catch {
        // Silently continue polling
      }
      return false
    }

    const interval = setInterval(async () => {
      const finished = await checkJob()
      if (finished) clearInterval(interval)
    }, 2000)

    const initialTimer = setTimeout(checkJob, 300)

    return () => {
      cancelled = true
      clearTimeout(initialTimer)
      clearInterval(interval)
    }
  }, [activeDispatchedJob, ticker, refetchDetail, refetchList, navigate])

  // 2. Fetch portfolio & watchlist stocks (fail-soft)
  useEffect(() => {
    let isMounted = true

    Promise.allSettled([
      api.getActualPortfolioState(),
      api.getActualWatchlist(),
    ]).then(([pResult, wResult]) => {
      if (!isMounted) return

      if (pResult.status === 'fulfilled' && pResult.value?.holdings) {
        const stocks: StockOption[] = pResult.value.holdings
          .filter((h) => h.asset_type === 'Stock' || h.asset_type?.toLowerCase() === 'stock')
          .map((h) => {
            const isUSD = (h.avg_cost_usd !== null && h.avg_cost_usd !== undefined) || (h.current_price_usd !== null && h.current_price_usd !== undefined)
            return {
              symbol: h.symbol,
              market: (isUSD ? 'US' : 'TH') as 'US' | 'TH',
              label: h.company_name || h.symbol,
              source: 'portfolio' as const,
            }
          })
        setPortfolioStocks(stocks)
      }

      if (wResult.status === 'fulfilled' && wResult.value?.items) {
        const stocks: StockOption[] = wResult.value.items
          .filter((item) => item.asset_type === 'Stock' || item.asset_type?.toLowerCase() === 'stock')
          .map((item) => {
            const upper = item.symbol.trim().toUpperCase()
            const isTH = upper.endsWith('.BK') || upper.endsWith('.TH')
            return {
              symbol: item.symbol,
              market: (isTH ? 'TH' : 'US') as 'US' | 'TH',
              label: item.notes || item.symbol,
              source: 'watchlist' as const,
            }
          })
        setWatchlistStocks(stocks)
      }
    })

    return () => {
      isMounted = false
    }
  }, [])

  // 3. Fetch detail when route ticker param changes
  useEffect(() => {
    const fetchDetail = async () => {
      if (!ticker) {
        setDetailStatus('idle')
        setDetailData(undefined)
        return
      }

      setDetailData((prev) => (prev && normalizeTicker(prev.ticker) === normalizeTicker(ticker) ? prev : undefined))
      try {
        setDetailStatus('loading')
        if (isMockMode) {
          const { mockEquityDetailAAPL } = await import('../mocks/equity')
          if (ticker.toUpperCase() === 'AAPL') {
            setDetailData(mockEquityDetailAAPL)
            setDetailStatus('success')
          } else {
            setDetailStatus('not-found')
          }
        } else {
          const data = await api.getEquityDetail(ticker)
          setDetailData(data)
          setDetailStatus('success')
        }
      } catch (err: any) {
        console.error('Failed to fetch equity detail:', err)
        if (err.status === 404) {
          setDetailStatus('not-found')
        } else {
          setDetailStatus('error')
          setDetailError(err.message || 'Error loading detail')
        }
      }
    }

    fetchDetail()
  }, [ticker])

  const openAnalysisModal = (sym?: string, mkt?: 'US' | 'TH') => {
    setModalTicker(sym)
    setModalMarket(mkt)
    setIsModalOpen(true)
  }

  // 4. Derive categorized stock items with normalized symbol matching
  const { portfolioItems, watchlistItems, otherItems, totalAvailableCount } = useMemo(() => {
    const query = searchQuery.trim().toLowerCase()

    // Map portfolio holdings
    const pItems: SidebarStockItem[] = portfolioStocks.map((st) => {
      const norm = normalizeTicker(st.symbol)
      const report = summaries.find((s) => normalizeTicker(s.ticker) === norm)
      return {
        symbol: st.symbol,
        normalizedSymbol: norm,
        label: st.label,
        market: report?.market || st.market,
        source: 'portfolio',
        hasReport: Boolean(report),
        report,
      }
    })

    // Portfolio normalized symbol set for deduplication
    const portfolioNormSet = new Set(pItems.map((p) => p.normalizedSymbol))

    // Map watchlist items (deduplicated against portfolio)
    const wItems: SidebarStockItem[] = watchlistStocks
      .filter((st) => !portfolioNormSet.has(normalizeTicker(st.symbol)))
      .map((st) => {
        const norm = normalizeTicker(st.symbol)
        const report = summaries.find((s) => normalizeTicker(s.ticker) === norm)
        return {
          symbol: st.symbol,
          normalizedSymbol: norm,
          label: st.label,
          market: report?.market || st.market,
          source: 'watchlist',
          hasReport: Boolean(report),
          report,
        }
      })

    const allMyNormSet = new Set([...portfolioNormSet, ...wItems.map((w) => w.normalizedSymbol)])

    // Map other analyzed summaries (not in portfolio and not in watchlist)
    const oItems: SidebarStockItem[] = summaries
      .filter((s) => !allMyNormSet.has(normalizeTicker(s.ticker)))
      .map((s) => ({
        symbol: s.ticker,
        normalizedSymbol: normalizeTicker(s.ticker),
        label: s.company_name || s.ticker,
        market: s.market,
        source: 'other',
        hasReport: true,
        report: s,
      }))

    // Filter helper
    const matchesQuery = (item: SidebarStockItem) => {
      if (!query) return true
      const symMatch = item.symbol.toLowerCase().includes(query)
      const normMatch = item.normalizedSymbol.toLowerCase().includes(query)
      const labelMatch = item.label ? item.label.toLowerCase().includes(query) : false
      const compMatch = item.report?.company_name ? item.report.company_name.toLowerCase().includes(query) : false
      return symMatch || normMatch || labelMatch || compMatch
    }

    // Sort helper
    const sortItems = (a: SidebarStockItem, b: SidebarStockItem) => {
      if (sortBy === 'score_desc') {
        const scoreA = a.report?.composite_score ?? -1
        const scoreB = b.report?.composite_score ?? -1
        if (scoreA !== scoreB) {
          return scoreB - scoreA
        }
      }
      return a.symbol.localeCompare(b.symbol)
    }

    const filteredP = pItems.filter(matchesQuery).sort(sortItems)
    const filteredW = wItems.filter(matchesQuery).sort(sortItems)
    const filteredO = oItems.filter(matchesQuery).sort(sortItems)

    return {
      portfolioItems: filteredP,
      watchlistItems: filteredW,
      otherItems: filteredO,
      totalAvailableCount: pItems.length + wItems.length + oItems.length,
    }
  }, [summaries, portfolioStocks, watchlistStocks, searchQuery, sortBy])

  const renderStockItem = (item: SidebarStockItem, index: number) => {
    const isSelected = ticker ? normalizeTicker(ticker) === item.normalizedSymbol : false

    if (item.hasReport && item.report) {
      const report = item.report
      return (
        <li key={`${item.source}-${item.symbol}`}>
          <button
            type="button"
            onClick={() => navigate(`/equity/${report.ticker.toLowerCase()}`)}
            onMouseEnter={() => handleStockHover(report.ticker)}
            onMouseLeave={handleStockLeave}
            style={{ animationDelay: `${Math.min(index * STAGGER_STEP_MS, STAGGER_CAP_MS)}ms` }}
            className={`animate-card-in w-full text-left p-3 rounded-xl border transition-all flex items-center gap-3 group ${
              isSelected
                ? 'bg-sky-50/90 border-sky-300 shadow-sm ring-1 ring-sky-300/60'
                : 'bg-panel/70 border-edge hover:border-sky-200 hover:bg-surface-strong'
            }`}
          >
            <div className="flex-1 min-w-0">
              <div className="flex items-center justify-between gap-1 mb-1">
                <div className="flex items-center gap-1.5 min-w-0">
                  <span className="font-extrabold text-slate-900 font-mono text-sm sm:text-base truncate group-hover:text-section-accent transition-colors">
                    {item.symbol}
                  </span>
                  <span
                    className={`rounded px-1.5 py-0.5 text-[11px] font-bold border uppercase ${
                      item.market === 'TH'
                        ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                        : 'bg-blue-50 text-blue-700 border-blue-200'
                    }`}
                  >
                    {item.market}
                  </span>
                </div>
                <span className="text-[11px] text-slate-500 font-mono tabular-nums shrink-0">
                  {formatThaiShortDate(report.evaluated_at)}
                </span>
              </div>
              <div className="flex items-center gap-2 text-xs">
                {item.label && item.label !== item.symbol && (
                  <span className="text-slate-600 truncate max-w-[120px]" title={item.label}>
                    {item.label}
                  </span>
                )}
                {report.action_stance ? (
                  <span className={`px-2 py-0.5 rounded-full border text-[11px] font-semibold whitespace-nowrap ml-auto ${getStanceBadgeStyle(report.action_stance).bg}`}>
                    {report.action_stance.replace(/_/g, ' ')}
                  </span>
                ) : (
                  <span className={`px-2 py-0.5 rounded-full border text-[11px] font-semibold whitespace-nowrap ml-auto ${sentimentClass(report.market_sentiment)}`}>
                    {report.market_sentiment}
                  </span>
                )}
              </div>
            </div>
            <div className="shrink-0 flex items-center justify-center">
              <ScoreRing score={report.composite_score} size={42} textSizeClass="text-xs font-bold" />
            </div>
          </button>
        </li>
      )
    }

    // Unanalyzed item (from portfolio or watchlist)
    return (
      <li key={`${item.source}-${item.symbol}`}>
        <div
          style={{ animationDelay: `${Math.min(index * STAGGER_STEP_MS, STAGGER_CAP_MS)}ms` }}
          className="animate-card-in w-full text-left p-3 rounded-xl border border-dashed border-amber-200/90 bg-amber-50/40 hover:bg-amber-50/70 transition-all flex items-center justify-between gap-2.5"
        >
          <div className="flex-1 min-w-0">
            <div className="flex items-center gap-1.5 mb-1">
              <span className="font-extrabold text-slate-900 font-mono text-sm sm:text-base truncate">
                {item.symbol}
              </span>
              <span
                className={`rounded px-1.5 py-0.5 text-[11px] font-bold border uppercase ${
                  item.market === 'TH'
                    ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                    : 'bg-blue-50 text-blue-700 border-blue-200'
                }`}
              >
                {item.market}
              </span>
            </div>
            <div className="flex items-center gap-2">
              <span className="text-xs text-slate-500 truncate max-w-[140px]" title={item.label || item.symbol}>
                {item.label || (item.source === 'portfolio' ? 'พอร์ตลงทุน' : 'Watchlist')}
              </span>
              <span className="rounded-full bg-amber-100/80 px-2 py-0.5 text-[11px] font-bold text-amber-800 border border-amber-200 shrink-0">
                ⏳ ยังไม่วิเคราะห์
              </span>
            </div>
          </div>

          <button
            type="button"
            onClick={() => openAnalysisModal(item.symbol, item.market)}
            className="shrink-0 rounded-lg bg-section-accent hover:bg-blue-900 text-white text-xs font-bold px-3 py-1.5 shadow-sm hover:shadow transition-all flex items-center gap-1 active:scale-95 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
            title={`สั่งวิเคราะห์หุ้น ${item.symbol} (${item.market})`}
          >
            <BoltStrategyIcon className="h-3.5 w-3.5" />
            <span>วิเคราะห์</span>
          </button>
        </div>
      </li>
    )
  }

  const SIDEBAR_COLLAPSE_STORAGE_KEY = 'equity_sidebar_collapsed:v1'
  const [isSidebarCollapsed, setIsSidebarCollapsed] = useState<boolean>(() => {
    try {
      return localStorage.getItem(SIDEBAR_COLLAPSE_STORAGE_KEY) === 'true'
    } catch {
      return false
    }
  })

  const toggleSidebarCollapse = () => {
    setIsSidebarCollapsed((prev) => {
      const next = !prev
      try {
        localStorage.setItem(SIDEBAR_COLLAPSE_STORAGE_KEY, String(next))
      } catch {
        // Ignore storage errors
      }
      return next
    })
  }

  const renderMinimalStockItem = (item: SidebarStockItem, index: number) => {
    const isSelected = ticker ? normalizeTicker(ticker) === item.normalizedSymbol : false
    const report = item.report
    const hasReport = item.hasReport && report

    return (
      <li key={`min-${item.source}-${item.symbol}`} className="w-full flex justify-center">
        <button
          type="button"
          onClick={() => navigate(`/equity/${(report?.ticker || item.symbol).toLowerCase()}`)}
          onMouseEnter={() => handleStockHover(report?.ticker || item.symbol)}
          onMouseLeave={handleStockLeave}
          style={{ animationDelay: `${Math.min(index * STAGGER_STEP_MS, STAGGER_CAP_MS)}ms` }}
          className={`w-12 h-14 rounded-xl border flex flex-col items-center justify-between py-1.5 px-0.5 transition-all relative group ${
            isSelected
              ? 'bg-sky-50 border-sky-300 ring-2 ring-sky-300 shadow-sm'
              : 'bg-panel border-edge hover:border-sky-200 hover:bg-surface-strong'
          }`}
          title={`${item.symbol} (${item.market})${item.label ? ` - ${item.label}` : ''}${hasReport ? ` • Score: ${report.composite_score} • ${report.action_stance ? report.action_stance.replace(/_/g, ' ') : report.market_sentiment}` : ' • ยังไม่วิเคราะห์'}`}
        >
          {/* Market indicator dot */}
          <span
            className={`w-1.5 h-1.5 rounded-full absolute top-1 right-1 ${
              item.market === 'TH' ? 'bg-emerald-500' : 'bg-blue-500'
            }`}
          />

          {/* Ticker */}
          <span className="font-mono text-[11px] font-extrabold text-slate-900 tracking-tight leading-tight truncate max-w-[42px]">
            {item.symbol}
          </span>

          {/* Score pill or unanalyzed */}
          {hasReport && report?.composite_score != null ? (
            <span
              className={`font-mono tabular-nums text-[11px] font-bold px-1 rounded ${
                report.composite_score >= 70
                  ? 'bg-emerald-100 text-emerald-800'
                  : report.composite_score >= 50
                    ? 'bg-sky-100 text-sky-800'
                    : 'bg-amber-100 text-amber-800'
              }`}
            >
              {Math.round(report.composite_score)}
            </span>
          ) : (
            <span className="h-1.5 w-1.5 rounded-full bg-amber-400" title="ยังไม่วิเคราะห์" />
          )}
        </button>
      </li>
    )
  }

  return (
    <div className="animate-page-in flex h-full flex-col md:flex-row overflow-hidden w-full">
      {/* Sidebar List (Minimal / Expanded) */}
      <div
        className={`border-r border-edge bg-surface transition-all duration-300 flex flex-col ${
          isSidebarCollapsed
            ? 'w-full md:w-[76px] shrink-0 p-2 items-center overflow-y-auto'
            : 'w-full md:w-1/3 md:min-w-[320px] md:max-w-[420px] p-4 overflow-y-auto'
        } ${ticker ? 'hidden md:flex' : 'flex'}`}
      >
        {isSidebarCollapsed ? (
          /* Minimal Collapsed Sidebar Content */
          <div className="flex flex-col items-center w-full">
            {/* Top Toggle & Quick Action */}
            <button
              type="button"
              onClick={toggleSidebarCollapse}
              className="w-10 h-10 rounded-xl bg-surface-strong hover:bg-sky-50 hover:text-section-accent text-slate-600 border border-edge flex items-center justify-center transition-all shadow-sm mb-2 active:scale-95 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
              title="ขยายแถบรายการหุ้น (Expand Sidebar)"
              aria-label="Expand Sidebar"
            >
              <SidebarExpandIcon className="w-5 h-5" />
            </button>

            <button
              type="button"
              onClick={() => openAnalysisModal()}
              className="w-10 h-10 rounded-xl bg-section-accent hover:bg-blue-900 text-white flex items-center justify-center transition-all shadow-sm mb-3 active:scale-95 text-lg font-bold focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
              title="วิเคราะห์หุ้นใหม่"
              aria-label="วิเคราะห์หุ้นใหม่"
            >
              +
            </button>

            {/* Mini Filter Switcher */}
            <div className="flex flex-col gap-1 w-full bg-surface-strong/80 p-1 rounded-xl border border-edge mb-3 text-[11px] font-bold">
              <button
                type="button"
                onClick={() => setActiveFilter('all')}
                className={`py-1 rounded-lg text-center transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 ${
                  activeFilter === 'all'
                    ? 'bg-panel text-section-accent shadow-sm font-bold border border-blue-100'
                    : 'text-slate-500 hover:text-slate-800'
                }`}
                title={`ทั้งหมด (${totalAvailableCount})`}
              >
                ALL
              </button>
              <button
                type="button"
                onClick={() => setActiveFilter('portfolio')}
                className={`py-1.5 rounded-lg flex items-center justify-center transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 ${
                  activeFilter === 'portfolio'
                    ? 'bg-panel text-section-accent shadow-sm font-bold border border-blue-100'
                    : 'text-slate-500 hover:text-slate-800'
                }`}
                title={`ในพอร์ต (${portfolioStocks.length})`}
                aria-label={`ในพอร์ต (${portfolioStocks.length})`}
              >
                <BriefcasePortfolioIcon className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => setActiveFilter('watchlist')}
                className={`py-1.5 rounded-lg flex items-center justify-center transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 ${
                  activeFilter === 'watchlist'
                    ? 'bg-panel text-amber-700 shadow-sm font-bold border border-amber-100'
                    : 'text-slate-500 hover:text-slate-800'
                }`}
                title={`Watchlist (${watchlistStocks.length})`}
                aria-label={`Watchlist (${watchlistStocks.length})`}
              >
                <StarIcon className="h-3.5 w-3.5" />
              </button>
            </div>

            {/* Minimal Stock List */}
            <ul className="w-full space-y-2 flex flex-col items-center">
              {(activeFilter === 'all' || activeFilter === 'portfolio') &&
                portfolioItems.map((item, idx) => renderMinimalStockItem(item, idx))}
              {(activeFilter === 'all' || activeFilter === 'watchlist') &&
                watchlistItems.map((item, idx) => renderMinimalStockItem(item, idx))}
              {activeFilter === 'all' &&
                otherItems.map((item, idx) => renderMinimalStockItem(item, idx))}
            </ul>
          </div>
        ) : (
          /* Full Expanded Sidebar Content */
          <>
            <div className="flex items-center justify-between mb-3">
              <div>
                <h2 className="text-xl font-bold text-slate-900 flex items-center gap-2">
                  <span>Equity Analysis</span>
                  {isMockMode && (
                    <span className="text-xs bg-sky-100 text-sky-800 px-2 py-0.5 rounded-full font-mono">
                      MOCK
                    </span>
                  )}
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">ผลวิเคราะห์หุ้น ปัจจัยพื้นฐาน และ Valuation</p>
              </div>
              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  onClick={() => openAnalysisModal()}
                  className="rounded-xl bg-section-accent hover:bg-blue-900 text-white px-2.5 py-1.5 text-xs font-bold shadow-sm transition-all flex items-center gap-1 active:scale-95 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
                  title="วิเคราะห์หุ้นใหม่"
                >
                  <span>+ วิเคราะห์หุ้น</span>
                </button>
                <button
                  type="button"
                  onClick={toggleSidebarCollapse}
                  className="rounded-xl bg-surface-strong hover:bg-sky-50 hover:text-section-accent text-slate-500 border border-edge p-2 sm:p-1.5 transition-all shadow-sm active:scale-95 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
                  title="ย่อแถบรายการหุ้น (Minimal Mode เพื่อขยายพื้นที่ดูกราฟ)"
                  aria-label="Collapse Sidebar"
                >
                  <SidebarCollapseIcon className="w-4 h-4" />
                </button>
              </div>
            </div>

            {/* Filter Switcher Chips */}
            <div className="flex items-center gap-1 p-1 bg-surface-strong/80 rounded-xl border border-edge mb-3 text-xs font-semibold">
              <button
                type="button"
                onClick={() => setActiveFilter('all')}
                className={`flex-1 py-1.5 px-2 rounded-lg text-center transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 ${
                  activeFilter === 'all'
                    ? 'bg-panel text-section-accent shadow-sm font-bold border border-blue-100'
                    : 'text-slate-500 hover:text-slate-800'
                }`}
              >
                ทั้งหมด ({totalAvailableCount})
              </button>
              <button
                type="button"
                onClick={() => setActiveFilter('portfolio')}
                className={`flex-1 py-1.5 px-2 rounded-lg text-center transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 ${
                  activeFilter === 'portfolio'
                    ? 'bg-panel text-section-accent shadow-sm font-bold border border-blue-100'
                    : 'text-slate-500 hover:text-slate-800'
                }`}
              >
                💼 ในพอร์ต ({portfolioStocks.length})
              </button>
              <button
                type="button"
                onClick={() => setActiveFilter('watchlist')}
                className={`flex-1 py-1.5 px-2 rounded-lg text-center transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 ${
                  activeFilter === 'watchlist'
                    ? 'bg-panel text-amber-700 shadow-sm font-bold border border-amber-100'
                    : 'text-slate-500 hover:text-slate-800'
                }`}
              >
                ⭐ Watch ({watchlistStocks.length})
              </button>
            </div>

            {/* Search & Sort Controls */}
            <div className="mb-4 space-y-2.5">
              <TextInput
                placeholder="ค้นหาหุ้น (เช่น AAPL, PTT)..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="w-full"
              />
              <div className="flex items-center gap-2">
                <span className="text-xs text-slate-500 whitespace-nowrap font-medium">เรียงตาม:</span>
                <select
                  value={sortBy}
                  onChange={(e) => setSortBy(e.target.value as 'ticker' | 'score_desc')}
                  className="w-full rounded-lg border border-edge bg-surface px-3 py-1.5 text-xs text-slate-900 focus:border-section-accent focus:outline-none focus:ring-1 focus:ring-section-accent font-medium"
                >
                  <option value="ticker">ชื่อหุ้น (A-Z)</option>
                  <option value="score_desc">คะแนนประเมิน (มากไปน้อย)</option>
                </select>
              </div>
            </div>

            {loadingList && summaries.length === 0 ? (
              <div className="space-y-2">
                {Array.from({ length: 4 }).map((_, i) => (
                  <div key={i} className="animate-shimmer h-16 rounded-xl border border-edge" />
                ))}
              </div>
            ) : listError ? (
              <div className="text-xs text-red-500 p-3 bg-red-50 border border-red-200 rounded-xl">{listError}</div>
            ) : (
              <div className="space-y-4">
                {/* 1. Portfolio Section */}
                {(activeFilter === 'all' || activeFilter === 'portfolio') && portfolioItems.length > 0 && (
                  <div>
                    <div className="flex items-center justify-between mb-2 px-1">
                      <span className="text-xs font-bold uppercase tracking-wider text-sky-800 flex items-center gap-1.5">
                        <span>💼 หุ้นในพอร์ต</span>
                        <span className="rounded-full bg-sky-100 text-sky-700 px-1.5 py-0.5 text-[11px] font-extrabold">
                          {portfolioItems.length}
                        </span>
                      </span>
                    </div>
                    <ul className="space-y-2">
                      {portfolioItems.map((item, idx) => renderStockItem(item, idx))}
                    </ul>
                  </div>
                )}

                {/* 2. Watchlist Section */}
                {(activeFilter === 'all' || activeFilter === 'watchlist') && watchlistItems.length > 0 && (
                  <div>
                    <div className="flex items-center justify-between mb-2 px-1">
                      <span className="text-xs font-bold uppercase tracking-wider text-amber-800 flex items-center gap-1.5">
                        <span>⭐ Watchlist</span>
                        <span className="rounded-full bg-amber-100 text-amber-700 px-1.5 py-0.5 text-[11px] font-extrabold">
                          {watchlistItems.length}
                        </span>
                      </span>
                    </div>
                    <ul className="space-y-2">
                      {watchlistItems.map((item, idx) => renderStockItem(item, idx))}
                    </ul>
                  </div>
                )}

                {/* 3. Other Analyzed Equities Section */}
                {activeFilter === 'all' && otherItems.length > 0 && (
                  <div>
                    <div className="flex items-center justify-between mb-2 px-1">
                      <span className="text-xs font-bold uppercase tracking-wider text-slate-500 flex items-center gap-1.5">
                        <span>📊 วิเคราะห์แล้วอื่นๆ</span>
                        <span className="rounded-full bg-slate-100 text-slate-600 px-1.5 py-0.5 text-[11px] font-extrabold font-mono">
                          {otherItems.length}
                        </span>
                      </span>
                    </div>
                    <ul className="space-y-2">
                      {otherItems.map((item, idx) => renderStockItem(item, idx))}
                    </ul>
                  </div>
                )}

                {/* Empty State */}
                {portfolioItems.length === 0 && watchlistItems.length === 0 && otherItems.length === 0 && (
                  <div className="text-xs text-slate-500 text-center py-6 bg-surface-strong border border-edge rounded-xl">
                    {searchQuery ? 'ไม่พบหุ้นที่ตรงกับคำค้นหา' : 'ยังไม่มีข้อมูลหุ้นในส่วนนี้'}
                  </div>
                )}
              </div>
            )}
          </>
        )}
      </div>

      {/* Main Detail Area */}
      <div className={`flex-1 overflow-y-auto p-3 sm:p-4 md:p-5 lg:p-6 ${!ticker ? 'hidden md:block' : 'block'}`}>
        {!ticker ? (
          <div className="flex flex-col items-center justify-center h-full text-slate-500 gap-3">
            <ChartTrendIcon className="w-12 h-12 text-slate-300" />
            <span className="text-sm font-medium">เลือกหุ้นจากรายการด้านซ้ายเพื่อดูรายละเอียดการวิเคราะห์</span>
          </div>
        ) : (
          <div className="w-full transition-all duration-300">
            <div className="md:hidden mb-4">
              <button
                onClick={() => navigate('/equity')}
                className="flex items-center text-sm font-semibold text-sky-600 hover:text-sky-800"
              >
                <svg className="w-4 h-4 mr-1" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10 19l-7-7m0 0l7-7m-7 7h18" />
                </svg>
                กลับไปหน้ารายการ
              </button>
            </div>
            <EquityDetail
              status={detailStatus}
              data={detailData}
              summaryPreview={selectedSummary}
              errorMessage={detailError}
              isUpdating={Boolean(activeDispatchedJob && ticker && normalizeTicker(ticker) === normalizeTicker(activeDispatchedJob.ticker))}
              onOpenAnalysisModal={(t, m) => {
                openAnalysisModal(t, m || (detailData?.market as 'US' | 'TH'))
              }}
              onNotify={(msg) => setToastState({ message: msg })}
            />
          </div>
        )}
      </div>

      {isModalOpen && (
        <RunEquityAnalysisModal
          initialTicker={modalTicker}
          initialMarket={modalMarket}
          portfolioOptions={portfolioStocks}
          watchlistOptions={watchlistStocks}
          onClose={() => setIsModalOpen(false)}
          onDispatched={(jobId, cardId, dispatchedTicker) => {
            setActiveDispatchedJob({ jobId, cardId, ticker: dispatchedTicker })
            const params = new URLSearchParams({ view: 'kanban', job: jobId })
            if (cardId) params.set('card', cardId)
            setToastState({
              message: `ส่งคำขอวิเคราะห์หุ้น ${dispatchedTicker} เข้า Request Approve แล้ว — กรุณากดยอมรับใน Kanban ก่อนเริ่มรัน`,
              actionLabel: 'ดูสถานะใน Kanban',
              onAction: () => navigate(`/manager?${params.toString()}`),
            })
          }}
        />
      )}

      {toastState && (
        <Toast
          message={toastState.message}
          actionLabel={toastState.actionLabel}
          onAction={toastState.onAction}
          onClose={() => setToastState(null)}
        />
      )}
    </div>
  )
}
