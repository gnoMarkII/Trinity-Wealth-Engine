import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { api, ApiError } from '../api/client'
import type {
  FundCompareResponseDTO,
  FundConstituentsDTO,
  FundPerformanceDTO,
  FundSearchItemDTO,
} from '../api/types'
import { Toast } from '../components/common/Toast'
import { TopLoadingRibbon } from '../components/ui/FlowSkeleton'
import FundComparePicker from '../components/funds/FundComparePicker'
import FundCompareTable from '../components/funds/FundCompareTable'
import FundCorrelationMatrix, { type FundPair } from '../components/funds/FundCorrelationMatrix'
import FundNavChart from '../components/funds/FundNavChart'
import FundOverlapPanel from '../components/funds/FundOverlapPanel'
import FundPerformanceCards from '../components/funds/FundPerformanceCards'
import type { FundTimeframe } from '../components/funds/fundConstants'
import WatchlistModal, { type WatchlistDraft } from '../components/portfolio/Modals/WatchlistModal'
import {
  BriefcasePortfolioIcon,
  ChartTrendIcon,
  GlobeMacroIcon,
  SearchIcon,
  SparklesIcon,
  StarIcon,
} from '../components/ui/AppIcons'
import { isPvdHolding } from '../lib/pvdPresentation'

function parseCompareParam(raw: string | null): string[] {
  if (!raw) return []
  const seen = new Set<string>()
  const out: string[] = []
  for (const part of raw.split(',')) {
    const clean = part.trim()
    if (!clean) continue
    const key = clean.toUpperCase()
    if (seen.has(key)) continue
    seen.add(key)
    out.push(clean)
    if (out.length >= 4) break
  }
  return out
}

export default function Funds() {
  const params = useParams()
  const navigate = useNavigate()
  const [searchParams, setSearchParams] = useSearchParams()

  // React Router already decodes splat param '*' — do NOT double-decode.
  const routeSymbol = (params['*'] ?? '').trim()
  const portfolioId = searchParams.get('portfolio')?.trim() || 'default'
  const compareSymbols = useMemo(
    () => parseCompareParam(searchParams.get('compare')),
    [searchParams],
  )
  const isCompareMode = compareSymbols.length >= 2

  const [timeframe, setTimeframe] = useState<FundTimeframe>('3Y')
  const [showBenchmark, setShowBenchmark] = useState(false)
  const [searchQuery, setSearchQuery] = useState('')
  const [searchResults, setSearchResults] = useState<FundSearchItemDTO[]>([])
  const [searching, setSearching] = useState(false)

  const [heldFunds, setHeldFunds] = useState<Array<{ symbol: string; name: string }>>([])
  const [watchlistedFunds, setWatchlistedFunds] = useState<Array<{ symbol: string; name: string }>>([])

  const [perfData, setPerfData] = useState<FundPerformanceDTO | null>(null)
  const [perfLoading, setPerfLoading] = useState(false)
  const [perfError, setPerfError] = useState<{ status: number | null; message: string } | null>(null)
  const [constituents, setConstituents] = useState<FundConstituentsDTO | null>(null)
  const [constituentsLoading, setConstituentsLoading] = useState(false)

  const [compareData, setCompareData] = useState<FundCompareResponseDTO | null>(null)
  const [fundPair, setFundPair] = useState<FundPair | null>(null)
  // A pair chosen earlier counts only while both funds are still compared.
  const shownPair = fundPair && fundPair.every((s) => compareData?.funds?.some((f) => f.symbol === s)) ? fundPair : null
  const [compareLoading, setCompareLoading] = useState(false)
  const [compareError, setCompareError] = useState<{ status: number | null; message: string } | null>(null)

  const [reloadTick, setReloadTick] = useState(0)
  const [watchlistDraft, setWatchlistDraft] = useState<WatchlistDraft | null>(null)
  const [toast, setToast] = useState<{ message: string; type: 'success' | 'error' } | null>(null)
  const [highlightComparePicker, setHighlightComparePicker] = useState(false)
  const reqSeqRef = useRef(0)
  const constSeqRef = useRef(0)
  const comparePickerRef = useRef<HTMLDivElement>(null)
  const compareInputRef = useRef<HTMLInputElement>(null)
  const highlightTimerRef = useRef<number | null>(null)

  useEffect(() => {
    return () => {
      if (highlightTimerRef.current !== null) window.clearTimeout(highlightTimerRef.current)
    }
  }, [])

  // Load quick-pick funds from portfolio & watchlist
  useEffect(() => {
    let cancelled = false
    api
      .getActualPortfolioState(false, false, portfolioId)
      .then((state) => {
        if (cancelled) return
        const items = (state.holdings ?? [])
          .filter((h) => h.asset_type === 'Fund' || isPvdHolding(h) || h.symbol.startsWith('PVD_'))
          .map((h) => ({ symbol: h.symbol, name: h.company_name || h.symbol }))
        setHeldFunds(items)
      })
      .catch(() => {
        if (!cancelled) setHeldFunds([])
      })

    api
      .getActualWatchlist(portfolioId)
      .then((wl) => {
        if (cancelled) return
        const items = (wl.items ?? [])
          .filter((item) => item.asset_type === 'ETF' || item.asset_type === 'Fund')
          .map((item) => ({ symbol: item.symbol, name: item.notes || item.symbol }))
        setWatchlistedFunds(items)
      })
      .catch(() => {
        if (!cancelled) setWatchlistedFunds([])
      })

    return () => {
      cancelled = true
    }
  }, [portfolioId])

  // Live catalog search (debounced 250ms)
  useEffect(() => {
    const trimmed = searchQuery.trim()
    if (!trimmed) {
      setSearchResults([])
      return
    }
    let cancelled = false
    const timer = window.setTimeout(() => {
      setSearching(true)
      api
        .searchFunds(trimmed, 15)
        .then((items) => {
          if (!cancelled) setSearchResults(items)
        })
        .catch(() => {
          if (!cancelled) setSearchResults([])
        })
        .finally(() => {
          if (!cancelled) setSearching(false)
        })
    }, 250)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [searchQuery])

  useEffect(() => {
    setShowBenchmark(false)
    setPerfData(null)
    setPerfError(null)
  }, [routeSymbol])

  // Constituents depend only on symbol & portfolio (not timeframe or benchmark toggle)
  useEffect(() => {
    if (!routeSymbol || isCompareMode) return
    const seq = ++constSeqRef.current
    setConstituentsLoading(true)
    api
      .getFundConstituents(routeSymbol, portfolioId)
      .then((res) => {
        if (constSeqRef.current === seq) setConstituents(res)
      })
      .catch(() => {
        if (constSeqRef.current === seq) setConstituents(null)
      })
      .finally(() => {
        if (constSeqRef.current === seq) setConstituentsLoading(false)
      })
  }, [routeSymbol, portfolioId, isCompareMode])

  // Single-fund performance (keep previous data softly visible while refreshing timeframe/benchmark)
  useEffect(() => {
    if (!routeSymbol || isCompareMode) return
    const seq = ++reqSeqRef.current
    setPerfLoading(true)
    setPerfError(null)
    api
      .getFundPerformance(routeSymbol, timeframe, portfolioId, reloadTick > 0, showBenchmark)
      .then((res) => {
        if (reqSeqRef.current !== seq) return
        setPerfData(res)
      })
      .catch((err: unknown) => {
        if (reqSeqRef.current !== seq) return
        setPerfData(null)
        const status = err instanceof ApiError ? err.status : null
        setPerfError({
          status,
          message:
            status === 404
              ? `ไม่พบข้อมูลกองทุน ${routeSymbol} ในระบบ`
              : err instanceof Error && err.message
                ? `แหล่งข้อมูล NAV ไม่พร้อมใช้งาน: ${err.message}`
                : 'แหล่งข้อมูล NAV ไม่พร้อมใช้งานในขณะนี้',
        })
      })
      .finally(() => {
        if (reqSeqRef.current === seq) setPerfLoading(false)
      })
  }, [routeSymbol, timeframe, portfolioId, isCompareMode, reloadTick, showBenchmark])

  // Multi-fund compare
  useEffect(() => {
    if (!isCompareMode) {
      setCompareData(null)
      setCompareError(null)
      return
    }
    const seq = ++reqSeqRef.current
    setCompareLoading(true)
    setCompareError(null)
    api
      .compareFunds({
        symbols: compareSymbols,
        timeframe,
        portfolio_id: portfolioId,
      })
      .then((res) => {
        if (reqSeqRef.current !== seq) return
        setCompareData(res)
      })
      .catch((err: unknown) => {
        if (reqSeqRef.current !== seq) return
        setCompareData(null)
        const status = err instanceof ApiError ? err.status : null
        setCompareError({
          status,
          message:
            err instanceof Error && err.message
              ? err.message
              : 'ไม่สามารถเปรียบเทียบกองทุนได้ในขณะนี้',
        })
      })
      .finally(() => {
        if (reqSeqRef.current === seq) setCompareLoading(false)
      })
  }, [isCompareMode, compareSymbols, timeframe, portfolioId, reloadTick])

  const openSingleFund = useCallback(
    (sym: string) => {
      const nextParams = new URLSearchParams()
      if (portfolioId && portfolioId !== 'default') {
        nextParams.set('portfolio', portfolioId)
      }
      const qs = nextParams.toString()
      navigate(`/funds/${encodeURIComponent(sym)}${qs ? `?${qs}` : ''}`)
      setSearchQuery('')
      setSearchResults([])
    },
    [navigate, portfolioId],
  )

  const updateCompareList = useCallback(
    (nextList: string[]) => {
      const nextParams = new URLSearchParams(searchParams)
      if (nextList.length > 0) {
        nextParams.set('compare', nextList.join(','))
      } else {
        nextParams.delete('compare')
      }
      setSearchParams(nextParams, { replace: true })
    },
    [searchParams, setSearchParams],
  )

  const handleAddCompare = useCallback(
    (sym: string) => {
      const clean = sym.trim()
      if (!clean) return
      const existing = new Set(compareSymbols.map((s) => s.toUpperCase()))
      if (existing.has(clean.toUpperCase()) || compareSymbols.length >= 4) return
      const baseList =
        compareSymbols.length === 0 && routeSymbol && routeSymbol.toUpperCase() !== clean.toUpperCase()
          ? [routeSymbol, clean]
          : [...compareSymbols, clean]
      updateCompareList(baseList.slice(0, 4))
    },
    [compareSymbols, routeSymbol, updateCompareList],
  )

  const handleRemoveCompare = useCallback(
    (sym: string) => {
      const next = compareSymbols.filter((s) => s.toUpperCase() !== sym.toUpperCase())
      updateCompareList(next)
    },
    [compareSymbols, updateCompareList],
  )

  const handleAskHermes = () => {
    const targetText = isCompareMode
      ? `ช่วยวิเคราะห์เปรียบเทียบกองทุน ${compareSymbols.join(', ')} ในกรอบเวลา ${timeframe} โดยเน้นความคุ้มค่าต่อความเสี่ยง (Volatility, Max Drawdown, Weekly Correlation และ Overlap)`
      : `ช่วยวิเคราะห์กองทุนรวม ${routeSymbol}${perfData?.name_th ? ` (${perfData.name_th})` : ''} กรอบเวลา ${timeframe} ทั้งผลตอบแทน ความเสี่ยง (Volatility, Max Drawdown) และไส้ในกองทุน`
    navigate('/manager', { state: { prefillPrompt: targetText } })
  }

  const pickerSymbols = isCompareMode
    ? compareSymbols
    : compareSymbols.length === 1
      ? compareSymbols
      : routeSymbol
        ? [routeSymbol]
        : []

  const quickCompareSuggestions = useMemo(() => {
    const seen = new Set<string>()
    const out: Array<{ symbol: string; name?: string }> = []
    for (const item of [...heldFunds, ...watchlistedFunds]) {
      const key = item.symbol.toUpperCase()
      if (seen.has(key)) continue
      seen.add(key)
      out.push(item)
    }
    return out
  }, [heldFunds, watchlistedFunds])

  const handleStartCompare = useCallback(() => {
    if (routeSymbol && compareSymbols.length === 0) {
      updateCompareList([routeSymbol])
    }
    setHighlightComparePicker(true)
    if (highlightTimerRef.current !== null) window.clearTimeout(highlightTimerRef.current)
    highlightTimerRef.current = window.setTimeout(() => {
      setHighlightComparePicker(false)
    }, 1500)
    if (typeof comparePickerRef.current?.scrollIntoView === 'function') {
      comparePickerRef.current.scrollIntoView({ behavior: 'smooth', block: 'center' })
    }
    window.setTimeout(() => {
      compareInputRef.current?.focus()
    }, 80)
  }, [routeSymbol, compareSymbols.length, updateCompareList])

  return (
    <div className="h-full overflow-y-auto custom-scrollbar p-4 sm:p-5 lg:p-6 space-y-5">
      {/* Header & Global Search */}
      <div className="rounded-2xl border border-edge bg-surface-1 p-4 sm:p-5 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-sky-100 text-sky-700 border border-sky-200/80 shadow-sm">
              <ChartTrendIcon className="w-5 h-5" aria-hidden="true" />
            </span>
            <div>
              <h1 className="text-base sm:text-lg font-extrabold tracking-tight text-slate-900">
                Fund Analysis &amp; Compare
              </h1>
              <p className="text-xs text-slate-500">
                วิเคราะห์ผลตอบแทน ความเสี่ยง ไส้ใน และเปรียบเทียบกองทุนรวมไทย (2–4 กอง)
              </p>
            </div>
          </div>

          {(routeSymbol || isCompareMode) && (
            <button
              type="button"
              onClick={handleAskHermes}
              className="inline-flex items-center gap-1.5 rounded-xl bg-slate-900 px-3.5 py-2 text-xs font-bold text-white hover:bg-slate-800 shadow-sm transition-colors"
            >
              <SparklesIcon className="w-3.5 h-3.5 text-sky-300" aria-hidden="true" />
              <span>ถาม Hermes วิเคราะห์</span>
            </button>
          )}
        </div>

        {/* Search Input */}
        <div className="relative max-w-2xl">
          <div className="flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-2 shadow-sm focus-within:border-sky-400">
            <SearchIcon className="h-4 w-4 text-slate-400 shrink-0" aria-hidden="true" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="ค้นหากองทุนรวมไทยด้วยรหัสหรือชื่อ (เช่น B-GLOBAL, K-USXNDQ, KT70/30-NT)..."
              aria-label="ค้นหากองทุนรวมไทย"
              className="w-full bg-transparent text-xs sm:text-sm text-slate-900 outline-none placeholder:text-slate-400"
            />
          </div>
          {searchQuery.trim() && (
            <div className="absolute left-0 right-0 z-30 mt-1 max-h-64 overflow-y-auto rounded-xl border border-slate-200 bg-white shadow-xl">
              {searching ? (
                <div className="px-4 py-3 text-xs text-slate-500">กำลังค้นหา...</div>
              ) : searchResults.length === 0 ? (
                <div className="px-4 py-3 text-xs text-slate-500">ไม่พบกองทุนที่ตรงกับคำค้น</div>
              ) : (
                searchResults.map((item) => (
                  <button
                    key={item.fund_id || item.symbol}
                    type="button"
                    onClick={() => openSingleFund(item.symbol)}
                    className="flex w-full items-start justify-between gap-2 px-4 py-2.5 text-left text-xs hover:bg-sky-50 border-b border-slate-100 last:border-b-0"
                  >
                    <div className="min-w-0">
                      <div className="font-mono font-bold text-slate-900">{item.symbol}</div>
                      <div className="truncate text-[11px] text-slate-500">{item.name}</div>
                    </div>
                    <span className="shrink-0 text-[11px] font-bold text-sky-600">เปิดดู →</span>
                  </button>
                ))
              )}
            </div>
          )}
        </div>

        {/* Quick Picks */}
        {(heldFunds.length > 0 || watchlistedFunds.length > 0) && (
          <div className="space-y-2">
            {heldFunds.length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="inline-flex items-center gap-1 text-[11px] font-bold text-slate-500 mr-1">
                  <BriefcasePortfolioIcon className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>กองทุนในพอร์ต:</span>
                </span>
                {heldFunds.map((f) => (
                  <button
                    key={f.symbol}
                    type="button"
                    onClick={() => openSingleFund(f.symbol)}
                    className={`rounded-lg border px-2.5 py-1 text-[11px] font-mono font-semibold transition-colors ${
                      routeSymbol === f.symbol && !isCompareMode
                        ? 'border-sky-600 bg-sky-600 text-white'
                        : 'border-slate-200 bg-white text-slate-700 hover:bg-sky-50'
                    }`}
                  >
                    {f.symbol}
                  </button>
                ))}
              </div>
            )}
            {watchlistedFunds.length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="inline-flex items-center gap-1 text-[11px] font-bold text-slate-500 mr-1">
                  <StarIcon className="w-3.5 h-3.5 text-amber-500" aria-hidden="true" />
                  <span>Watchlist:</span>
                </span>
                {watchlistedFunds.map((f) => (
                  <button
                    key={f.symbol}
                    type="button"
                    onClick={() => openSingleFund(f.symbol)}
                    className="rounded-lg border border-amber-200 bg-amber-50/70 px-2.5 py-1 text-[11px] font-mono font-semibold text-amber-900 hover:bg-amber-100"
                  >
                    {f.symbol}
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Compare Picker (always visible when browsing a fund or comparing) */}
      {(routeSymbol || compareSymbols.length > 0) && (
        <FundComparePicker
          selectedSymbols={pickerSymbols}
          onAddSymbol={handleAddCompare}
          onRemoveSymbol={handleRemoveCompare}
          containerRef={comparePickerRef}
          inputRef={compareInputRef}
          highlighted={highlightComparePicker}
          quickSuggestions={quickCompareSuggestions}
        />
      )}

      {/* Main Content */}
      {isCompareMode ? (
        <div className="space-y-4">
          {compareLoading && (
            <TopLoadingRibbon
              label={`กำลังเปรียบเทียบ ${compareSymbols.length} กองทุนและคำนวณสหสัมพันธ์รายสัปดาห์...`}
            />
          )}
          <FundNavChart
            points={[]}
            timeframe={timeframe}
            onTimeframeChange={setTimeframe}
            loading={compareLoading}
            loadingLabel={`กำลังคำนวณกราฟเปรียบเทียบ ${compareSymbols.length} กองทุน...`}
            errorMessage={compareError?.message ?? null}
            errorStatus={compareError?.status ?? null}
            onRetry={() => setReloadTick((t) => t + 1)}
            compareSeries={compareData?.normalized_series ?? []}
            compareSymbols={compareData?.funds?.map((f) => f.symbol) ?? compareSymbols}
            height={260}
          />
          {compareData && (
            <>
              <FundCompareTable
                funds={compareData.funds ?? []}
                timeframe={timeframe}
                currencyWarning={compareData.currency_warning_th}
                alignedStartDate={compareData.aligned_start_date}
                alignedEndDate={compareData.aligned_end_date}
              />
              <div className="grid gap-4 lg:grid-cols-2">
                <FundCorrelationMatrix
                  symbols={(compareData.funds ?? []).map((f) => f.symbol)}
                  correlations={compareData.correlations ?? []}
                  correlationWindow={compareData.correlation_window}
                  selected={shownPair}
                  onSelect={setFundPair}
                />
                <FundOverlapPanel
                  symbols={(compareData.funds ?? []).map((f) => f.symbol)}
                  overlaps={compareData.overlapping_holdings ?? []}
                  pair={shownPair}
                  onClearPair={() => setFundPair(null)}
                />
              </div>
            </>
          )}
        </div>
      ) : routeSymbol ? (
        <div className="space-y-4">
          {/* Single-Fund Header Card */}
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm flex flex-wrap items-start justify-between gap-3">
            <div className="space-y-1 min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="font-mono text-lg font-extrabold text-slate-900">{routeSymbol}</h2>
                {constituents?.master_fund_ticker && (
                  <span className="rounded-md bg-sky-600 px-2 py-0.5 font-mono text-[11px] font-bold text-white">
                    Master: {constituents.master_fund_ticker}
                  </span>
                )}
              </div>
              {perfData?.name_th && (
                <p className="text-xs font-medium text-slate-600">{perfData.name_th}</p>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {constituents?.master_fund_ticker && constituents.has_master_price && (
                <button
                  type="button"
                  aria-pressed={showBenchmark}
                  onClick={() => setShowBenchmark((prev) => !prev)}
                  className={`rounded-lg border px-3 py-1.5 text-xs font-bold transition-colors ${
                    showBenchmark
                      ? 'border-emerald-600 bg-emerald-600 text-white'
                      : 'border-emerald-200 bg-emerald-50 text-emerald-800 hover:bg-emerald-100'
                  }`}
                >
                  เทียบกองแม่ ({constituents.master_fund_ticker})
                </button>
              )}
              <button
                type="button"
                onClick={() =>
                  setWatchlistDraft({
                    symbol: routeSymbol,
                    asset_type: 'ETF',
                    notes: perfData?.name_th ?? null,
                  })
                }
                className="inline-flex items-center gap-1 rounded-lg border border-amber-200 bg-amber-50 px-3 py-1.5 text-xs font-bold text-amber-900 hover:bg-amber-100"
              >
                <StarIcon className="w-3.5 h-3.5" aria-hidden="true" />
                <span>เพิ่ม Watchlist</span>
              </button>
              <button
                type="button"
                onClick={handleStartCompare}
                className="rounded-lg border border-sky-200 bg-sky-50 px-3 py-1.5 text-xs font-bold text-sky-800 hover:bg-sky-100"
              >
                + เทียบกองทุน
              </button>
            </div>
          </div>

          {perfLoading && (
            <TopLoadingRibbon
              label={
                showBenchmark
                  ? `กำลังดึงข้อมูลกองแม่ (${constituents?.master_fund_ticker ?? 'ETF'}) และอัตราแลกเปลี่ยน USD/THB รายวัน...`
                  : `กำลังดึงข้อมูลผลตอบแทนและความเสี่ยงของ ${routeSymbol}...`
              }
            />
          )}

          {perfLoading && !perfData ? (
            <div
              className="space-y-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm"
              aria-label="กำลังโหลดผลตอบแทนกองทุน"
            >
              <div className="h-11 rounded-xl animate-shimmer" />
              <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-2">
                {Array.from({ length: 8 }).map((_, i) => (
                  <div key={i} className="h-14 rounded-lg animate-shimmer" />
                ))}
              </div>
              <div className="grid grid-cols-3 gap-2">
                {Array.from({ length: 3 }).map((_, i) => (
                  <div key={i} className="h-16 rounded-xl animate-shimmer" />
                ))}
              </div>
            </div>
          ) : perfData ? (
            <div className={perfLoading ? 'opacity-60 transition-opacity' : 'transition-opacity'}>
              <FundPerformanceCards data={perfData} />
            </div>
          ) : null}

          {showBenchmark && perfData?.benchmark_overlay && perfData.benchmark_overlay.status !== 'AVAILABLE' && (
            <div
              role="status"
              className="rounded-xl border border-amber-200 bg-amber-50 px-3.5 py-2 text-xs font-medium text-amber-900"
            >
              {perfData.benchmark_overlay.note_th}
            </div>
          )}

          {showBenchmark && perfData?.benchmark_overlay?.status === 'AVAILABLE' && (() => {
            const ov = perfData.benchmark_overlay
            return (
              <div className="rounded-xl border border-emerald-200 bg-emerald-50/60 p-3.5 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="font-bold text-emerald-900">
                    Tracking Difference vs {ov.master_ticker} ({ov.fx_converted ? ov.target_currency : 'USD'})
                  </span>
                  {ov.aligned_start_date && ov.aligned_end_date && (
                    <span className="font-mono text-[10px] text-emerald-800">
                      {ov.aligned_start_date} – {ov.aligned_end_date}
                    </span>
                  )}
                </div>
                <div className="grid grid-cols-3 gap-2 text-center">
                  <div className="rounded-lg bg-white border border-emerald-100 px-2.5 py-1.5">
                    <div className="text-[10px] text-slate-500">กองทุน</div>
                    <div className="font-mono text-xs font-extrabold text-slate-900">
                      {ov.fund_window_return_pct != null ? `${ov.fund_window_return_pct >= 0 ? '+' : ''}${ov.fund_window_return_pct.toFixed(2)}%` : 'N/A'}
                    </div>
                  </div>
                  <div className="rounded-lg bg-white border border-emerald-100 px-2.5 py-1.5">
                    <div className="text-[10px] text-slate-500">กองแม่ ({ov.fx_converted ? 'Adj+FX' : 'Adj USD'})</div>
                    <div className="font-mono text-xs font-extrabold text-slate-900">
                      {ov.benchmark_window_return_pct != null ? `${ov.benchmark_window_return_pct >= 0 ? '+' : ''}${ov.benchmark_window_return_pct.toFixed(2)}%` : 'N/A'}
                    </div>
                  </div>
                  <div className="rounded-lg bg-white border border-emerald-100 px-2.5 py-1.5">
                    <div className="text-[10px] text-slate-500">ส่วนต่าง</div>
                    <div className="font-mono text-xs font-extrabold text-sky-800">
                      {ov.tracking_difference_pct != null ? `${ov.tracking_difference_pct >= 0 ? '+' : ''}${ov.tracking_difference_pct.toFixed(2)}%` : 'N/A'}
                    </div>
                  </div>
                </div>
                <p className="text-[11px] text-emerald-900/90">{ov.note_th}</p>
              </div>
            )
          })()}

          {showBenchmark && perfData?.benchmark_overlay?.status === 'AVAILABLE' ? (
            <FundNavChart
              points={[]}
              timeframe={timeframe}
              onTimeframeChange={setTimeframe}
              currency={perfData.currency}
              loading={perfLoading}
              loadingLabel={`กำลังอัปเดตกราฟเทียบกองแม่ (${timeframe})...`}
              errorMessage={perfError?.message ?? null}
              errorStatus={perfError?.status ?? null}
              onRetry={() => setReloadTick((t) => t + 1)}
              compareSeries={(perfData.benchmark_overlay.aligned_series ?? []).map((pt) => ({
                date: pt.date,
                values: {
                  [routeSymbol]: pt.fund_base100,
                  [perfData.benchmark_overlay!.master_ticker]: pt.benchmark_base100,
                },
              }))}
              compareSymbols={[routeSymbol, perfData.benchmark_overlay.master_ticker]}
              height={250}
            />
          ) : (
            <FundNavChart
              points={perfData?.nav_series ?? []}
              timeframe={timeframe}
              onTimeframeChange={setTimeframe}
              currency={perfData?.currency ?? 'THB'}
              symbolLabel={routeSymbol}
              loading={perfLoading}
              loadingLabel={`กำลังดึงกราฟ NAV ของ ${routeSymbol} (${timeframe})...`}
              errorMessage={perfError?.message ?? null}
              errorStatus={perfError?.status ?? null}
              onRetry={() => setReloadTick((t) => t + 1)}
              height={250}
            />
          )}

          {/* Embedded Look-Through Panel */}
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-2">
              <h3 className="text-xs font-bold text-slate-900 flex items-center gap-1.5">
                <GlobeMacroIcon className="w-4 h-4 text-sky-600" aria-hidden="true" />
                <span>ไส้ในกองทุน (Look-Through Constituents)</span>
              </h3>
              {constituents?.as_of_date && (
                <span className="text-[11px] font-mono text-slate-500">ณ วันที่ {constituents.as_of_date}</span>
              )}
            </div>

            {constituentsLoading ? (
              <div className="h-24 animate-pulse rounded-lg bg-slate-100" />
            ) : !constituents ? (
              <p className="text-xs text-slate-500 py-4 text-center">
                ไม่พบข้อมูลไส้ในของกองทุน {routeSymbol}
              </p>
            ) : (
              <div className="grid gap-4 lg:grid-cols-2">
                <div className="space-y-2">
                  <h4 className="text-[11px] font-bold uppercase tracking-wide text-slate-500">
                    Top Holdings
                  </h4>
                  {(constituents.top_holdings ?? []).length === 0 ? (
                    <p className="text-xs text-slate-500">ไม่มีข้อมูลหุ้นรายตัว</p>
                  ) : (
                    <div className="space-y-1.5">
                      {(constituents.top_holdings ?? []).slice(0, 10).map((h, i) => (
                        <div key={`${h.ticker ?? h.name}-${i}`} className="flex items-center justify-between text-xs gap-2">
                          <span className="truncate text-slate-800">
                            {h.ticker && (
                              <span className="mr-1.5 font-mono font-bold text-sky-700">{h.ticker}</span>
                            )}
                            {h.name}
                          </span>
                          <span className="font-mono font-bold text-slate-700 shrink-0">
                            {Number(h.percent).toFixed(2)}%
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <div className="space-y-2">
                  <h4 className="text-[11px] font-bold uppercase tracking-wide text-slate-500">
                    Sector Breakdown
                  </h4>
                  {(constituents.sector_breakdown ?? []).length === 0 ? (
                    <p className="text-xs text-slate-500">ไม่มีข้อมูลสัดส่วนอุตสาหกรรม</p>
                  ) : (
                    <div className="space-y-1.5">
                      {(constituents.sector_breakdown ?? []).slice(0, 8).map((s, i) => (
                        <div key={`${s.sector_name_en}-${i}`} className="flex items-center justify-between text-xs gap-2">
                          <span className="truncate text-slate-700">{s.sector_name_en || s.sector_name_th}</span>
                          <span className="font-mono font-bold text-slate-700 shrink-0">
                            {Number(s.percent).toFixed(2)}%
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      ) : (
        <div className="rounded-2xl border border-dashed border-slate-300 bg-white/80 p-10 text-center space-y-2">
          <SearchIcon className="w-8 h-8 text-slate-400 mx-auto" aria-hidden="true" />
          <h2 className="text-sm font-bold text-slate-800">เลือกกองทุนเพื่อเริ่มวิเคราะห์</h2>
          <p className="text-xs text-slate-500">
            พิมพ์รหัสหรือชื่อกองทุนด้านบน หรือเลือกจากกองทุนในพอร์ต/Watchlist ของคุณ
          </p>
        </div>
      )}

      {watchlistDraft && (
        <WatchlistModal
          portfolioId={portfolioId}
          initialDraft={watchlistDraft}
          onClose={() => setWatchlistDraft(null)}
          onSuccess={() => {
            setWatchlistDraft(null)
            setToast({ message: `เพิ่ม ${watchlistDraft.symbol} เข้า Watchlist แล้ว`, type: 'success' })
          }}
        />
      )}

      {toast && <Toast message={toast.message} type={toast.type} onClose={() => setToast(null)} />}
    </div>
  )
}
