import { useCallback, useEffect, useRef, useState } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'
import { api, ApiError } from '../api/client'
import type {
  AuctionDemandSnapshotDTO,
  CommodityVolSnapshotDTO,
  CryptoMacroLiquidityDTO,
  FinancialStressResponseDTO,
  GlobalPolicyRatesResponseDTO,
  MacroDashboardDTO,
  MarketBreadthDTO,
  MarketValuationDTO,
  MetalsCotResponseDTO,
  ThaiFundFlowDTO,
  ThaiHardDataSnapshotDTO,
  ThaiPublicDebtDTO,
  ThaiRetailGoldDTO,
  ThaiYieldCurveDTO,
  TreasuryYieldCurveDTO,
  UsNationalDebtDTO,
} from '../api/types'
import MacroReferenceDrawer from '../components/MacroReferenceDrawer'
import { countStaleObservables } from '../lib/macroFreshness'
import { MacroGlossaryDrawer } from '../components/macro/explainer/MacroGlossaryDrawer'
import Toast from '../components/common/Toast'
import { MacroRegionTabs, type MacroRegionTab } from '../components/macro/cockpit/MacroRegionTabs'
import { AiBriefingCard } from '../components/macro/cockpit/AiBriefingCard'
import { AiAnalysisSection } from '../components/macro/cockpit/AiAnalysisSection'
import { UsMacroSection } from '../components/macro/cockpit/UsMacroSection'
import { ThailandMacroSection } from '../components/macro/cockpit/ThailandMacroSection'
import { CrossBorderSection } from '../components/macro/cockpit/CrossBorderSection'
import { SourceProvenanceBadge } from '../components/macro/cockpit/SourceProvenanceBadge'
import { MacroNotebookLMExport } from '../components/macro/cockpit/MacroNotebookLMExport'
import {
  DEFAULT_MACRO_FONT_SCALE,
  getMacroFontScaleOption,
  readInitialMacroFontScale,
  saveMacroFontScale,
  stepMacroFontScale,
  type MacroFontScale,
} from '../components/macro/cockpit/macroFontScale'
import {
  BookOpenIcon,
  CompassIcon,
  MicStageIcon,
  RefreshIcon,
  ScrollHistoryIcon,
} from '../components/ui/AppIcons'

const VIEW_MODE_STORAGE_KEY = 'macro_view_mode'

function readInitialViewMode(): 'easy' | 'pro' {
  try {
    const saved = window.localStorage.getItem(VIEW_MODE_STORAGE_KEY)
    if (saved === 'pro' || saved === 'easy') return saved
  } catch {
    // ignore storage restrictions
  }
  return 'easy'
}

export default function Macro() {
  const navigate = useNavigate()
  const [searchParams, setSearchParams] = useSearchParams()

  // 1. Tab state synced with URL query (?tab=ai | us | th | cross-border)
  const tabParam = searchParams.get('tab') as MacroRegionTab | null
  const activeTab: MacroRegionTab =
    tabParam && ['ai', 'us', 'th', 'cross-border'].includes(tabParam) ? tabParam : 'ai'

  const handleTabChange = (nextTab: MacroRegionTab) => {
    setSearchParams({ tab: nextTab }, { replace: true })
  }

  // Global Easy / Pro Mode (Default = 'easy' per user confirmation)
  const [viewMode, setViewMode] = useState<'easy' | 'pro'>(readInitialViewMode)
  const handleViewModeChange = (nextMode: 'easy' | 'pro') => {
    setViewMode(nextMode)
    try {
      window.localStorage.setItem(VIEW_MODE_STORAGE_KEY, nextMode)
    } catch {
      // ignore storage errors
    }
  }

  // Optical Font Scale (Scoped to Macro content, Default = 'comfortable' 112%)
  const [fontScale, setFontScale] = useState<MacroFontScale>(readInitialMacroFontScale)
  const activeFontOption = getMacroFontScaleOption(fontScale)
  const handleFontScaleChange = (nextScale: MacroFontScale) => {
    setFontScale(nextScale)
    saveMacroFontScale(nextScale)
  }

  // 2. Independent AI Dashboard state (isolated from market provider failures)
  const [aiData, setAiData] = useState<MacroDashboardDTO | null>(null)
  const [aiLoading, setAiLoading] = useState(true)
  const [aiError, setAiError] = useState<string | null>(null)

  // 3. Core Live Vitals (US Yield Curve + Global Policy Rates)
  const [yieldCurve, setYieldCurve] = useState<TreasuryYieldCurveDTO | null>(null)
  const [loadingYield, setLoadingYield] = useState(false)
  const [errorYield, setErrorYield] = useState<string | null>(null)

  const [globalPolicyRates, setGlobalPolicyRates] = useState<GlobalPolicyRatesResponseDTO | null>(null)
  const [loadingPolicy, setLoadingPolicy] = useState(false)
  const [errorPolicy, setErrorPolicy] = useState<string | null>(null)

  // US Deep Observables (Lazy-loaded on 'us' tab)
  const [financialStress, setFinancialStress] = useState<FinancialStressResponseDTO | null>(null)
  const [loadingStress, setLoadingStress] = useState(false)
  const [errorStress, setErrorStress] = useState<string | null>(null)
  const [metalsCot, setMetalsCot] = useState<MetalsCotResponseDTO | null>(null)
  const [commodityVol, setCommodityVol] = useState<CommodityVolSnapshotDTO[] | null>(null)
  const [auctionDemandNote, setAuctionDemandNote] = useState<AuctionDemandSnapshotDTO | null>(null)
  const [auctionDemandBill, setAuctionDemandBill] = useState<AuctionDemandSnapshotDTO | null>(null)
  const [nationalDebt, setNationalDebt] = useState<UsNationalDebtDTO[] | null>(null)
  const [cryptoLiquidity, setCryptoLiquidity] = useState<CryptoMacroLiquidityDTO | null>(null)
  const [loadingCrypto, setLoadingCrypto] = useState(false)

  // Thai Market Observables & Keyless Hard Data (Lazy-loaded on 'th' / 'cross-border')
  const [flow, setFlow] = useState<ThaiFundFlowDTO | null>(null)
  const [gold, setGold] = useState<ThaiRetailGoldDTO | null>(null)
  const [valuation, setValuation] = useState<MarketValuationDTO | null>(null)
  const [breadth, setBreadth] = useState<MarketBreadthDTO | null>(null)
  const [thaiYieldCurve, setThaiYieldCurve] = useState<ThaiYieldCurveDTO | null>(null)
  const [thaiPublicDebt, setThaiPublicDebt] = useState<ThaiPublicDebtDTO | null>(null)
  const [thaiHardData, setThaiHardData] = useState<ThaiHardDataSnapshotDTO | null>(null)
  const [syncingHardData, setSyncingHardData] = useState(false)
  const [loadingThai, setLoadingThai] = useState(false)
  const [errorThai, setErrorThai] = useState<string | null>(null)

  // Per-tab market issues so inactive tab issues don't clutter the user's current view
  const [issuesByTab, setIssuesByTab] = useState<Record<MacroRegionTab, string[]>>({
    ai: [],
    us: [],
    th: [],
    'cross-border': [],
  })

  // Track which tab groups have been fetched (prevents duplicate calls on tab switches)
  const loadedGroupsRef = useRef<{ core: boolean; usDeep: boolean; th: boolean }>({
    core: false,
    usDeep: false,
    th: false,
  })

  // Metadata & UI states
  const [lastMarketFetched, setLastMarketFetched] = useState<string | null>(null)
  const [isRefreshingMarket, setIsRefreshingMarket] = useState(false)
  const [isRefDrawerOpen, setIsRefDrawerOpen] = useState(false)
  const [refDrawerView, setRefDrawerView] = useState<'default' | 'stale'>('default')
  const [isGlossaryOpen, setIsGlossaryOpen] = useState(false)
  const [updating, setUpdating] = useState(false)
  const [toastState, setToastState] = useState<{
    message: string
    actionLabel?: string
    onAction?: () => void
    type?: 'info' | 'success' | 'error'
  } | null>(null)

  const stampFetchTime = () => {
    setLastMarketFetched(
      new Date().toLocaleTimeString('th-TH', { hour: '2-digit', minute: '2-digit', second: '2-digit' })
    )
  }

  // Fetch AI Report independently
  const fetchAiDashboard = useCallback(async () => {
    setAiLoading(true)
    setAiError(null)
    try {
      const res = await api.getMacroDashboard()
      setAiData(res)
    } catch (e) {
      setAiError(e instanceof ApiError ? e.message : 'ยังไม่มีบทวิเคราะห์ภาพรวมเศรษฐกิจในคลัง')
    } finally {
      setAiLoading(false)
    }
  }, [])

  // Group 1: Core Vitals (US Yield Curve + Global Policy Rates)
  const fetchCoreLiveVitals = useCallback(async () => {
    setLoadingYield(true)
    setLoadingPolicy(true)
    const issues: string[] = []

    const [ycRes, bisRes] = await Promise.all([
      Promise.resolve(api.getTreasuryYieldCurve?.())
        .then((val) => {
          setYieldCurve(val)
          setErrorYield(null)
          if (val?.is_stale) issues.push('US Yield Curve: ข้อมูลบางส่วนล้าสมัย')
          return true
        })
        .catch(() => {
          setErrorYield('ไม่สามารถเชื่อมต่อ US Treasury Yield Curve ได้')
          issues.push('US Yield Curve: ดึงข้อมูลไม่สำเร็จ')
          return false
        })
        .finally(() => setLoadingYield(false)),
      Promise.resolve(api.getGlobalPolicyRates?.())
        .then((val) => {
          setGlobalPolicyRates(val)
          setErrorPolicy(null)
          if (val?.is_stale) issues.push('Policy Rates: ข้อมูลบางส่วนล้าสมัย')
          return true
        })
        .catch(() => {
          setErrorPolicy('ไม่สามารถเชื่อมต่ออัตราดอกเบี้ยนโยบาย BIS ได้')
          issues.push('Policy Rates: ดึงข้อมูลไม่สำเร็จ')
          return false
        })
        .finally(() => setLoadingPolicy(false)),
    ])

    void ycRes
    void bisRes
    loadedGroupsRef.current.core = true
    setIssuesByTab((prev) => ({ ...prev, ai: issues, 'cross-border': issues }))
    stampFetchTime()
  }, [])

  // Group 2: US Deep Observables (Lazy-loaded on 'us' tab)
  const fetchUsDeepObservables = useCallback(async () => {
    setLoadingStress(true)
    setLoadingCrypto(true)
    const issues: string[] = []

    const pFsi = Promise.resolve(api.getFinancialStress?.())
      .then((val) => {
        setFinancialStress(val)
        setErrorStress(null)
        if (val?.is_stale) issues.push('OFR Stress: ข้อมูลบางส่วนล้าสมัย')
      })
      .catch(() => {
        setErrorStress('ไม่สามารถเชื่อมต่อ OFR Financial Stress Index ได้')
        issues.push('OFR Stress: ดึงข้อมูลไม่สำเร็จ')
      })
      .finally(() => setLoadingStress(false))

    const pCot = Promise.resolve(api.getMetalsCot?.('gold'))
      .then((val) => {
        setMetalsCot(val)
        if (val?.is_stale) issues.push('Gold COT: ข้อมูลบางส่วนล้าสมัย')
      })
      .catch(() => {
        setMetalsCot(null)
      })

    const pVol = Promise.resolve(api.getCommodityVolatility?.())
      .then((val) => {
        setCommodityVol(val)
        if (Array.isArray(val) && val.some((v) => v?.is_stale)) {
          issues.push('Commodity Volatility: ข้อมูลบางส่วนล้าสมัย')
        }
      })
      .catch(() => setCommodityVol(null))

    const pAucNote = Promise.resolve(api.getTreasuryAuctionDemand?.('Note', '10-Year'))
      .then((val) => setAuctionDemandNote(val))
      .catch(() => setAuctionDemandNote(null))

    const pAucBill = Promise.resolve(api.getTreasuryAuctionDemand?.('Bill', '13-Week'))
      .then((val) => setAuctionDemandBill(val))
      .catch(() => setAuctionDemandBill(null))

    const pDebt = Promise.resolve(api.getNationalDebt?.(30))
      .then((val) => setNationalDebt(val))
      .catch(() => setNationalDebt(null))

    const pCrypto = Promise.resolve(api.getCryptoMacroLiquidity?.())
      .then((val) => {
        setCryptoLiquidity(val)
        if (val?.is_stale) issues.push('Crypto Liquidity: ข้อมูลบางส่วนล้าสมัย')
      })
      .catch(() => setCryptoLiquidity(null))
      .finally(() => setLoadingCrypto(false))

    await Promise.all([pFsi, pCot, pVol, pAucNote, pAucBill, pDebt, pCrypto])
    loadedGroupsRef.current.usDeep = true
    setIssuesByTab((prev) => ({ ...prev, us: issues }))
    stampFetchTime()
  }, [])

  // Group 3: Thailand Observables + Keyless Hard Data (Lazy-loaded on 'th' / 'cross-border')
  const fetchThaiObservables = useCallback(async () => {
    setLoadingThai(true)
    const issues: string[] = []
    let thaiErrCount = 0

    const pFlow = Promise.resolve(api.getThaiInvestorFlow?.('SET'))
      .then((val) => {
        setFlow(val)
        if (val?.is_stale) issues.push('SET Flow: ข้อมูลบางส่วนล้าสมัย')
      })
      .catch(() => {
        setFlow(null)
        thaiErrCount++
      })

    const pGold = Promise.resolve(api.getThaiRetailGold?.())
      .then((val) => {
        setGold(val)
        if (val?.is_stale) issues.push('GTA Gold: ข้อมูลบางส่วนล้าสมัย')
      })
      .catch(() => {
        setGold(null)
        thaiErrCount++
      })

    const pVal = Promise.resolve(api.getThaiMarketValuation?.('SET'))
      .then((val) => {
        setValuation(val)
        if (val?.is_stale) issues.push('SET Valuation: ข้อมูลบางส่วนล้าสมัย')
      })
      .catch(() => {
        setValuation(null)
        thaiErrCount++
      })

    const pBreadth = Promise.resolve(api.getThaiMarketBreadth?.('SET'))
      .then((val) => {
        setBreadth(val)
        if (val?.is_stale) issues.push('SET Breadth: ข้อมูลบางส่วนล้าสมัย')
      })
      .catch(() => {
        setBreadth(null)
        thaiErrCount++
      })

    const pThYield = Promise.resolve(api.getThaiYieldCurve?.())
      .then((val) => {
        setThaiYieldCurve(val)
        if (val?.is_stale) issues.push('ThaiBMA Yield Curve: ข้อมูลบางส่วนล้าสมัย')
      })
      .catch(() => {
        setThaiYieldCurve(null)
        thaiErrCount++
      })

    const pThDebt = Promise.resolve(api.getThaiPublicDebt?.())
      .then((val) => {
        setThaiPublicDebt(val)
        if (val?.is_stale) issues.push('Thai Public Debt: ข้อมูลบางส่วนล้าสมัย')
      })
      .catch(() => {
        setThaiPublicDebt(null)
        thaiErrCount++
      })

    const pHardData = Promise.resolve(api.getThaiHardData?.())
      .then((val) => {
        if (val) setThaiHardData(val)
      })
      .catch(() => {
        // Hard data endpoint optional in legacy mocks
      })

    await Promise.all([pFlow, pGold, pVal, pBreadth, pThYield, pThDebt, pHardData])

    if (thaiErrCount > 0) {
      setErrorThai(`มีข้อมูลตลาดไทย ${thaiErrCount} รายการที่ไม่สามารถดึงได้`)
    } else {
      setErrorThai(null)
    }
    setLoadingThai(false)
    loadedGroupsRef.current.th = true
    setIssuesByTab((prev) => ({ ...prev, th: issues }))
    stampFetchTime()
  }, [])

  // Initial mount: load ONLY AI report + Core live vitals (3 calls instead of 19!)
  useEffect(() => {
    void fetchAiDashboard()
    void fetchCoreLiveVitals()
  }, [fetchAiDashboard, fetchCoreLiveVitals])

  // Lazy load tab-specific providers when the user visits that tab for the first time
  useEffect(() => {
    if (activeTab === 'us' && !loadedGroupsRef.current.usDeep) {
      void fetchUsDeepObservables()
    } else if ((activeTab === 'th' || activeTab === 'cross-border') && !loadedGroupsRef.current.th) {
      void fetchThaiObservables()
    }
  }, [activeTab, fetchUsDeepObservables, fetchThaiObservables])

  // Fallback to 'us' tab if initial AI load completed without report and user did not explicitly choose ?tab
  useEffect(() => {
    if (!aiLoading && !aiData && !tabParam) {
      setSearchParams({ tab: 'us' }, { replace: true })
    }
  }, [aiLoading, aiData, tabParam, setSearchParams])

  // Tab-Scoped Refresh button handler
  const handleRefreshActiveTab = async () => {
    if (isRefreshingMarket) return
    setIsRefreshingMarket(true)
    try {
      if (activeTab === 'us') {
        await Promise.all([fetchCoreLiveVitals(), fetchUsDeepObservables()])
      } else if (activeTab === 'th') {
        await fetchThaiObservables()
      } else if (activeTab === 'cross-border') {
        await Promise.all([fetchCoreLiveVitals(), fetchThaiObservables()])
      } else {
        await fetchCoreLiveVitals()
      }
    } finally {
      setIsRefreshingMarket(false)
    }
  }

  // Keyless auto-sync handler for Thailand Hard Data (MOC CPI + OIE MPI + NESDC GDP + BIS Policy Rate + MOF + ThaiBMA)
  const handleSyncThaiHardData = async () => {
    if (syncingHardData || !api.syncThaiHardData) return
    setSyncingHardData(true)
    try {
      const updated = await api.syncThaiHardData()
      setThaiHardData(updated)
      setToastState({
        message: 'ซิงก์ข้อมูลเศรษฐกิจไทยแบบ Keyless สำเร็จแล้ว (ก.พาณิชย์ / สศอ. / สศช. / กนง. / MOF / ThaiBMA)',
        type: 'success',
      })
    } catch (err) {
      setToastState({
        message: err instanceof ApiError ? err.message : 'ไม่สามารถซิงก์ข้อมูลเศรษฐกิจไทยได้ในขณะนี้',
        type: 'error',
      })
    } finally {
      setSyncingHardData(false)
    }
  }

  // Trigger AI Job via Kanban
  const handleUpdateMacro = async () => {
    if (updating) return
    setUpdating(true)
    const cardTitle = 'วิเคราะห์ภาวะเศรษฐกิจมหภาค (Macro Analysis)'
    const instruction =
      'วิเคราะห์ภาวะเศรษฐกิจมหภาค (Macro Intelligence & Regime Analysis) ล่าสุดพร้อมประเมิน Asset Allocation'

    let cardId: string | undefined
    try {
      const { card } = await api.createKanbanCard(cardTitle, 'manager', instruction, 'both')
      cardId = card.card_id
    } catch (err) {
      console.error('Failed to create macro kanban card:', err)
      setToastState({
        message: err instanceof ApiError ? err.message : 'เกิดข้อผิดพลาดในการสร้างการ์ดวิเคราะห์เศรษฐกิจ',
        type: 'error',
      })
      setUpdating(false)
      return
    }

    try {
      const job = await api.dispatchJob(instruction, cardId, 'manager', 'both', true)
      const params = new URLSearchParams({ view: 'kanban' })
      if (cardId) params.set('card', cardId)
      if (job?.job_id) params.set('job', job.job_id)
      const targetUrl = `/manager?${params.toString()}`
      setToastState({
        message: 'ส่งคำขอวิเคราะห์ภาวะเศรษฐกิจมหภาคเข้า Request Approve แล้ว — กรุณากดยอมรับใน Kanban ก่อนเริ่มรัน',
        actionLabel: 'ดูสถานะใน Kanban',
        onAction: () => navigate(targetUrl),
        type: 'success',
      })
    } catch (err) {
      console.error('Failed to dispatch macro job:', err)
      const fallbackUrl = cardId
        ? `/manager?view=kanban&card=${encodeURIComponent(cardId)}`
        : '/manager?view=kanban'
      setToastState({
        message:
          (err instanceof ApiError ? err.message : 'เกิดข้อผิดพลาดในการเริ่มงานวิเคราะห์') +
          ' — สร้างการ์ดไว้ที่ Backlog แล้ว กด dispatch เองในการ์ดนั้นได้',
        actionLabel: 'เปิดการ์ดในบอร์ดงาน',
        onAction: () => navigate(fallbackUrl),
        type: 'error',
      })
    } finally {
      setUpdating(false)
    }
  }

  const activeTabIssues = issuesByTab[activeTab] ?? []
  const referenceCount =
    (aiData?.dashboard_indicators?.length ?? 0) +
    Object.keys(aiData?.observable_registry ?? {}).length
  const staleObservableCount = countStaleObservables(aiData?.observable_registry)
  const openRefDrawer = (view: 'default' | 'stale') => {
    setRefDrawerView(view)
    setIsRefDrawerOpen(true)
  }

  return (
    <div className="animate-page-in space-y-5 pb-12">
      {/* 1. Cockpit Slim Toolbar & Global Easy/Pro Switch */}
      <div className="relative z-20 flex flex-wrap items-center justify-between gap-2.5 rounded-xl border border-edge bg-surface-1 backdrop-blur-md px-3.5 py-2.5 shadow-sm">
        <div className="flex flex-wrap items-center gap-2.5 min-w-0">
          <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-blue-50/90 border border-blue-200/70 text-section-accent">
            <CompassIcon className="h-4 w-4 shrink-0" />
          </span>
          <h1 className="text-sm sm:text-base font-bold tracking-tight text-slate-900 leading-snug">
            Macro Cockpit (ห้องควบคุมภาวะเศรษฐกิจมหภาค)
          </h1>

          {/* Easy / Pro Global Mode Switch (Default = Easy Mode) */}
          <div
            className="inline-flex rounded-lg border border-sky-200/90 bg-slate-50/90 p-0.5 text-xs"
            role="group"
            aria-label="เลือกระดับรายละเอียดหน้าจอ"
          >
            <button
              type="button"
              onClick={() => handleViewModeChange('easy')}
              aria-pressed={viewMode === 'easy'}
              className={`rounded-md px-2.5 py-1 text-xs font-semibold transition-colors ${
                viewMode === 'easy'
                  ? 'bg-section-accent text-white shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              🌱 โหมดอ่านง่าย
            </button>
            <button
              type="button"
              onClick={() => handleViewModeChange('pro')}
              aria-pressed={viewMode === 'pro'}
              className={`rounded-md px-2.5 py-1 text-xs font-semibold transition-colors ${
                viewMode === 'pro'
                  ? 'bg-section-accent text-white shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              🔬 โหมดเจาะลึก (Pro)
            </button>
          </div>

          {/* Scoped Font Size Adjuster (A− / % / A+) — toolbar stays stable while content scales */}
          <div
            className="inline-flex items-center rounded-lg border border-sky-200/90 bg-slate-50/90 p-0.5 text-xs"
            role="group"
            aria-label="ปรับขนาดตัวอักษรหน้า Macro"
          >
            <button
              type="button"
              onClick={() => handleFontScaleChange(stepMacroFontScale(fontScale, -1))}
              disabled={fontScale === 'compact'}
              aria-label="ลดขนาดตัวอักษร"
              title="ลดขนาดตัวอักษร"
              className="rounded-md px-2 py-1 text-xs font-bold text-slate-700 hover:bg-white hover:text-slate-900 disabled:opacity-35 disabled:hover:bg-transparent transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
            >
              A−
            </button>
            <button
              type="button"
              onClick={() => handleFontScaleChange(DEFAULT_MACRO_FONT_SCALE)}
              aria-label={`ขนาดตัวอักษรปัจจุบัน ${activeFontOption.label} (${activeFontOption.percentLabel}) — คลิกเพื่อรีเซ็ต`}
              title={`ขนาดตัวอักษร: ${activeFontOption.label} (${activeFontOption.percentLabel}) — คลิกเพื่อรีเซ็ตเป็นค่าแนะนำ (112%)`}
              className="rounded-md px-2 py-1 font-mono text-[11px] font-semibold text-sky-900 hover:bg-white transition-colors tabular-nums min-w-[3.4rem] text-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
            >
              {activeFontOption.percentLabel}
            </button>
            <button
              type="button"
              onClick={() => handleFontScaleChange(stepMacroFontScale(fontScale, 1))}
              disabled={fontScale === 'xl'}
              aria-label="ขยายขนาดตัวอักษร"
              title="ขยายขนาดตัวอักษร"
              className="rounded-md px-2 py-1 text-xs font-bold text-slate-700 hover:bg-white hover:text-slate-900 disabled:opacity-35 disabled:hover:bg-transparent transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
            >
              A+
            </button>
          </div>
        </div>

        {/* Preserved for accessibility & screen readers */}
        <div className="sr-only">
          <SourceProvenanceBadge origin="provider" compact />
          <SourceProvenanceBadge origin="deterministic" compact />
          <SourceProvenanceBadge origin="ai" compact />
          <SourceProvenanceBadge origin="external" compact />
        </div>

        {/* Action Buttons Toolbar (Single canonical References button, no floating duplicate) */}
        <div className="flex flex-wrap items-center gap-1.5 min-w-0">
          <MacroNotebookLMExport
            onNotify={(msg, type) =>
              setToastState({
                message: msg,
                type,
              })
            }
          />

          <button
            type="button"
            onClick={() => void handleRefreshActiveTab()}
            disabled={isRefreshingMarket}
            className="flex items-center gap-1.5 rounded-lg border border-sky-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-section-accent shadow-sm transition-all hover:bg-sky-50 disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
            title="ดึงข้อมูลตลาดสดล่าสุดเฉพาะแท็บที่กำลังเปิดอยู่ (ไม่รัน AI)"
          >
            <RefreshIcon className={isRefreshingMarket ? 'h-3.5 w-3.5 animate-spin' : 'h-3.5 w-3.5'} />
            <span>{isRefreshingMarket ? 'กำลังดึง...' : 'รีเฟรชแท็บนี้'}</span>
          </button>

          <button
            type="button"
            onClick={() => openRefDrawer('default')}
            className="flex items-center gap-1.5 rounded-lg border border-edge bg-panel px-2.5 py-1.5 text-xs font-semibold text-slate-800 shadow-sm transition-all hover:bg-surface-strong hover:shadow focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
            title="เปิดเอกสารอ้างอิงและตัวชี้วัดทั้งหมด"
          >
            <ScrollHistoryIcon className="h-3.5 w-3.5 text-slate-600" />
            <span>References</span>
            {referenceCount > 0 && (
              <span className="rounded-full bg-sky-100 px-1.5 py-0.2 font-mono text-[11px] font-bold text-sky-900">
                {referenceCount}
              </span>
            )}
          </button>

          {staleObservableCount > 0 && (
            <button
              type="button"
              data-testid="stale-observables-chip"
              onClick={() => openRefDrawer('stale')}
              className="flex items-center gap-1.5 rounded-lg border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-xs font-semibold text-amber-900 shadow-sm transition-all hover:bg-amber-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-400/50"
              title="ดูรายการตัวชี้วัดที่ขาดการอัปเดตเกินรอบ พร้อมเหตุผล"
            >
              <span aria-hidden="true">⚠</span>
              <span>ข้อมูลเกินรอบ {staleObservableCount} รายการ</span>
            </button>
          )}

          <button
            type="button"
            onClick={() => setIsGlossaryOpen(true)}
            className="flex items-center gap-1.5 rounded-lg border border-sky-200 bg-sky-50/75 px-2.5 py-1.5 text-xs font-semibold text-sky-900 shadow-sm transition-all hover:bg-sky-100 hover:shadow focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
            title="เปิดคู่มือคำศัพท์เศรษฐกิจและการลงทุนฉบับเข้าใจง่าย"
          >
            <BookOpenIcon className="h-3.5 w-3.5 text-section-accent" />
            <span>คู่มือศัพท์ Macro</span>
          </button>

          <button
            type="button"
            onClick={() => navigate('/roundtable?agenda=macro&refs=@Macro')}
            className="flex items-center gap-1.5 rounded-lg border border-blue-200 bg-blue-50/80 px-2.5 py-1.5 text-xs font-semibold text-blue-950 shadow-sm transition-all hover:bg-blue-100/80 hover:shadow focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
            title="เปิดสภากูรูถกประเด็นเศรษฐกิจมหภาค"
          >
            <MicStageIcon className="h-3.5 w-3.5 text-section-accent" />
            <span>ประชุมกูรูประเด็นมหภาค</span>
          </button>

          {lastMarketFetched && (
            <span
              className="hidden md:inline-flex items-center rounded-md border border-slate-200/80 bg-slate-50/90 px-2 py-1 text-[11px] text-slate-500 font-mono tabular-nums whitespace-nowrap"
              title={`ดึงตลาดล่าสุด: ${lastMarketFetched}`}
            >
              {lastMarketFetched}
            </span>
          )}
        </div>
      </div>

      {/* 2–4. Scalable Macro Content Wrapper (keeps top toolbar stable while scaling text harmoniously) */}
      <div className="macro-scalable space-y-5" data-font-scale={fontScale} data-testid="macro-scalable-region">
        {/* 2. Region & Analysis Navigation (4 Plain-Thai Tabs) */}
        <MacroRegionTabs activeTab={activeTab} onChange={handleTabChange} />

        {/* 3. AI Executive Briefing (Full on Tab 1; Auto-Compact 1-row bar on Tabs 2-4!) */}
        <AiBriefingCard
          aiData={aiData}
          yieldCurve={yieldCurve}
          aiLoading={aiLoading}
          aiError={aiError}
          onUpdateMacro={handleUpdateMacro}
          updating={updating}
          onNavigateToAiTab={() => handleTabChange('ai')}
          compact={activeTab !== 'ai'}
        />

        {activeTabIssues.length > 0 && (
          <div role="status" className="rounded-xl border border-amber-200 bg-amber-50 p-3.5 text-xs text-amber-900">
            ข้อมูลตลาดในแท็บนี้ที่ต้องตรวจสอบ: {activeTabIssues.join(' • ')}
          </div>
        )}

        {/* 4. Tab Contents with Error Isolation */}
        {activeTab === 'ai' && (
          <AiAnalysisSection
            aiData={aiData}
            yieldCurve={yieldCurve}
            globalPolicyRates={globalPolicyRates}
            aiLoading={aiLoading}
            aiError={aiError}
            viewMode={viewMode}
            onComparePortfolio={() => navigate('/portfolio')}
            onNavigateToUsTab={() => handleTabChange('us')}
          />
        )}

        {activeTab === 'us' && (
          <UsMacroSection
            yieldCurve={yieldCurve}
            financialStress={financialStress}
            metalsCot={metalsCot}
            commodityVol={commodityVol}
            auctionDemandNote={auctionDemandNote}
            auctionDemandBill={auctionDemandBill}
            nationalDebt={nationalDebt}
            loadingYield={loadingYield}
            loadingStress={loadingStress}
            errorYield={errorYield}
            errorStress={errorStress}
            cryptoLiquidity={cryptoLiquidity}
            loadingCrypto={loadingCrypto}
            viewMode={viewMode}
          />
        )}

        {activeTab === 'th' && (
          <ThailandMacroSection
            flow={flow}
            gold={gold}
            valuation={valuation}
            breadth={breadth}
            thaiYieldCurve={thaiYieldCurve}
            thaiPublicDebt={thaiPublicDebt}
            thaiHardData={thaiHardData}
            syncingHardData={syncingHardData}
            onSyncHardData={() => void handleSyncThaiHardData()}
            onHardDataUpdated={(snap) => {
              setThaiHardData(snap)
              setToastState({
                message: 'บันทึกตัวเลขเศรษฐกิจทางการของไทยเรียบร้อยแล้ว — กด "อัปเดตบทวิเคราะห์" เพื่อให้ AI ประเมินรอบใหม่ได้ทันที',
                type: 'success',
              })
            }}
            aiData={aiData}
            globalPolicyRates={globalPolicyRates}
            loading={loadingThai}
            error={errorThai}
          />
        )}

        {activeTab === 'cross-border' && (
          <CrossBorderSection
            globalPolicyRates={globalPolicyRates}
            yieldCurve={yieldCurve}
            flow={flow}
            gold={gold}
            aiData={aiData}
            loadingPolicy={loadingPolicy}
            errorPolicy={errorPolicy}
          />
        )}

        {/* Slide-over Reference Drawer Panel */}
        {aiData && (
          <MacroReferenceDrawer
            key={refDrawerView}
            data={aiData}
            initialView={refDrawerView}
            isOpen={isRefDrawerOpen}
            onClose={() => setIsRefDrawerOpen(false)}
          />
        )}

        {/* Slide-over Macro Glossary Drawer Panel */}
        <MacroGlossaryDrawer
          isOpen={isGlossaryOpen}
          onClose={() => setIsGlossaryOpen(false)}
        />
      </div>

      {toastState && (
        <Toast
          message={toastState.message}
          type={toastState.type}
          actionLabel={toastState.actionLabel}
          onAction={toastState.onAction}
          onClose={() => setToastState(null)}
        />
      )}
    </div>
  )
}
