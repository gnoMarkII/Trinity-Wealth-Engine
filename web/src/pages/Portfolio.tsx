import { lazy, Suspense, useState, useEffect, useCallback, useRef, useMemo } from 'react'
import { Navigate, useSearchParams } from 'react-router-dom'
import { api } from '../api/client'
import type {
  PortfolioMetaDTO,
  ActualPortfolioStateDTO,
  BucketAllocationResponseDTO,
  ActualWatchlistStateDTO,
  ActualGoalsResponseDTO,
  PerformanceSnapshotDTO,
  JournalEntryDTO,
} from '../api/types'
import { latestSnapshotPerDay } from '../lib/performanceHistory'
import SegmentedControl from '../components/ui/SegmentedControl'
import Modal from '../components/ui/Modal'
import { Toast } from '../components/common/Toast'
import {
  AlertTriangleIcon,
  BoltStrategyIcon,
  ChartTrendIcon,
  ChevronDownIcon,
  ChevronUpIcon,
  CompassIcon,
  EditPenIcon,
  FolderIcon,
  MoreHorizontalIcon,
  TrashIcon,
} from '../components/ui/AppIcons'
import PortfolioSummaryCards from '../components/portfolio/PortfolioSummaryCards'
import PortfolioOverviewTab from '../components/portfolio/PortfolioOverviewTab'
import type { TransactionView } from '../lib/pvdStatementHistory'
import { getPvdValuationContext } from '../lib/pvdPresentation'
import { dividendPayers } from '../lib/dividendPayers'
import { hasNoIncome, isDue, waitingDividends } from '../lib/dividendRounds'
import { TopLoadingRibbon } from '../components/ui/FlowSkeleton'

const PortfolioHoldingsTab = lazy(() => import('../components/portfolio/PortfolioHoldingsTab'))
const PortfolioGoalsTab = lazy(() => import('../components/portfolio/PortfolioGoalsTab'))
const TradeModal = lazy(() => import('../components/portfolio/Modals/TradeModal'))
const CashFlowModal = lazy(() => import('../components/portfolio/Modals/CashFlowModal'))
const IncomeModal = lazy(() => import('../components/portfolio/Modals/IncomeModal'))
const ResetConfirmModal = lazy(() => import('../components/portfolio/Modals/ResetConfirmModal'))
const PortfolioTransactionsTab = lazy(() => import('../components/portfolio/PortfolioTransactionsTab'))
const PortfolioIncomesTab = lazy(() => import('../components/portfolio/PortfolioIncomesTab'))
const PortfolioPerformanceTab = lazy(() => import('../components/portfolio/PortfolioPerformanceTab'))
const InvestorPrinciplesTab = lazy(() => import('../components/portfolio/essence/InvestorPrinciplesTab'))
const PvdAllocationStudio = lazy(() => import('../components/portfolio/pvd/PvdAllocationStudio'))
import {
  TradeIcon,
  CashFlowIcon,
  IncomeIcon,
  ResetIcon,
  ChartBarIcon,
  BriefcaseIcon,
  GoalIcon,
} from '../components/portfolio/icons/PortfolioIcons'

const TABS = [
  {
    key: 'overview',
    label: (
      <span className="flex items-center gap-1.5 text-sm font-semibold whitespace-nowrap">
        <ChartBarIcon className="w-4 h-4 text-flow-blue shrink-0" />
        <span>Strategy Buckets</span>
      </span>
    ),
  },
  {
    key: 'principles',
    label: (
      <span className="flex items-center gap-1.5 text-sm font-semibold whitespace-nowrap">
        <CompassIcon className="w-4 h-4 text-section-accent shrink-0" />
        <span>หลักการลงทุน</span>
      </span>
    ),
  },
  {
    key: 'holdings',
    label: (
      <span className="flex items-center gap-1.5 text-sm font-semibold whitespace-nowrap">
        <BriefcaseIcon className="w-4 h-4 text-emerald-600 shrink-0" />
        <span>Holdings</span>
      </span>
    ),
  },
  {
    key: 'transactions',
    label: (
      <span className="flex items-center gap-1.5 text-sm font-semibold whitespace-nowrap">
        <TradeIcon className="w-4 h-4 text-sky-500 shrink-0" />
        <span>Transactions</span>
      </span>
    ),
  },
  {
    key: 'incomes',
    label: (
      <span className="flex items-center gap-1.5 text-sm font-semibold whitespace-nowrap">
        <IncomeIcon className="w-4 h-4 text-emerald-500 shrink-0" />
        <span>Dividends</span>
      </span>
    ),
  },
  {
    key: 'performance',
    label: (
      <span className="flex items-center gap-1.5 text-sm font-semibold whitespace-nowrap">
        <ChartTrendIcon className="w-4 h-4 text-section-accent shrink-0" />
        <span>ผลงาน</span>
      </span>
    ),
  },
  {
    key: 'pvd',
    label: (
      <span className="flex items-center gap-1.5 text-sm font-semibold whitespace-nowrap">
        <BoltStrategyIcon className="w-4 h-4 shrink-0" />
        <span>จัดสรร PVD</span>
      </span>
    ),
  },
]

/** Old links to a tab that has another name now, or has become part of another one. */
const MOVED_TABS: Record<string, string> = { essence: 'principles', yearly: 'performance', analytics: 'performance' }
/** The small chart in the summary shows the last month. */
const SUMMARY_DAYS = 30

/** Watchlist and calendar live on other pages now; old links go there with their portfolio. */
export default function Portfolio() {
  const [searchParams] = useSearchParams()
  const tab = searchParams.get('tab')
  if (tab === 'watchlist' || tab === 'calendar') {
    const params = new URLSearchParams({ tab, portfolio: searchParams.get('portfolio_id') || 'default' })
    return <Navigate to={`${tab === 'watchlist' ? '/screener' : '/digest'}?${params}`} replace />
  }
  return <PortfolioHub />
}

function PortfolioHub() {
  const [searchParams, setSearchParams] = useSearchParams()
  const rawTab = searchParams.get('tab') || 'overview'
  const wantedTab = MOVED_TABS[rawTab] ?? rawTab
  const activeTab = TABS.some((t) => t.key === wantedTab) ? wantedTab : 'overview'
  const selectedBucket = searchParams.get('bucket') || null
  const selectedSymbol = searchParams.get('symbol') || null
  const selectedPortfolioId = searchParams.get('portfolio_id') || 'default'
  const selectedPortfolioIdRef = useRef(selectedPortfolioId)
  selectedPortfolioIdRef.current = selectedPortfolioId

  // Tab Keep-Alive: Keep mounted tabs alive to prevent DOM teardown and enable 0ms instant tab switching
  const [mountedTabs, setMountedTabs] = useState<Record<string, boolean>>(() => ({
    [activeTab]: true,
  }))

  useEffect(() => {
    setMountedTabs((prev) => (prev[activeTab] ? prev : { ...prev, [activeTab]: true }))
  }, [activeTab])

  // Multi-Portfolio state
  const [portfolios, setPortfolios] = useState<PortfolioMetaDTO[]>([])
  const [createPortModalOpen, setCreatePortModalOpen] = useState(false)
  const [newPortName, setNewPortName] = useState('')
  const [creatingPort, setCreatingPort] = useState(false)
  const [renamePortModalOpen, setRenamePortModalOpen] = useState(false)
  const [editPortName, setEditPortName] = useState('')
  const [renamingPort, setRenamingPort] = useState(false)
  const [deletePortModalOpen, setDeletePortModalOpen] = useState(false)
  const [deletingPort, setDeletingPort] = useState(false)
  const [overflowMenuOpen, setOverflowMenuOpen] = useState(false)
  const overflowMenuRef = useRef<HTMLDivElement>(null)
  const [pageToast, setPageToast] = useState<{ message: string; type: 'success' | 'error' | 'info' } | null>(null)

  useEffect(() => {
    if (!overflowMenuOpen) return
    const handleOutside = (e: MouseEvent) => {
      if (overflowMenuRef.current && !overflowMenuRef.current.contains(e.target as Node)) {
        setOverflowMenuOpen(false)
      }
    }
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOverflowMenuOpen(false)
    }
    document.addEventListener('mousedown', handleOutside)
    document.addEventListener('keydown', handleKey)
    return () => {
      document.removeEventListener('mousedown', handleOutside)
      document.removeEventListener('keydown', handleKey)
    }
  }, [overflowMenuOpen])


  // Portfolio details state
  const [portfolioState, setPortfolioState] = useState<ActualPortfolioStateDTO | null>(null)
  const [portfolioStateOwnerId, setPortfolioStateOwnerId] = useState<string | null>(null)
  const [holdingsPvdSyncVersion, setHoldingsPvdSyncVersion] = useState(0)
  const [pvdStudioSyncVersion, setPvdStudioSyncVersion] = useState(0)
  const isPortfolioStateSynced = portfolioState !== null && portfolioStateOwnerId === selectedPortfolioId
  const currentPortfolioMeta = portfolios.find((p) => p.id === selectedPortfolioId)
  const currentPortfolioName = currentPortfolioMeta?.name || portfolioState?.name || (selectedPortfolioId === 'default' ? 'พอร์ตลงทุนหลัก' : selectedPortfolioId)
  const pvdContext = getPvdValuationContext(portfolioState?.holdings ?? [], portfolioState?.pvd_statements ?? [])
  const explicitTransactionView = searchParams.get('tx_view')
  // A portfolio of provident funds only has its history under PVD; the asset table there is empty
  const inferredTransactionView: TransactionView = (selectedSymbol
    ? selectedSymbol.trim().toUpperCase().startsWith('PVD_')
    : isPortfolioStateSynced && pvdContext.hasPvd && !pvdContext.hasMarketHoldings) ? 'pvd' : 'assets'
  const selectedTransactionView: TransactionView = explicitTransactionView === 'assets' || explicitTransactionView === 'pvd'
    ? explicitTransactionView
    : inferredTransactionView
  const transactionFilterSymbol = selectedSymbol && ((selectedTransactionView === 'pvd') === selectedSymbol.trim().toUpperCase().startsWith('PVD_'))
    ? selectedSymbol
    : null
  const waitingRounds = useMemo(() => waitingDividends(portfolioState), [portfolioState])
  const dueDividends = waitingRounds.filter(isDue).length
  const noIncome = hasNoIncome(portfolioState)
  const visibleTabs = useMemo(
    () => TABS
      .filter((tab) => (tab.key !== 'pvd' || pvdContext.hasPvd) && (tab.key !== 'incomes' || !noIncome))
      .map((tab) => (tab.key !== 'incomes' || dueDividends === 0 ? tab : {
        ...tab,
        label: (
          <span className="flex items-center gap-1.5">
            {tab.label}
            <span
              className="grid h-5 min-w-5 place-items-center rounded-full bg-amber-400 px-1 text-xs font-bold text-amber-950"
              title="ปันผลถึงวันจ่ายแล้ว รอยืนยันว่าเงินเข้า"
            >
              {dueDividends}<span className="sr-only"> รายการรอยืนยันเงินเข้า</span>
            </span>
          </span>
        ),
      })),
    [pvdContext.hasPvd, noIncome, dueDividends],
  )
  const [allocationsResponse, setAllocationsResponse] = useState<BucketAllocationResponseDTO | null>(null)
  const [watchlistState, setWatchlistState] = useState<ActualWatchlistStateDTO | null>(null)
  const [goalsResponse, setGoalsResponse] = useState<ActualGoalsResponseDTO | null>(null)
  const [performanceSnapshots, setPerformanceRows] = useState<PerformanceSnapshotDTO[]>([])
  const performanceRows = useMemo(() => latestSnapshotPerDay(performanceSnapshots), [performanceSnapshots])
  const [journalRows, setJournalRows] = useState<JournalEntryDTO[]>([])

  // Filters state
  // Bumped after a save: the answer to a save leaves out entries older than a year
  const [journalVersion, setJournalVersion] = useState(0)
  const [journalKeyword, setJournalKeyword] = useState<string>('')

  // Top-Level Executive Dashboard state
  const [goalsExpanded, setGoalsExpanded] = useState(false)

  // Modals state
  const [tradeModalOpen, setTradeModalOpen] = useState(false)
  const [cashFlowModalOpen, setCashFlowModalOpen] = useState(false)
  const [incomeModalOpen, setIncomeModalOpen] = useState(false)
  const [resetModalOpen, setResetModalOpen] = useState(false)

  const handlePortfolioStateSuccess = (newState: ActualPortfolioStateDTO) => {
    setPortfolioState(newState)
    setPortfolioStateOwnerId(selectedPortfolioId)
    const myFetchId = ++fetchIdRef.current
    api.listPortfolios().then((ports) => {
      if (fetchIdRef.current === myFetchId) setPortfolios(ports)
    }).catch(() => {})
    api.getActualBucketAllocations(selectedPortfolioId).then((allocRes) => {
      if (fetchIdRef.current === myFetchId) setAllocationsResponse(allocRes)
    }).catch(() => {})
    // Goals คำนวณจาก NAV/เงินสด/เงินปันผลของพอร์ต — ต้องรีเฟรชทุกครั้งที่พอร์ตมีการเปลี่ยนแปลง
    // ไม่กรองตามพอร์ตที่เลือกอยู่ (โชว์ทุกเป้าหมายจากทุกพอร์ตรวมกันเสมอ ดู badge ในการ์ด)
    api.getActualGoals().then((gRes) => {
      if (fetchIdRef.current === myFetchId) setGoalsResponse(gRes)
    }).catch(() => {})
  }

  // Loading & Error
  const [loading, setLoading] = useState<boolean>(true)
  const [refreshingPrices, setRefreshingPrices] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)

  // นับรอบ fetch แบบ monotonic — กัน response ของพอร์ตเก่าที่มาช้ากว่ามาทับพอร์ตใหม่ที่โหลดเสร็จไปแล้ว
  // (fetchAllData เป็น useCallback ที่ถูกเรียกทั้งจาก effect และปุ่ม refresh เลยใช้ isMounted แบบ effect เดี่ยวไม่ได้)
  const fetchIdRef = useRef(0)

  const fetchAllData = useCallback(async (refreshPrices: boolean = false) => {
    const myFetchId = ++fetchIdRef.current
    try {
      if (refreshPrices) {
        setRefreshingPrices(true)
      } else {
        setLoading(true)
      }
      setError(null)

      if (refreshPrices) {
        try {
          const pState = await api.getActualPortfolioState(true, true, selectedPortfolioId)
          if (fetchIdRef.current !== myFetchId) return
          setPortfolioState(pState)
          setPortfolioStateOwnerId(selectedPortfolioId)
        } catch (err: any) {
          if (fetchIdRef.current === myFetchId) {
            setError(err?.message || 'ไม่สามารถโหลดข้อมูล Actual Portfolio ได้')
          }
          return
        }

        // Refresh derived panels (goals, allocations, watchlist, performance) AFTER price
        // sync commits so Goals and Allocations reflect the newly updated NAV without lock contention.
        const [portRes, allocRes, watchlistRes, goalsRes, perfRes] = await Promise.allSettled([
          api.listPortfolios(),
          api.getActualBucketAllocations(selectedPortfolioId),
          Promise.resolve(api.getActualWatchlist(selectedPortfolioId)),
          Promise.resolve(api.getActualGoals()),
          api.getActualPerformance(SUMMARY_DAYS, selectedPortfolioId),
        ])
        if (fetchIdRef.current !== myFetchId) return
        if (portRes.status === 'fulfilled') setPortfolios(portRes.value)
        if (allocRes.status === 'fulfilled') setAllocationsResponse(allocRes.value)
        if (watchlistRes.status === 'fulfilled') setWatchlistState(watchlistRes.value)
        if (goalsRes.status === 'fulfilled') setGoalsResponse(goalsRes.value)
        if (perfRes.status === 'fulfilled') setPerformanceRows(perfRes.value)
        setRefreshingPrices(false)

        // New dividend rounds follow the prices, which are on the page already. A failed lookup
        // leaves the earlier rounds as they were; the Dividends tab has its own button that says why.
        try {
          await api.syncDividends(selectedPortfolioId)
          if (fetchIdRef.current !== myFetchId) return
          const withDividends = await api.getActualPortfolioState(false, false, selectedPortfolioId)
          if (fetchIdRef.current === myFetchId) setPortfolioState(withDividends)
        } catch (err) {
          console.warn('Failed to sync dividends:', err)
        }
        return
      }

      const portPromise = api.listPortfolios()
        .then((ports) => {
          if (fetchIdRef.current === myFetchId) setPortfolios(ports)
        })
        .catch((err) => {
          console.warn('Failed to load portfolio list:', err)
        })

      const statePromise = api.getActualPortfolioState(false, false, selectedPortfolioId)
        .then((pState) => {
          if (fetchIdRef.current === myFetchId) {
            setPortfolioState(pState)
            setPortfolioStateOwnerId(selectedPortfolioId)
            setLoading(false)
          }
        })
        .catch((err) => {
          if (fetchIdRef.current === myFetchId) {
            setError(err?.message || 'ไม่สามารถโหลดข้อมูล Actual Portfolio ได้')
          }
        })

      const allocPromise = api.getActualBucketAllocations(selectedPortfolioId)
        .then((allocRes) => {
          if (fetchIdRef.current === myFetchId) setAllocationsResponse(allocRes)
        })
        .catch((err) => {
          console.warn('Failed to load bucket allocations:', err)
        })

      const watchlistPromise = Promise.resolve(api.getActualWatchlist(selectedPortfolioId))
        .then((wState) => {
          if (fetchIdRef.current !== myFetchId) return
          setWatchlistState(wState)
        })
        .catch(() => {})

      const goalsPromise = Promise.resolve(api.getActualGoals())
        .then((gRes) => {
          if (fetchIdRef.current !== myFetchId) return
          setGoalsResponse(gRes)
        })
        .catch(() => {})

      await Promise.allSettled([portPromise, statePromise, allocPromise, watchlistPromise, goalsPromise])
    } catch (err: any) {
      if (fetchIdRef.current !== myFetchId) return
      setError(err?.message || 'ไม่สามารถโหลดข้อมูล Actual Portfolio ได้')
    } finally {
      if (fetchIdRef.current === myFetchId) {
        setLoading(false)
        setRefreshingPrices(false)
      }
    }
  }, [selectedPortfolioId])

  // Initial load & when portfolio_id changes
  useEffect(() => {
    void fetchAllData(false)
  }, [fetchAllData])

  // Load performance when portfolio_id changes
  useEffect(() => {
    let isMounted = true
    api
      .getActualPerformance(SUMMARY_DAYS, selectedPortfolioId)
      .then((rows) => { if (isMounted) setPerformanceRows(rows) })
      .catch(() => { if (isMounted) setPerformanceRows([]) })
    return () => {
      isMounted = false
    }
  }, [selectedPortfolioId])

  // Load journal when keyword or portfolio_id changes
  useEffect(() => {
    let isMounted = true
    const timer = setTimeout(() => {
      api
        .getActualJournal(36500, journalKeyword || undefined, 5000, selectedPortfolioId)
        .then((rows) => { if (isMounted) setJournalRows(rows) })
        .catch(() => { if (isMounted) setJournalRows([]) })
    }, 300)
    return () => {
      isMounted = false
      clearTimeout(timer)
    }
  }, [journalKeyword, selectedPortfolioId, journalVersion])

  // A link to a tab this portfolio does not have opens the first one
  useEffect(() => {
    if (!loading && isPortfolioStateSynced && !visibleTabs.some((tab) => tab.key === activeTab)) {
      const nextParams = new URLSearchParams(searchParams)
      nextParams.set('tab', 'overview')
      setSearchParams(nextParams, { replace: true })
    }
  }, [activeTab, isPortfolioStateSynced, loading, visibleTabs, searchParams, setSearchParams])

  const handleTabChange = (key: string) => {
    const nextParams = new URLSearchParams(searchParams)
    nextParams.set('tab', key)
    nextParams.delete('symbol')
    nextParams.delete('tx_view')
    setSearchParams(nextParams)
  }

  const handleSelectBucket = (bucketId: string) => {
    const nextParams = new URLSearchParams(searchParams)
    nextParams.set('tab', 'holdings')
    nextParams.set('bucket', bucketId)
    setSearchParams(nextParams)
  }

  const handleClearBucketFilter = () => {
    const nextParams = new URLSearchParams(searchParams)
    nextParams.delete('bucket')
    setSearchParams(nextParams)
  }

  const handleViewTransactionsForSymbol = (symbol: string) => {
    const nextParams = new URLSearchParams(searchParams)
    nextParams.set('tab', 'transactions')
    nextParams.set('tx_view', symbol.trim().toUpperCase().startsWith('PVD_') ? 'pvd' : 'assets')
    nextParams.set('symbol', symbol)
    setSearchParams(nextParams)
  }

  const handleTransactionViewChange = (view: TransactionView) => {
    const nextParams = new URLSearchParams(searchParams)
    nextParams.set('tab', 'transactions')
    nextParams.set('tx_view', view)
    const symbol = nextParams.get('symbol')?.trim().toUpperCase()
    if (symbol && ((view === 'pvd') !== symbol.startsWith('PVD_'))) nextParams.delete('symbol')
    setSearchParams(nextParams)
  }

  const handleClearSymbolFilter = () => {
    const nextParams = new URLSearchParams(searchParams)
    nextParams.delete('symbol')
    setSearchParams(nextParams)
  }

  const refreshWatchlist = useCallback(async () => {
    try {
      const wState = await api.getActualWatchlist(selectedPortfolioId)
      if (selectedPortfolioIdRef.current === selectedPortfolioId) {
        setWatchlistState(wState)
      }
    } catch (e) {
      console.warn('Failed to refresh watchlist:', e)
    }
  }, [selectedPortfolioId])

  const watchlistedSymbols = useMemo(() => {
    return (watchlistState?.items ?? []).map((it) => it.symbol.toUpperCase())
  }, [watchlistState])

  const handleCreatePortfolio = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!newPortName.trim()) return
    setCreatingPort(true)
    try {
      const meta = await api.createPortfolio(newPortName.trim())
      setCreatePortModalOpen(false)
      setNewPortName('')
      setPageToast({ message: `สร้างพอร์ต "${meta.name}" เรียบร้อยแล้ว`, type: 'success' })
      const nextParams = new URLSearchParams(searchParams)
      nextParams.set('portfolio_id', meta.id)
      setSearchParams(nextParams)
    } catch (err: any) {
      setPageToast({ message: err?.message || 'ไม่สามารถสร้างพอร์ตใหม่ได้', type: 'error' })
    } finally {
      setCreatingPort(false)
    }
  }

  const handleOpenRenameModal = () => {
    const currentMeta = portfolios.find((p) => p.id === selectedPortfolioId)
    setEditPortName(currentMeta?.name || 'พอร์ตลงทุนหลัก')
    setRenamePortModalOpen(true)
  }

  const handleRenamePortfolio = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!editPortName.trim()) return
    setRenamingPort(true)
    try {
      const updatedMeta = await api.renamePortfolio(selectedPortfolioId, editPortName.trim())
      setPortfolios((prev) =>
        prev.map((p) => (p.id === updatedMeta.id ? { ...p, name: updatedMeta.name } : p))
      )
      setRenamePortModalOpen(false)
      setPageToast({ message: `เปลี่ยนชื่อพอร์ตเป็น "${updatedMeta.name}" เรียบร้อย`, type: 'success' })
    } catch (err: any) {
      setPageToast({ message: err?.message || 'ไม่สามารถแก้ไขชื่อพอร์ตได้', type: 'error' })
    } finally {
      setRenamingPort(false)
    }
  }

  const handleConfirmDeletePortfolio = async () => {
    if (selectedPortfolioId === 'default') return
    setDeletingPort(true)
    try {
      await api.deletePortfolio(selectedPortfolioId)
      setDeletePortModalOpen(false)
      setPageToast({ message: 'ลบพอร์ตเรียบร้อยแล้ว', type: 'success' })
      const nextParams = new URLSearchParams(searchParams)
      nextParams.set('portfolio_id', 'default')
      setSearchParams(nextParams)
    } catch (err: any) {
      setPageToast({ message: err?.message || 'ไม่สามารถลบพอร์ตได้', type: 'error' })
    } finally {
      setDeletingPort(false)
    }
  }

  return (
    <div className="touch-page animate-page-in space-y-6 pb-14">
      {pageToast && (
        <Toast
          message={pageToast.message}
          type={pageToast.type}
          onClose={() => setPageToast(null)}
        />
      )}

      {/* Background SWR Loading Indicator — Subtle, non-blocking */}
      {loading && portfolioState && (
        <div className="rounded-xl overflow-hidden shadow-sm">
          <TopLoadingRibbon label="กำลังอัปเดตข้อมูลพอร์ตล่าสุด..." />
        </div>
      )}

      {/* Page Header with Multi-Portfolio Selector — Hero Banner Card */}
      <div className="flow-panel rounded-2xl border border-emerald-100/80 p-4 md:p-5 shadow-sm bg-gradient-to-r from-white/95 via-emerald-50/35 to-teal-50/25 backdrop-blur-md flex flex-col justify-between gap-3 xl:flex-row xl:items-center">
        {/* Left: Branding & Title */}
        <div className="space-y-1.5 max-w-xl">
          <div className="flex items-center gap-2">
            <h1 className="text-xl sm:text-2xl lg:text-3xl font-extrabold tracking-tight text-slate-900">
              Actual Portfolio Hub
            </h1>
          </div>
        </div>

        {/* Right: Portfolio Selector & Streamlined Action Toolbar */}
        <div className="flex flex-col items-stretch xl:items-end gap-2.5 w-full xl:w-auto min-w-0">
          {/* Portfolio Selector Pill + Overflow Management Menu */}
          <div
            ref={overflowMenuRef}
            className="relative flex flex-wrap sm:flex-nowrap w-full items-center justify-between gap-2 bg-white/95 backdrop-blur border border-emerald-200/80 shadow-sm rounded-xl px-3 py-1.5 transition-all hover:border-emerald-300"
          >
            <span className="text-xs sm:text-sm font-bold text-slate-600 flex items-center gap-1.5 shrink-0">
              <FolderIcon className="w-4 h-4 text-section-accent" />
              <span>พอร์ต:</span>
            </span>
            <select
              value={selectedPortfolioId}
              onChange={(e) => {
                const nextParams = new URLSearchParams(searchParams)
                nextParams.set('portfolio_id', e.target.value)
                nextParams.delete('tx_view')
                setSearchParams(nextParams)
              }}
              className="flex-1 min-w-0 rounded-lg border border-emerald-200/80 bg-emerald-50/40 px-2.5 py-1 text-xs sm:text-sm font-bold text-slate-800 shadow-sm focus:outline-none focus:ring-2 focus:ring-section-accent/45 cursor-pointer hover:bg-white transition-colors"
            >
              {portfolios.length > 0 ? (
                portfolios.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name} {p.is_default ? '(หลัก)' : ''}
                  </option>
                ))
              ) : (
                <option value="default">พอร์ตลงทุนหลัก (Default)</option>
              )}
            </select>

            <button
              type="button"
              aria-label="จัดการพอร์ตเพิ่มเติม"
              aria-expanded={overflowMenuOpen}
              onClick={() => setOverflowMenuOpen((prev) => !prev)}
              title="จัดการพอร์ต: สร้างใหม่ แก้ไขชื่อ ลบ หรือล้างพอร์ต"
              className="shrink-0 inline-flex items-center justify-center rounded-lg border border-slate-200 bg-white px-2 py-1 text-slate-600 hover:bg-slate-50 hover:text-slate-900 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
            >
              <MoreHorizontalIcon className="w-4 h-4" />
            </button>

            {overflowMenuOpen && (
              <div
                role="menu"
                aria-label="เมนูจัดการพอร์ต"
                className="absolute right-0 top-full mt-1.5 z-40 w-52 rounded-xl border border-slate-200 bg-white/95 backdrop-blur-xl p-1.5 shadow-lg space-y-0.5 animate-fade-in"
              >
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setOverflowMenuOpen(false)
                    setCreatePortModalOpen(true)
                  }}
                  className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-left text-xs font-semibold text-emerald-700 hover:bg-emerald-50 transition-colors"
                >
                  <FolderIcon className="w-3.5 h-3.5" />
                  <span>+ สร้างพอร์ตใหม่</span>
                </button>
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setOverflowMenuOpen(false)
                    handleOpenRenameModal()
                  }}
                  className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-left text-xs font-semibold text-slate-700 hover:bg-slate-50 transition-colors"
                >
                  <EditPenIcon className="w-3.5 h-3.5" />
                  <span>แก้ไขชื่อพอร์ต</span>
                </button>
                {selectedPortfolioId !== 'default' && (
                  <button
                    type="button"
                    role="menuitem"
                    onClick={() => {
                      setOverflowMenuOpen(false)
                      setDeletePortModalOpen(true)
                    }}
                    className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-left text-xs font-semibold text-rose-600 hover:bg-rose-50 transition-colors"
                  >
                    <TrashIcon className="w-3.5 h-3.5" />
                    <span>ลบพอร์ตนี้</span>
                  </button>
                )}
                <div className="my-1 border-t border-slate-100" />
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setOverflowMenuOpen(false)
                    setResetModalOpen(true)
                  }}
                  className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-left text-xs font-semibold text-rose-600 hover:bg-rose-50 transition-colors"
                >
                  <ResetIcon className="w-3.5 h-3.5" />
                  <span>ล้างข้อมูลพอร์ต</span>
                </button>
              </div>
            )}
          </div>

          {/* Action Toolbar — 1 Primary Solid CTA + Calibrated Secondary Pills */}
          <div className="flex flex-wrap items-center justify-start xl:justify-end gap-2 w-full">
            <button
              type="button"
              onClick={() => setTradeModalOpen(true)}
              className="rounded-xl bg-gradient-to-r from-emerald-600 to-teal-600 px-3.5 sm:px-4 py-1.5 sm:py-2 text-xs sm:text-sm font-bold text-white shadow-md shadow-emerald-600/20 hover:from-emerald-700 hover:to-teal-700 hover:shadow-lg hover:shadow-emerald-600/25 active:scale-98 transition-all flex items-center gap-1.5 whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
            >
              <TradeIcon className="w-4 h-4 text-white shrink-0" />
              <span>บันทึกเทรด (Trade)</span>
            </button>
            <button
              type="button"
              onClick={() => setCashFlowModalOpen(true)}
              className="rounded-xl border border-slate-200/90 bg-white/90 px-3 sm:px-3.5 py-1.5 sm:py-2 text-xs sm:text-sm font-semibold text-slate-700 shadow-sm hover:bg-emerald-50/60 hover:border-emerald-200 active:scale-98 transition-all flex items-center gap-1.5 whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
            >
              <CashFlowIcon className="w-4 h-4 text-emerald-600 shrink-0" />
              <span>ฝาก/ถอน (Cash)</span>
            </button>
            {!noIncome && <button
              type="button"
              onClick={() => setIncomeModalOpen(true)}
              className="rounded-xl border border-slate-200/90 bg-white/90 px-3 sm:px-3.5 py-1.5 sm:py-2 text-xs sm:text-sm font-semibold text-slate-700 shadow-sm hover:bg-emerald-50/60 hover:border-emerald-200 active:scale-98 transition-all flex items-center gap-1.5 whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
            >
              <IncomeIcon className="w-4 h-4 text-emerald-600 shrink-0" />
              <span>ปันผล/รายรับ (Income)</span>
            </button>}
          </div>
        </div>
      </div>

      {/* Modal: Create Portfolio */}
      {createPortModalOpen && (
        <Modal
          titleId="create-portfolio-title"
          onClose={() => setCreatePortModalOpen(false)}
          panelClassName="max-w-sm rounded-2xl bg-white p-6 shadow-2xl border border-emerald-100"
        >
          <h3 id="create-portfolio-title" className="text-lg font-bold text-slate-900 mb-2 flex items-center gap-2">
            <FolderIcon className="w-5 h-5 text-section-accent" />
            <span>สร้างพอร์ตการลงทุนใหม่</span>
          </h3>
          <p className="text-xs text-slate-500 mb-4">
            เช่น "พอร์ตเงินสำรองฉุกเฉิน", "พอร์ตเกษียณ", "พอร์ตปันผล" เพื่อแยกสินทรัพย์ออกจากกันเด็ดขาด
          </p>
          <form onSubmit={handleCreatePortfolio} className="space-y-4">
            <div>
              <label htmlFor="create-port-name" className="block text-xs font-semibold text-slate-700 mb-1">
                ชื่อพอร์ต (Portfolio Name)
              </label>
              <input
                id="create-port-name"
                type="text"
                required
                value={newPortName}
                onChange={(e) => setNewPortName(e.target.value)}
                placeholder="e.g. พอร์ตเงินสำรองฉุกเฉิน"
                className="w-full rounded-xl border border-slate-200 bg-surface-2 px-3.5 py-2 text-sm font-bold text-slate-900 focus:outline-none focus:ring-2 focus:ring-section-accent/45"
              />
            </div>
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setCreatePortModalOpen(false)}
                className="rounded-xl px-4 py-2 text-xs font-bold text-slate-600 hover:bg-slate-100"
              >
                ยกเลิก
              </button>
              <button
                type="submit"
                disabled={creatingPort}
                className="rounded-xl bg-emerald-600 px-4 py-2 text-xs font-bold text-white shadow-md hover:bg-emerald-700 disabled:opacity-50"
              >
                {creatingPort ? 'กำลังสร้าง...' : '+ สร้างพอร์ต'}
              </button>
            </div>
          </form>
        </Modal>
      )}

      {/* Modal: Rename Portfolio */}
      {renamePortModalOpen && (
        <Modal
          titleId="rename-portfolio-title"
          onClose={() => setRenamePortModalOpen(false)}
          panelClassName="max-w-sm rounded-2xl bg-white p-6 shadow-2xl border border-emerald-100"
        >
          <h3 id="rename-portfolio-title" className="text-lg font-bold text-slate-900 mb-2 flex items-center gap-2">
            <EditPenIcon className="w-5 h-5 text-section-accent" />
            <span>แก้ไขชื่อพอร์ต</span>
          </h3>
          <p className="text-xs text-slate-500 mb-4">
            เปลี่ยนชื่อแสดงผลของพอร์ตการลงทุนที่เลือก
          </p>
          <form onSubmit={handleRenamePortfolio} className="space-y-4">
            <div>
              <label htmlFor="rename-port-name" className="block text-xs font-semibold text-slate-700 mb-1">
                ชื่อพอร์ตใหม่ (Portfolio Name)
              </label>
              <input
                id="rename-port-name"
                type="text"
                required
                value={editPortName}
                onChange={(e) => setEditPortName(e.target.value)}
                placeholder="เช่น พอร์ตเพื่อการเติบโต"
                className="w-full rounded-xl border border-slate-200 bg-surface-2 px-3.5 py-2 text-sm font-bold text-slate-900 focus:outline-none focus:ring-2 focus:ring-section-accent/45"
              />
            </div>
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setRenamePortModalOpen(false)}
                className="rounded-xl px-4 py-2 text-xs font-bold text-slate-600 hover:bg-slate-100"
              >
                ยกเลิก
              </button>
              <button
                type="submit"
                disabled={renamingPort}
                className="rounded-xl bg-emerald-600 px-4 py-2 text-xs font-bold text-white shadow-md hover:bg-emerald-700 disabled:opacity-50"
              >
                {renamingPort ? 'กำลังบันทึก...' : 'บันทึก'}
              </button>
            </div>
          </form>
        </Modal>
      )}

      {/* Modal: Delete Portfolio Confirmation */}
      {deletePortModalOpen && (
        <Modal
          titleId="delete-portfolio-title"
          onClose={() => setDeletePortModalOpen(false)}
          panelClassName="max-w-sm rounded-2xl bg-white p-6 shadow-2xl border border-rose-200"
        >
          <h3 id="delete-portfolio-title" className="text-lg font-bold text-rose-700 mb-2 flex items-center gap-2">
            <TrashIcon className="w-5 h-5" />
            <span>ยืนยันการลบพอร์ต</span>
          </h3>
          <p className="text-xs text-slate-600 leading-relaxed mb-4">
            คุณต้องการลบพอร์ต <strong className="text-slate-900">"{currentPortfolioName}"</strong> ใช่หรือไม่? การลบพอร์ตนี้ไม่สามารถย้อนกลับได้
          </p>
          <div className="flex justify-end gap-2">
            <button
              type="button"
              onClick={() => setDeletePortModalOpen(false)}
              className="rounded-xl px-4 py-2 text-xs font-bold text-slate-600 hover:bg-slate-100"
            >
              ยกเลิก
            </button>
            <button
              type="button"
              disabled={deletingPort}
              onClick={() => void handleConfirmDeletePortfolio()}
              className="rounded-xl bg-rose-600 px-4 py-2 text-xs font-bold text-white shadow-md hover:bg-rose-700 disabled:opacity-50"
            >
              {deletingPort ? 'กำลังลบ...' : 'ลบพอร์ตถาวร'}
            </button>
          </div>
        </Modal>
      )}

      {/* Error Alert */}
      {error && (
        <div className="flex items-center justify-between rounded-2xl border border-rose-200 bg-rose-50 p-4 text-rose-900 shadow-sm animate-fade-in">
          <div className="flex items-center gap-3">
            <AlertTriangleIcon className="w-5 h-5 text-rose-600 shrink-0" />
            <span className="text-sm font-semibold">{error}</span>
          </div>
          <button
            type="button"
            onClick={() => void fetchAllData(false)}
            className="rounded-xl bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-rose-700"
          >
            ลองใหม่อีกครั้ง
          </button>
        </div>
      )}

      {/* Summary Cards & Executive Dashboard */}
      <PortfolioSummaryCards
        summary={portfolioState?.summary ?? null}
        lastUpdated={portfolioState?.last_updated ?? null}
        holdings={portfolioState?.holdings ?? []}
        pvdContext={pvdContext}
        loading={loading}
        refreshingPrices={refreshingPrices}
        priceRefreshInfo={portfolioState?.price_refresh_info ?? null}
        onRefreshPrices={() => void fetchAllData(true)}
        onViewPvdStatements={() => handleTransactionViewChange('pvd')}
        performanceRows={performanceRows}
        showIncome={!noIncome}
      />

      {/* Goals: one line until opened */}
      <div className="rounded-2xl border border-emerald-100/80 bg-panel px-4 py-3 shadow-sm">
        <div className="flex items-center gap-3">
          <GoalIcon className="h-5 w-5 shrink-0 text-section-accent" />
          <div className="flex min-w-0 flex-1 flex-wrap items-center gap-x-5 gap-y-1.5">
            <h2 className="text-sm font-extrabold text-slate-900">เป้าหมาย</h2>
            {!goalsExpanded && goalsResponse?.goals.map((goal) => {
              const pct = Math.max(0, Math.min(100, goal.progress_pct ?? 0))
              return (
                <span key={`${goal.portfolio_id ?? ''}:${goal.name}`} className="flex min-w-0 items-center gap-2 text-xs text-slate-600">
                  <span className="truncate">{goal.name}</span>
                  <span className="h-1.5 w-14 shrink-0 overflow-hidden rounded-full bg-slate-100" aria-hidden="true">
                    <span className="block h-full rounded-full bg-section-accent" style={{ width: `${pct}%` }} />
                  </span>
                  <span className="shrink-0 font-bold tabular-nums text-slate-900">{pct.toFixed(0)}%</span>
                </span>
              )
            })}
            {!goalsExpanded && goalsResponse?.goals.length === 0 && <span className="text-xs text-slate-500">ยังไม่ได้ตั้ง</span>}
          </div>
          <button
            type="button"
            onClick={() => setGoalsExpanded((open) => !open)}
            aria-expanded={goalsExpanded}
            aria-label={goalsExpanded ? 'ย่อเป้าหมาย' : 'ดูรายละเอียดเป้าหมาย'}
            className="flex shrink-0 items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-bold text-slate-600 hover:bg-emerald-50 hover:text-slate-900 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
          >
            <span className="hidden sm:inline">{goalsExpanded ? 'ย่อ' : 'รายละเอียด'}</span>
            {goalsExpanded ? <ChevronUpIcon className="w-3.5 h-3.5" /> : <ChevronDownIcon className="w-3.5 h-3.5" />}
          </button>
        </div>

        {goalsExpanded && (
          <div className="mt-4 animate-fade-in">
            <Suspense
              fallback={
                <div className="rounded-xl border border-edge bg-white/70 p-6 text-center text-xs text-slate-500 animate-pulse">
                  กำลังโหลดเป้าหมายการเงิน...
                </div>
              }
            >
              <PortfolioGoalsTab
                goals={goalsResponse?.goals ?? []}
                generatedAt={goalsResponse?.generated_at ?? null}
                portfolios={portfolios}
                selectedPortfolioId={selectedPortfolioId}
                allocationPolicy={portfolioState?.allocation_policy}
                bucketSummaries={allocationsResponse?.summaries ?? []}
                onSuccess={(res) => {
                  setGoalsResponse(res)
                  api.getActualGoals().then((gRes) => setGoalsResponse(gRes)).catch(() => {})
                }}
              />
            </Suspense>
          </div>
        )}
      </div>

      {/* Tabs Control */}
      <div className="pt-2">
        <SegmentedControl options={visibleTabs} value={activeTab} onChange={handleTabChange} wrap={true} />
      </div>

      {/* Tab Panels with Keep-Alive */}
      <div className="mt-4">
        {mountedTabs['overview'] && (
          <div className={activeTab === 'overview' ? 'block' : 'hidden'}>
            <PortfolioOverviewTab
              portfolioId={selectedPortfolioId}
              loading={loading}
              bucketsReady={isPortfolioStateSynced}
              dividends={isPortfolioStateSynced ? waitingRounds : []}
              targets={portfolioState?.allocation_targets ?? []}
              summaries={allocationsResponse?.summaries ?? []}
              warning={allocationsResponse?.warning ?? null}
              holdings={portfolioState?.holdings ?? []}
              allocationPolicy={portfolioState?.allocation_policy}
              allocationPlanOrigin={portfolioState?.allocation_plan_origin}
              onSelectBucket={handleSelectBucket}
              onSuccess={handlePortfolioStateSuccess}
              onOpenTradeModal={() => setTradeModalOpen(true)}
              onNavigateToPrinciples={() => {
                const nextParams = new URLSearchParams(searchParams)
                nextParams.set('tab', 'principles')
                setSearchParams(nextParams)
              }}
            />
          </div>
        )}

        <Suspense
          fallback={
            <div className="flow-panel rounded-2xl border border-edge p-8 text-center text-xs text-slate-500 animate-pulse">
              กำลังโหลดข้อมูลแท็บพอร์ตโฟลิโอ...
            </div>
          }
        >
          {mountedTabs['principles'] && (
            <div className={activeTab === 'principles' ? 'block space-y-6' : 'hidden'}>
              <InvestorPrinciplesTab
                portfolioId={selectedPortfolioId}
                portfolioName={currentPortfolioName}
                portfolioValueThb={isPortfolioStateSynced ? portfolioState?.summary.total_value_thb : null}
                currentBuckets={isPortfolioStateSynced ? portfolioState?.allocation_targets : undefined}
                onPortfolioChangeNeeded={() => void fetchAllData(false)}
                onNavigateToOverview={() => {
                  const nextParams = new URLSearchParams(searchParams)
                  nextParams.set('tab', 'overview')
                  setSearchParams(nextParams)
                }}
              />

              <div className="rounded-2xl border border-rose-200/70 bg-rose-50/40 p-4 sm:p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div>
                  <h3 className="text-sm font-bold text-rose-900">Danger Zone — รีเซ็ตข้อมูลพอร์ต</h3>
                  <p className="text-xs text-rose-700/90 mt-0.5">
                    ล้างประวัติธุรกรรม การถือครอง และเป้าหมายของพอร์ตนี้กลับสู่ค่าเริ่มต้น
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setResetModalOpen(true)}
                  className="shrink-0 rounded-xl border border-rose-200 bg-white px-3.5 py-2 text-xs sm:text-sm font-bold text-rose-600 shadow-sm hover:bg-rose-600 hover:text-white active:scale-98 transition-all flex items-center gap-1.5 whitespace-nowrap"
                  title="ล้างข้อมูลพอร์ตทั้งหมดกลับเป็นค่าเริ่มต้น"
                >
                  <ResetIcon className="w-4 h-4 shrink-0" />
                  <span>ล้างพอร์ต</span>
                </button>
              </div>
            </div>
          )}

          {mountedTabs['holdings'] && (
            <div className={activeTab === 'holdings' ? 'block' : 'hidden'}>
              <PortfolioHoldingsTab
                key={selectedPortfolioId}
                loading={loading}
                portfolioId={selectedPortfolioId}
                holdings={portfolioState?.holdings ?? []}
                selectedBucket={selectedBucket}
                onClearBucketFilter={handleClearBucketFilter}
                targets={portfolioState?.allocation_targets ?? []}
                allocationPolicy={portfolioState?.allocation_policy}
                onSuccess={(newState) => {
                  if (selectedPortfolioIdRef.current === selectedPortfolioId) handlePortfolioStateSuccess(newState)
                }}
                journalRows={journalRows}
                journalKeyword={journalKeyword}
                onChangeJournalKeyword={setJournalKeyword}
                onSuccessJournal={() => setJournalVersion((v) => v + 1)}
                onOpenTradeModal={() => setTradeModalOpen(true)}
                onViewTransactions={handleViewTransactionsForSymbol}
                watchlistedSymbols={watchlistedSymbols}
                onWatchlistChanged={refreshWatchlist}
                pvdMenuSyncVersion={holdingsPvdSyncVersion}
                onPvdMenuUpdated={() => setPvdStudioSyncVersion((v) => v + 1)}
              />
            </div>
          )}

          {mountedTabs['transactions'] && (
            <div className={activeTab === 'transactions' ? 'block' : 'hidden'}>
              <PortfolioTransactionsTab
                key={selectedPortfolioId}
                portfolioId={selectedPortfolioId}
                activeView={selectedTransactionView}
                onViewChange={handleTransactionViewChange}
                initialSymbol={transactionFilterSymbol}
                holdings={portfolioState?.holdings}
                onClearSymbolFilter={handleClearSymbolFilter}
                onOpenTradeModal={() => setTradeModalOpen(true)}
                onSuccess={(newState) => {
                  if (selectedPortfolioIdRef.current === selectedPortfolioId) handlePortfolioStateSuccess(newState)
                }}
              />
            </div>
          )}

          {mountedTabs['incomes'] && (
            <div className={activeTab === 'incomes' ? 'block' : 'hidden'}>
              <PortfolioIncomesTab
                state={portfolioState}
                selectedPortfolioId={selectedPortfolioId}
                onSuccess={handlePortfolioStateSuccess}
                onOpenIncomeModal={() => setIncomeModalOpen(true)}
              />
            </div>
          )}

          {mountedTabs['performance'] && (
            <div className={activeTab === 'performance' ? 'block' : 'hidden'}>
              <PortfolioPerformanceTab
                key={selectedPortfolioId}
                portfolioId={selectedPortfolioId}
                active={activeTab === 'performance'}
                portfolio={portfolioState}
              />
            </div>
          )}

          {isPortfolioStateSynced && pvdContext.hasPvd && mountedTabs['pvd'] && (
            <div className={activeTab === 'pvd' ? 'block' : 'hidden'}>
              <PvdAllocationStudio
                key={selectedPortfolioId}
                portfolioId={selectedPortfolioId}
                externalSyncVersion={pvdStudioSyncVersion}
                onMenuPersisted={() => setHoldingsPvdSyncVersion((v) => v + 1)}
              />
            </div>
          )}
        </Suspense>
      </div>

      <Suspense fallback={null}>
        {tradeModalOpen && (
          <TradeModal
            targets={portfolioState?.allocation_targets ?? []}
            holdings={portfolioState?.holdings ?? []}
            selectedPortfolioId={selectedPortfolioId}
            onClose={() => setTradeModalOpen(false)}
            onSuccess={handlePortfolioStateSuccess}
          />
        )}

        {cashFlowModalOpen && (
          <CashFlowModal
            selectedPortfolioId={selectedPortfolioId}
            holdings={portfolioState?.holdings ?? []}
            onClose={() => setCashFlowModalOpen(false)}
            onSuccess={handlePortfolioStateSuccess}
          />
        )}

        {incomeModalOpen && (
          <IncomeModal
            holdingsSymbols={dividendPayers(portfolioState?.holdings ?? [])}
            selectedPortfolioId={selectedPortfolioId}
            onClose={() => setIncomeModalOpen(false)}
            onSuccess={handlePortfolioStateSuccess}
          />
        )}

        {resetModalOpen && (
          <ResetConfirmModal
            selectedPortfolioId={selectedPortfolioId}
            onClose={() => setResetModalOpen(false)}
            onSuccess={handlePortfolioStateSuccess}
          />
        )}
      </Suspense>
    </div>
  )
}
