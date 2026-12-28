import { useState, useMemo, Fragment, useEffect, useCallback } from 'react'
import type {
  ActualHoldingDTO,
  AllocationTargetDTO,
  ActualPortfolioStateDTO,
  JournalEntryDTO,
  FundConstituentsDTO,
  PvdFundSearchItemDTO,
  PvdPlanConfigDTO,
  PvdSelectableFundDTO,
} from '../../api/types'
import { formatTHB } from '../../utils/formatters'
import { api } from '../../api/client'
import { assetTypeLabel, isCoop } from '../../lib/coop'
import { westernDay } from '../../lib/dateFormat'
import JournalEntryList from './JournalEntryList'
import BatchAssignBucketModal from './Modals/BatchAssignBucketModal'
import HoldingCorrectionModal from './Modals/HoldingCorrectionModal'
import JournalModal from './Modals/JournalModal'
import FundLookThroughDrawer, { type AvailableFundItem } from './FundLookThroughDrawer'
import { hasFacts } from '../../lib/hasFacts'
import HoldingFacts from './HoldingFacts'
import WatchlistModal, { type WatchlistDraft } from './Modals/WatchlistModal'
import { PositionReviewModal } from '../equity/PositionReviewModal'
import Modal from '../ui/Modal'
import { TradeIcon, EditIcon, DeleteIcon, FolderIcon, JournalIcon } from './icons/PortfolioIcons'
import { holdingCurrency, holdingMarket } from '../../lib/holdingCurrency'
import { mentionsSymbol } from '../../lib/symbolMention'
import { isOwnNote } from '../../lib/journalEntries'
import { isUnassigned } from '../../lib/bucketMembership'
import { isPvdHolding, isValidIsoDate } from '../../lib/pvdPresentation'
import { PortfolioHoldingsSkeleton } from '../ui/FlowSkeleton'

interface Props {
  portfolioId: string
  holdings: ActualHoldingDTO[]
  selectedBucket: string | null
  onClearBucketFilter: () => void
  loading?: boolean
  targets?: AllocationTargetDTO[]
  allocationPolicy?: ActualPortfolioStateDTO['allocation_policy']
  onSuccess?: (state: ActualPortfolioStateDTO) => void
  journalRows?: JournalEntryDTO[]
  journalKeyword?: string
  onChangeJournalKeyword?: (kw: string) => void
  onSuccessJournal?: () => void
  onOpenTradeModal?: () => void
  onViewTransactions?: (symbol: string) => void
  watchlistedSymbols?: string[]
  onWatchlistChanged?: () => void
  pvdMenuSyncVersion?: number
  onPvdMenuUpdated?: () => void
}

const NO_TARGETS: AllocationTargetDTO[] = []

type SortField = 'symbol' | 'asset_type' | 'bucket_id' | 'units' | 'market_value_thb' | 'unrealized_pnl_percent' | 'pe_ratio' | 'yield_on_cost'

const NOT_A_COMPANY = new Set(['CASH', 'FUND', 'ETF', 'GOLD', 'BOND', 'CRYPTO', 'COOP'])

/** The position review reads company accounts and earnings, which these assets do not have. */
const isCompany = (h: ActualHoldingDTO) => !NOT_A_COMPANY.has(h.asset_type.toUpperCase())

/** Removing a holding erases its past, which the word "ลบ" alone does not tell. */
function removalWarning(symbols: string[]): string {
  return [
    `ลบ ${symbols.join(', ')} ออกจากพอร์ต?`,
    'ประวัติซื้อขายและปันผลทั้งหมดของรายการนี้จะหายไป และเงินสดจะถูกปรับกลับ เฉพาะรายการที่เคยหักหรือเพิ่มเงินสดในพอร์ต (ย้อนกลับไม่ได้)',
    'ถ้าขายไปแล้วจริง ให้กดยกเลิก แล้วบันทึกเป็นรายการขายแทน',
  ].join('\n\n')
}

const SORT_LABELS: [SortField, string][] = [
  ['market_value_thb', 'มูลค่า'],
  ['unrealized_pnl_percent', 'กำไร/ขาดทุน'],
  ['symbol', 'ชื่อ'],
  ['asset_type', 'ประเภท'],
  ['bucket_id', 'Bucket'],
  ['units', 'จำนวนหน่วย'],
  ['pe_ratio', 'P/E'],
  ['yield_on_cost', 'Yield on Cost'],
]

export default function PortfolioHoldingsTab({
  portfolioId,
  holdings,
  selectedBucket,
  onClearBucketFilter,
  loading = false,
  targets = NO_TARGETS,
  allocationPolicy,
  onSuccess,
  journalRows = [],
  journalKeyword = '',
  onChangeJournalKeyword,
  onSuccessJournal,
  onOpenTradeModal,
  onViewTransactions,
  watchlistedSymbols,
  onWatchlistChanged,
  pvdMenuSyncVersion = 0,
  onPvdMenuUpdated,
}: Props) {
  const [sortField, setSortField] = useState<SortField>('market_value_thb')
  const [sortAsc, setSortAsc] = useState<boolean>(false)
  const [selectedSymbols, setSelectedSymbols] = useState<Set<string>>(new Set())
  const [filterOnlyUnassigned, setFilterOnlyUnassigned] = useState(false)

  const [expandedSymbol, setExpandedSymbol] = useState<string | null>(null)
  const [drawerFundSymbol, setDrawerFundSymbol] = useState<string | null>(null)
  const [fundConstituentsCache, setFundConstituentsCache] = useState<Record<string, FundConstituentsDTO>>({})
  const [fundLoadingMap, setFundLoadingMap] = useState<Record<string, boolean>>({})
  const [pvdMenu, setPvdMenu] = useState<PvdPlanConfigDTO | null>(null)
  const [savingProxyMapping, setSavingProxyMapping] = useState(false)
  const [watchlistDraft, setWatchlistDraft] = useState<WatchlistDraft | null>(null)
  const [reviewHolding, setReviewHolding] = useState<ActualHoldingDTO | null>(null)

  const directHoldingsSymbols = useMemo(() => holdings.map((h) => h.symbol), [holdings])

  const isPvdFundSymbol = useCallback(
    (sym: string): boolean => {
      const upper = sym.trim().toUpperCase()
      if (upper.startsWith('PVD_')) return true
      const matched = holdings.find((h) => h.symbol.trim().toUpperCase() === upper)
      return matched ? isPvdHolding(matched) : false
    },
    [holdings],
  )

  useEffect(() => {
    if (pvdMenuSyncVersion > 0) {
      setFundConstituentsCache({})
      setPvdMenu(null)
    }
  }, [pvdMenuSyncVersion])

  const openLookThroughDrawer = async (symbol: string) => {
    setDrawerFundSymbol(symbol)
    let activeMenu = pvdMenu
    const isPvd = isPvdFundSymbol(symbol)
    if (isPvd && !activeMenu && typeof api.getPvdMenu === 'function') {
      try {
        activeMenu = await api.getPvdMenu(portfolioId)
        setPvdMenu(activeMenu)
      } catch (err) {
        console.warn('Could not load PVD menu for proxy lookup:', err)
      }
    }

    if (!fundConstituentsCache[symbol] && !fundLoadingMap[symbol]) {
      setFundLoadingMap((prev) => ({ ...prev, [symbol]: true }))
      try {
        const matchedFund = activeMenu?.funds?.find(
          (f) => f.fund_code.trim().toUpperCase() === symbol.trim().toUpperCase(),
        )
        const proxyOverride = matchedFund?.proxy_symbol?.trim() || null
        const res = await api.getFundConstituents(proxyOverride || symbol, portfolioId)
        if (res) {
          setFundConstituentsCache((prev) => ({ ...prev, [symbol]: { ...res, symbol } }))
        }
      } catch (err) {
        console.warn('Could not fetch fund constituents:', err)
      } finally {
        setFundLoadingMap((prev) => ({ ...prev, [symbol]: false }))
      }
    }
  }

  const handleSaveProxyMapping = async (
    fundCode: string,
    nextProxy: string | null,
    pickedItem?: PvdFundSearchItemDTO,
  ) => {
    setSavingProxyMapping(true)
    try {
      const baseMenu: PvdPlanConfigDTO =
        pvdMenu ??
        (typeof api.getPvdMenu === 'function'
          ? await api.getPvdMenu(portfolioId)
          : { schema_version: 1, plan_name: '', funds: [] })

      const upperCode = fundCode.trim().toUpperCase()
      const existingFunds = baseMenu.funds ?? []
      const hasExisting = existingFunds.some((f) => f.fund_code.trim().toUpperCase() === upperCode)
      const matchingHolding = holdings.find((h) => h.symbol.trim().toUpperCase() === upperCode)

      const nextFunds: PvdSelectableFundDTO[] = hasExisting
        ? existingFunds.map((f) =>
            f.fund_code.trim().toUpperCase() === upperCode
              ? {
                  ...f,
                  proxy_symbol: nextProxy,
                  ...(pickedItem
                    ? {
                        asset_class: pickedItem.inferred_asset_class,
                        region: pickedItem.inferred_region,
                        fx_hedged: pickedItem.inferred_fx_hedged,
                        ...(pickedItem.inferred_equity_ratio != null
                          ? { equity_ratio_override: pickedItem.inferred_equity_ratio }
                          : {}),
                      }
                    : {}),
                }
              : f,
          )
        : [
            ...existingFunds,
            {
              fund_code: upperCode,
              display_name: matchingHolding?.company_name || pickedItem?.name || upperCode,
              proxy_symbol: nextProxy,
              asset_class: pickedItem?.inferred_asset_class ?? 'EQUITY_GLOBAL',
              region: pickedItem?.inferred_region ?? 'Global',
              fx_hedged: pickedItem?.inferred_fx_hedged ?? 'unknown',
              selection_mode: 'include',
              min_weight_pct: 0,
              max_weight_pct: 100,
              equity_ratio_override: pickedItem?.inferred_equity_ratio ?? null,
            },
          ]

      const saved = await api.savePvdMenu({ ...baseMenu, funds: nextFunds }, portfolioId)
      setPvdMenu(saved)
      onPvdMenuUpdated?.()

      setFundConstituentsCache((prev) => {
        const next = { ...prev }
        delete next[fundCode]
        return next
      })
      api.invalidateFundApiCache?.()
      setFundLoadingMap((prev) => ({ ...prev, [fundCode]: true }))
      try {
        const refreshed = await api.getFundConstituents(nextProxy || fundCode, portfolioId, true)
        if (refreshed) {
          setFundConstituentsCache((prev) => ({ ...prev, [fundCode]: { ...refreshed, symbol: fundCode } }))
        }
      } catch (err) {
        console.warn('Could not refresh fund constituents after mapping change:', err)
      } finally {
        setFundLoadingMap((prev) => ({ ...prev, [fundCode]: false }))
      }
    } finally {
      setSavingProxyMapping(false)
    }
  }

  const fundHoldings = useMemo<AvailableFundItem[]>(() => {
    return holdings
      .filter((h) => h.asset_type === 'Fund' || isPvdHolding(h) || h.symbol.startsWith('PVD_'))
      .map((h) => ({
        symbol: h.symbol,
        name: h.company_name || h.symbol,
        asset_type: h.asset_type,
      }))
  }, [holdings])

  const [journalModalOpen, setJournalModalOpen] = useState(false)
  const [journalModalSymbol, setJournalModalSymbol] = useState<string | undefined>(undefined)
  const [allEntriesModalOpen, setAllEntriesModalOpen] = useState(false)

  const [batchAssignModalOpen, setBatchAssignModalOpen] = useState(false)
  const [editingHolding, setEditingHolding] = useState<ActualHoldingDTO | null>(null)
  const [batchDeleteLoading, setBatchDeleteLoading] = useState(false)
  const [selectionNotice, setSelectionNotice] = useState<string | null>(null)

  const currentHoldingBySymbol = useMemo(
    () => new Map(holdings.map((holding) => [holding.symbol, holding])),
    [holdings],
  )

  useEffect(() => {
    const invalidSelectedSymbols = Array.from(selectedSymbols).filter((symbol) => {
      const currentHolding = currentHoldingBySymbol.get(symbol)
      return !currentHolding
    })
    if (invalidSelectedSymbols.length > 0) {
      setSelectedSymbols(new Set())
      setBatchAssignModalOpen(false)
      setSelectionNotice('ยกเลิกการเลือกแล้ว เพราะรายการในพอร์ตเปลี่ยน')
    }

    if (editingHolding) {
      const currentHolding = currentHoldingBySymbol.get(editingHolding.symbol)
      if (!currentHolding || isPvdHolding(currentHolding)) setEditingHolding(null)
    }
    if (batchAssignModalOpen && Array.from(selectedSymbols).some((symbol) => !currentHoldingBySymbol.get(symbol))) {
      setBatchAssignModalOpen(false)
    }
  }, [holdings, currentHoldingBySymbol, selectedSymbols, editingHolding, batchAssignModalOpen])

  const getValidatedSelectedSymbolsForAssign = (): string[] | null => {
    const symbols = Array.from(selectedSymbols)
    const invalidSymbols = symbols.filter((symbol) => !currentHoldingBySymbol.get(symbol))
    if (symbols.length === 0 || invalidSymbols.length > 0) {
      setSelectionNotice('รายการที่เลือกเปลี่ยนไป กรุณาเลือกสินทรัพย์ใหม่ก่อนทำรายการ')
      return null
    }
    return symbols
  }

  const getValidatedSelectedSymbolsForDelete = (): string[] | null => {
    const symbols = Array.from(selectedSymbols)
    const invalidSymbols = symbols.filter((symbol) => {
      const holding = currentHoldingBySymbol.get(symbol)
      return !holding || isPvdHolding(holding)
    })
    if (symbols.length === 0 || invalidSymbols.length > 0) {
      setSelectionNotice('รายการที่เลือกมี PVD รวมอยู่ ซึ่งอัปเดตจาก Statement จึงลบรายกองไม่ได้')
      return null
    }
    return symbols
  }

  const openBatchAssignModal = () => {
    if (getValidatedSelectedSymbolsForAssign()) setBatchAssignModalOpen(true)
  }

  const handleBatchDelete = async () => {
    if (!onSuccess) return
    const symbols = getValidatedSelectedSymbolsForDelete()?.filter((symbol) => !symbol.startsWith('CASH_'))
    if (!symbols) return
    if (symbols.length === 0) {
      setSelectionNotice('ลบเงินสดไม่ได้ ใช้ปุ่ม ฝาก/ถอน แทน')
      return
    }
    if (!window.confirm(removalWarning(symbols))) return
    setBatchDeleteLoading(true)
    try {
      const state = await api.batchRemoveHoldings({ symbols }, portfolioId)
      setSelectedSymbols(new Set())
      onSuccess(state)
    } catch (err: any) {
      alert(err?.message || 'ลบรายการไม่สำเร็จ')
    } finally {
      setBatchDeleteLoading(false)
    }
  }

  const handleRemoveSingle = async (symbol: string) => {
    if (!onSuccess) return
    const holding = currentHoldingBySymbol.get(symbol)
    if (!holding || isPvdHolding(holding)) {
      setSelectionNotice('ยอด PVD อัปเดตจาก Statement จึงลบรายกองไม่ได้')
      return
    }
    if (!window.confirm(removalWarning([symbol]))) return
    try {
      const state = await api.removeHolding(symbol, portfolioId)
      onSuccess(state)
    } catch (err: any) {
      alert(err?.message || 'ลบรายการไม่สำเร็จ')
    }
  }

  // Unassigned holdings calculation (WP13 Task 9)
  const unassignedHoldings = useMemo(
    () => holdings.filter((h) => isUnassigned(h, targets)),
    [holdings, targets]
  )
  const assignableUnassignedHoldings = useMemo(
    () => unassignedHoldings,
    [unassignedHoldings],
  )
  const unassignedTotalValue = useMemo(
    () => unassignedHoldings.reduce((sum, h) => sum + (h.market_value_thb || 0), 0),
    [unassignedHoldings]
  )

  // Filter holdings by URL/selected bucket and unassigned toggle
  const filteredHoldings = useMemo(() => {
    let list = holdings
    if (selectedBucket) {
      list = list.filter((h) =>
        selectedBucket === 'unassigned' ? isUnassigned(h, targets) : h.bucket_id === selectedBucket
      )
    }
    if (filterOnlyUnassigned) {
      list = list.filter((h) => isUnassigned(h, targets))
    }
    return list
  }, [holdings, targets, selectedBucket, filterOnlyUnassigned])

  useEffect(() => {
    const visibleSymbols = new Set(filteredHoldings.map((holding) => holding.symbol))
    if (Array.from(selectedSymbols).some((symbol) => !visibleSymbols.has(symbol))) {
      setSelectedSymbols(new Set())
      setBatchAssignModalOpen(false)
      setSelectionNotice('ยกเลิกการเลือกแล้ว เพราะตัวกรองรายการเปลี่ยน')
    }
  }, [filteredHoldings, selectedSymbols])

  // Sort holdings
  const sortedHoldings = useMemo(() => {
    return [...filteredHoldings].sort((a, b) => {
      let valA: any = sortField === 'unrealized_pnl_percent' && isPvdHolding(a) ? null : a[sortField]
      let valB: any = sortField === 'unrealized_pnl_percent' && isPvdHolding(b) ? null : b[sortField]

      if (valA === null || valA === undefined) valA = -Infinity
      if (valB === null || valB === undefined) valB = -Infinity

      if (typeof valA === 'string' && typeof valB === 'string') {
        return sortAsc ? valA.localeCompare(valB) : valB.localeCompare(valA)
      }
      return sortAsc ? valA - valB : valB - valA
    })
  }, [filteredHoldings, sortField, sortAsc])

  // Positions with nothing left in them are folded under the table, and cannot be ticked while hidden
  const [showEmptied, setShowEmptied] = useState(false)
  const emptied = useMemo(() => sortedHoldings.filter((h) => !(h.units > 0)), [sortedHoldings])
  const selectableHoldings = useMemo(
    () => [...sortedHoldings.filter((h) => h.units > 0), ...(showEmptied ? emptied : [])],
    [sortedHoldings, emptied, showEmptied],
  )
  const toggleEmptied = () => {
    if (showEmptied) setSelectedSymbols((prev) => new Set([...prev].filter((s) => !emptied.some((h) => h.symbol === s))))
    setShowEmptied(!showEmptied)
  }
  const showFacts = selectableHoldings.some(hasFacts)
  const columns = showFacts ? 8 : 7
  const selectedVisibleCount = selectableHoldings.filter((holding) => selectedSymbols.has(holding.symbol)).length
  const allVisibleSelectableSelected = selectableHoldings.length > 0 && selectedVisibleCount === selectableHoldings.length

  const handleSort = (field: SortField) => {
    if (sortField === field) {
      setSortAsc(!sortAsc)
    } else {
      setSortField(field)
      setSortAsc(false)
    }
  }

  const toggleSelectAll = () => {
    if (allVisibleSelectableSelected) {
      setSelectedSymbols(new Set())
    } else {
      setSelectedSymbols(new Set(selectableHoldings.map((h) => h.symbol)))
    }
    setSelectionNotice(null)
  }

  const toggleSelect = (symbol: string) => {
    const holding = currentHoldingBySymbol.get(symbol)
    if (!holding) return
    const next = new Set(selectedSymbols)
    if (next.has(symbol)) {
      next.delete(symbol)
    } else {
      next.add(symbol)
    }
    setSelectedSymbols(next)
    setSelectionNotice(null)
  }

  const formatPrice = (usd: number | null, thb: number | null) => {
    if (usd !== null && usd !== undefined) return `$${usd.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
    if (thb !== null && thb !== undefined) return `฿${thb.toLocaleString('th-TH', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
    return 'N/A'
  }

  const renderSortIndicator = (field: SortField) => {
    if (sortField !== field) return <span className="opacity-20 ml-1">⇅</span>
    return <span className="text-flow-blue ml-1 font-bold">{sortAsc ? '▲' : '▼'}</span>
  }

  if (loading && holdings.length === 0) {
    return <PortfolioHoldingsSkeleton />
  }

  return (
    <div className="space-y-4">
      {/* Unassigned Holdings Banner (WP13 Task 9) */}
      {unassignedHoldings.length > 0 && !selectedBucket && (
        <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 rounded-2xl border border-amber-300 bg-gradient-to-r from-amber-50/90 via-white to-orange-50/70 p-4 shadow-sm animate-fade-in">
          <div className="flex items-start gap-3">
            <span className="text-2xl shrink-0 mt-0.5">⚠️</span>
            <div>
              <div className="text-sm font-bold text-amber-950 flex items-center gap-2">
                <span>พบสินทรัพย์ที่ยังไม่ได้จัดหมวดหมู่ (Unassigned)</span>
                <span className="rounded-full bg-amber-200/90 px-2 py-0.5 text-xs font-bold text-amber-900">
                  {unassignedHoldings.length} รายการ
                </span>
              </div>
              <p className="text-xs text-amber-800/90 mt-0.5">
                มีสินทรัพย์มูลค่ารวม <strong className="font-bold text-amber-950">{formatTHB(unassignedTotalValue)}</strong> ที่ยังไม่ได้กำหนด Strategy Bucket
                {unassignedHoldings.some(isPvdHolding) && <span className="block mt-1">ยอด PVD อัปเดตจาก Statement แต่เลือก Bucket ให้ได้</span>}
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2 shrink-0 w-full sm:w-auto justify-end">
            <button
              type="button"
              onClick={() => setFilterOnlyUnassigned(!filterOnlyUnassigned)}
              className={`rounded-xl px-3 py-1.5 text-xs font-bold transition-all border ${
                filterOnlyUnassigned
                  ? 'bg-amber-200 border-amber-400 text-amber-950'
                  : 'bg-white border-amber-300 text-amber-900 hover:bg-amber-100'
              }`}
            >
              {filterOnlyUnassigned ? 'แสดงทั้งหมด' : 'กรองเฉพาะ Unassigned'}
            </button>
            <button
              type="button"
              onClick={() => {
                const symbols = assignableUnassignedHoldings.map((holding) => holding.symbol)
                if (symbols.length === 0) return
                setSelectedSymbols(new Set(symbols))
                setSelectionNotice(null)
                setBatchAssignModalOpen(true)
              }}
              disabled={assignableUnassignedHoldings.length === 0}
              className="rounded-xl bg-amber-600 px-3.5 py-1.5 text-xs font-bold text-white shadow-sm hover:bg-amber-700 active:scale-98 transition-all flex items-center gap-1.5 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <FolderIcon className="h-3.5 w-3.5" />
              <span>จัดเข้า Bucket ({assignableUnassignedHoldings.length})</span>
            </button>
          </div>
        </div>
      )}

      {selectionNotice && (
        <div role="status" className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-2 text-xs font-semibold text-amber-900">
          {selectionNotice}
        </div>
      )}

      {/* Bucket Filter Active Banner */}
      {selectedBucket && (
        <div className="flex items-center justify-between rounded-xl border border-sky-200 bg-sky-50/80 px-4 py-3 text-sm text-sky-900 shadow-sm animate-fade-in">
          <div className="flex items-center gap-2">
            <span className="font-bold">🔍 กำลังกรองเฉพาะ Strategy Bucket:</span>
            <span className="rounded-lg bg-flow-blue px-2.5 py-0.5 font-mono tabular-nums text-xs font-semibold text-white">
              {targets.find((t) => t.bucket_id === selectedBucket)?.name ?? (selectedBucket === 'unassigned' ? 'ยังไม่จัดกลุ่ม' : 'Bucket ที่เลือก')}
            </span>
            <span className="text-xs text-sky-700">({filteredHoldings.length} รายการ)</span>
          </div>
          <button
            type="button"
            onClick={onClearBucketFilter}
            className="flex items-center gap-1 rounded-lg border border-sky-300 bg-white px-3 py-1 text-xs font-semibold text-sky-700 transition-colors hover:bg-sky-100"
          >
            <span>ล้างตัวกรอง</span>
            <span>✕</span>
          </button>
        </div>
      )}

      {/* Floating Action Bar (Visible when selections made) */}
      {selectedVisibleCount > 0 && (
        <div className="sticky top-4 z-20 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-sky-200/90 bg-white/95 backdrop-blur-md px-5 py-3 text-slate-800 shadow-[0_12px_30px_rgba(14,165,233,0.12)] animate-bounce-short">
          <div className="flex items-center gap-3">
            <span className="rounded-full bg-sky-100 border border-sky-200 px-3 py-0.5 text-xs font-extrabold text-sky-800">
              {selectedVisibleCount} Selected
            </span>
            <span className="text-xs text-slate-600 font-medium">
              เลือกสินทรัพย์เพื่อดำเนินการแบบกลุ่ม (Batch Actions)
            </span>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={openBatchAssignModal}
              className="rounded-lg bg-flow-blue px-3 py-1.5 text-xs font-bold text-white shadow-md hover:bg-sky-600 transition-colors flex items-center gap-1.5"
            >
              <FolderIcon className="h-3.5 w-3.5" />
              <span>เปลี่ยน Bucket ({selectedVisibleCount})</span>
            </button>
            <button
              type="button"
              onClick={handleBatchDelete}
              disabled={batchDeleteLoading || !onSuccess}
              className="rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-bold text-white shadow-md hover:bg-rose-700 disabled:opacity-50 transition-colors flex items-center gap-1.5"
            >
              <DeleteIcon className="h-3.5 w-3.5" />
              <span>{batchDeleteLoading ? 'กำลังลบ...' : `ลบที่เลือก (${selectedVisibleCount})`}</span>
            </button>
            <button
              type="button"
              onClick={() => { setSelectedSymbols(new Set()); setSelectionNotice(null) }}
              className="rounded-lg border border-slate-200 bg-slate-100 px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-200 transition-colors"
            >
              ยกเลิก
            </button>
          </div>
        </div>
      )}

      <div className="rounded-2xl border border-sky-100 bg-panel shadow-sm overflow-hidden">
        <div className="border-b border-sky-100 bg-sky-50/40 px-4 sm:px-6 py-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-bold text-slate-900">Portfolio Holdings ({filteredHoldings.length - emptied.length})</h3>
            {holdings.some(isPvdHolding) && (
              <p className="mt-1 text-xs font-medium text-teal-800">
                Statement มียอดเงินต้นรวม จึงยังแสดงต้นทุนและผลตอบแทนจริงรายกองไม่ได้
              </p>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {onSuccessJournal && (
              <button
                type="button"
                onClick={() => setAllEntriesModalOpen(true)}
                className="rounded-xl bg-flow-blue px-3.5 py-1.5 text-xs font-bold text-white shadow-sm hover:bg-sky-600 transition-colors flex items-center gap-1.5"
              >
                <JournalIcon className="h-4 w-4" />
                <span>Trading Journal ({journalRows.filter((e) => isOwnNote(e.content)).length})</span>
              </button>
            )}
            <label className="flex items-center gap-1.5 text-xs font-medium text-slate-500">
              เรียงตาม
              <select
                value={sortField}
                onChange={(e) => {
                  setSortField(e.target.value as SortField)
                  setSortAsc(false)
                }}
                className="rounded-lg border border-sky-200 bg-white px-2 py-1.5 text-xs text-slate-800 focus:border-flow-blue focus:outline-none"
              >
                {SORT_LABELS.map(([field, label]) => (
                  <option key={field} value={field}>{label}</option>
                ))}
              </select>
            </label>
          </div>
        </div>

        <div className="overflow-x-auto custom-scrollbar [container-type:inline-size]">
          {/* On a phone each row is laid out as a card; the header is replaced by the sort menu above */}
          <table className="block wide:table w-full text-left text-sm">
            <thead className="hidden wide:table-header-group">
              <tr className="border-b border-sky-100 bg-slate-50/90 font-bold uppercase tracking-wider text-xs text-slate-700 whitespace-nowrap">
                <th className="w-10 pl-4 pr-1 py-3.5 text-center">
                  <input
                    type="checkbox"
                    aria-label="Select all holdings"
                    checked={allVisibleSelectableSelected}
                    ref={(input) => { if (input) input.indeterminate = selectedVisibleCount > 0 && !allVisibleSelectableSelected }}
                    disabled={selectableHoldings.length === 0}
                    onChange={toggleSelectAll}
                    title={selectableHoldings.length === 0 ? 'ไม่มีสินทรัพย์ทั่วไปที่เลือกได้' : undefined}
                    className="h-4 w-4 rounded border-sky-300 text-flow-blue focus:ring-flow-cyan"
                  />
                </th>
                <th className="px-3 py-3.5">
                  <span className="flex items-center gap-3">
                    {([['symbol', 'Symbol'], ['asset_type', 'Type'], ['bucket_id', 'Bucket']] as [SortField, string][]).map(([field, label]) => (
                      <button
                        key={field}
                        type="button"
                        onClick={() => handleSort(field)}
                        className="font-bold uppercase tracking-wider hover:text-flow-blue"
                      >
                        {label} {renderSortIndicator(field)}
                      </button>
                    ))}
                  </span>
                </th>
                <th className="px-3 py-3.5 text-right cursor-pointer select-none hover:text-flow-blue" onClick={() => handleSort('units')}>
                  Units / Avg {renderSortIndicator('units')}
                </th>
                <th className="px-3 py-3.5 text-right">Price</th>
                <th className="px-3 py-3.5 text-right cursor-pointer select-none hover:text-flow-blue" onClick={() => handleSort('market_value_thb')}>
                  Value (THB) {renderSortIndicator('market_value_thb')}
                </th>
                <th className="px-3 py-3.5 text-right cursor-pointer select-none hover:text-flow-blue" onClick={() => handleSort('unrealized_pnl_percent')}>
                  P/L {renderSortIndicator('unrealized_pnl_percent')}
                </th>
                {showFacts && <th className="hidden roomy:table-cell px-3 py-3.5">ข้อมูลบริษัท</th>}
                <th className="px-3 py-3.5"><span className="sr-only">Actions</span></th>
              </tr>
            </thead>
            <tbody className="block wide:table-row-group divide-y divide-sky-100 wide:divide-sky-50">
              {selectableHoldings.map((h) => {
                const isPvd = isPvdHolding(h)
                const isSelected = selectedSymbols.has(h.symbol)
                const isPos = (h.unrealized_pnl_percent ?? 0) >= 0
                const statementNav = Number(h.pvd_valuation?.statement_nav)
                const displayStatementNav = h.pvd_valuation?.statement_nav && Number.isFinite(statementNav)
                  ? statementNav.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 4 })
                  : 'N/A'
                const statementDate = isValidIsoDate(h.pvd_valuation?.as_of_date)
                  ? westernDay(h.pvd_valuation.as_of_date)
                  : 'ไม่ทราบวันที่ Statement'
                const isUsd = holdingCurrency(h) === 'USD'
                const symbolEntries = (journalRows || []).filter((e) => mentionsSymbol(e.content, h.symbol))
                const ownEntryCount = symbolEntries.filter((e) => isOwnNote(e.content)).length
                const bucketTarget = targets.find((t) => t.bucket_id === h.bucket_id)
                const bucketDisplayName = bucketTarget ? bucketTarget.name : null

                return (
                  <Fragment key={h.symbol}>
                    <tr
                      className={`grid grid-cols-[auto_minmax(0,1fr)_auto] gap-x-3 gap-y-2 p-4 wide:table-row transition-colors ${
                        isSelected ? 'bg-flow-cyan/10' : 'hover:bg-sky-50/50'
                      }`}
                    >
                      {/* Checkbox */}
                      <td className="col-start-1 row-start-1 pt-0.5 wide:py-4 wide:pl-4 wide:pr-1 text-center align-top">
                        <input
                          type="checkbox"
                          aria-label={`Select ${h.symbol}`}
                          checked={isSelected}
                          onChange={() => toggleSelect(h.symbol)}
                          className="h-4 w-4 rounded border-sky-300 text-flow-blue focus:ring-flow-cyan"
                        />
                      </td>

                      {/* Col 1: Symbol (Line 1) + Company Name (Line 2) + Glass-Box Look-Through Badge */}
                      <td className="col-start-2 row-start-1 row-span-2 min-w-0 wide:max-w-[250px] wide:px-3 wide:py-4 align-top">
                        <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                          <span className="font-extrabold text-slate-900 text-base tracking-tight font-mono">{h.symbol}</span>
                          <span className={`rounded border px-1.5 py-px text-[11px] font-bold ${
                            h.asset_type === 'Gold'
                              ? 'bg-amber-100/80 border-amber-300 text-amber-900'
                              : 'bg-sky-50 border-sky-100 text-sky-800'
                          }`}>
                            {assetTypeLabel(h.asset_type)}
                          </span>
                        </div>
                        <div
                          className="mt-0.5 text-xs text-slate-500 line-clamp-1 font-medium"
                          title={h.company_name || undefined}
                        >
                          {h.company_name || (
                            h.asset_type === 'Gold'
                              ? 'ARR Paotang Gold 99.99%'
                              : isPvd
                                ? `BBLAM PVD (${h.pvd_valuation?.sub_fund_code || h.symbol})`
                                : h.asset_type === 'Cash' ? 'เงินสด' : isCoop(h.asset_type) ? 'ใช้ราคาที่ซื้อล่าสุด' : 'N/A'
                          )}
                        </div>
                        <div className="mt-1.5">
                          {!isUnassigned(h, targets) ? (
                            <div className="flex flex-col items-start gap-1">
                              <button
                                type="button"
                                onClick={() => {
                                  setSelectedSymbols(new Set([h.symbol]))
                                  setBatchAssignModalOpen(true)
                                }}
                                className="-my-1.5 min-h-10 font-semibold text-slate-600 text-xs hover:text-flow-blue transition-colors text-left flex items-center gap-1 group wide:my-0 wide:min-h-0"
                                title="คลิกเพื่อเปลี่ยน Bucket ให้กับสินทรัพย์นี้"
                              >
                                <span>{bucketDisplayName || 'Bucket ที่ไม่อยู่ในแผน'}</span>
                                <span className="text-[11px] text-slate-500 group-hover:text-flow-blue">✎</span>
                              </button>
                              {(() => {
                                const pb = allocationPolicy?.purpose_buckets?.find(
                                  (p) => p.bucket_id === h.bucket_id
                                )
                                if (
                                  pb?.eligible_assets &&
                                  pb.eligible_assets.length > 0 &&
                                  !pb.eligible_assets.includes(h.asset_type) &&
                                  !pb.eligible_assets.includes('All')
                                ) {
                                  return (
                                    <span
                                      className="text-[11px] text-amber-800 bg-amber-100/80 rounded px-1.5 py-0.5 font-medium whitespace-nowrap"
                                      title={`ประเภทสินทรัพย์ ${assetTypeLabel(h.asset_type)} ไม่อยู่ในรายชื่อสินทรัพย์ที่แนะนำสำหรับ Bucket นี้`}
                                    >
                                      ⚠️ นอกเกณฑ์แนะนำ
                                    </span>
                                  )
                                }
                                return null
                              })()}
                            </div>
                          ) : (
                            <button
                              type="button"
                              onClick={() => {
                                setSelectedSymbols(new Set([h.symbol]))
                                setBatchAssignModalOpen(true)
                              }}
                              className="inline-flex items-center gap-1 rounded bg-amber-100/90 hover:bg-amber-200 text-amber-900 px-2 min-h-10 wide:min-h-0 wide:py-0.5 text-[11px] font-bold shadow-sm transition-colors whitespace-nowrap"
                              title="คลิกเพื่อกำหนด Bucket ให้กับสินทรัพย์นี้"
                            >
                              <span>⚠️ ยังไม่ระบุหมวด</span>
                            </button>
                          )}
                        </div>
                        {(h.asset_type === 'Fund' || isPvd || h.symbol.startsWith('PVD_')) && (
                          <div className="mt-1.5 flex items-center gap-1.5 flex-wrap">
                            <button
                              type="button"
                              onClick={() => openLookThroughDrawer(h.symbol)}
                              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-bold border transition-all shadow-sm ${
                                drawerFundSymbol === h.symbol
                                  ? 'bg-blue-600 text-white border-blue-600 shadow-sm'
                                  : 'bg-sky-50 text-blue-700 border-sky-200 hover:bg-sky-100 hover:border-sky-300'
                              }`}
                              title="คลิกเพื่อส่องดูไส้ในกองทุน (หุ้นหลักและกลุ่มธุรกิจ)"
                            >
                              <span>🔍 ส่องไส้ในกองทุน</span>
                              <span className="text-[11px]">→</span>
                            </button>
                            {fundConstituentsCache[h.symbol]?.master_fund_ticker && (
                              <span className="text-[11px] font-mono px-1.5 py-0.5 rounded bg-blue-50 text-blue-700 border border-blue-200 font-semibold">
                                Master: {fundConstituentsCache[h.symbol]?.master_fund_ticker}
                              </span>
                            )}
                          </div>
                        )}
                      </td>

                      {/* Col 3: Shares/Units (Line 1) + Avg Cost (Line 2) */}
                      <td className="col-start-2 row-start-3 wide:text-right wide:px-3 wide:py-4 align-top tabular-nums">
                        <div className="font-extrabold text-slate-900 text-base font-mono">
                          {h.units.toLocaleString('en-US', { maximumFractionDigits: 4 })}
                          {h.asset_type === 'Gold' && (
                            <span className="text-xs font-semibold text-amber-800 ml-1">Oz</span>
                          )}
                        </div>
                        <div className="mt-0.5 text-xs text-slate-500 font-medium">
                          Avg: {isPvd ? (
                            <span className="font-bold text-slate-500 font-mono" title="ไม่มีต้นทุนซื้อจริงรายกองจาก Statement">—</span>
                          ) : (
                            <span className="font-bold text-slate-800 font-mono">{formatPrice(h.avg_cost_usd, h.avg_cost_thb)}</span>
                          )}
                        </div>
                      </td>

                      {/* Col 4: Current Price (Line 1) + Currency tag (Line 2) */}
                      <td className="col-start-3 row-start-3 text-right wide:max-w-[130px] wide:px-3 wide:py-4 align-top tabular-nums">
                        <div className="font-extrabold text-slate-900 text-base font-mono">
                          {isPvd
                            ? displayStatementNav
                            : formatPrice(isUsd ? h.current_price_usd : null, h.current_price_thb)}
                        </div>
                        <div className="mt-0.5 text-xs text-slate-500 font-semibold">
                          {isPvd
                            ? <>NAV ตาม Statement <span className="whitespace-nowrap">{statementDate}</span></>
                            : isUsd ? 'USD' : 'THB'}
                        </div>
                      </td>

                      {/* Col 5: Market Value THB (Line 1) + Market Cap (Line 2) */}
                      <td className="col-start-3 row-start-1 text-right wide:px-3 wide:py-4 align-top tabular-nums">
                        <div className="font-extrabold text-slate-950 text-base font-mono">
                          {h.valuation_status === 'MISSING_PRICE' ? (
                            <span className="text-amber-700" title="ไม่มีราคาปัจจุบัน จึงยังไม่ถูกนับใน NAV">ไม่มีราคา</span>
                          ) : (
                            formatTHB(h.market_value_thb)
                          )}
                        </div>
                        {isPvd && <div className="mt-0.5 text-xs text-slate-500 font-medium">มูลค่าตาม Statement</div>}
                      </td>

                      {/* Col 6: Unrealized PnL % (Line 1) + Unrealized PnL Value (Line 2) */}
                      <td className="col-start-3 row-start-2 text-right wide:max-w-[130px] wide:px-3 wide:py-4 align-top tabular-nums">
                        {isPvd ? (
                          <span className="text-slate-500 text-sm" title="ดูผลประโยชน์รวมตาม Statement">
                            <span className="block font-bold" aria-label="ไม่มีผลตอบแทนจริงรายกอง">—</span>
                            <span className="mt-0.5 block text-[11px]">ดูผลประโยชน์รวมตาม Statement</span>
                          </span>
                        ) : h.unrealized_pnl_percent !== null ? (
                          <>
                            <div className={`font-extrabold text-base font-mono ${isPos ? 'text-emerald-600' : 'text-rose-600'}`}>
                              {isPos ? '+' : ''}
                              {h.unrealized_pnl_percent.toFixed(2)}%
                            </div>
                            <div className={`mt-0.5 whitespace-nowrap text-xs font-bold font-mono ${isPos ? 'text-emerald-700' : 'text-rose-700'}`}>
                              {isPos ? '+' : ''}
                              {formatTHB(h.unrealized_pnl_value ?? 0)}
                            </div>
                          </>
                        ) : (
                          <span className="text-slate-500 text-sm">-</span>
                        )}
                      </td>

                      {/* Company figures: in the card on a phone, in their own column on a wide screen, else in the opened row */}
                      {showFacts && (
                        <td className={`col-start-2 col-span-2 row-start-4 wide:hidden roomy:table-cell wide:max-w-[215px] wide:px-3 wide:py-4 align-top ${hasFacts(h) ? '' : 'hidden'}`}>
                          {hasFacts(h) ? <HoldingFacts holding={h} /> : <span className="text-slate-400">—</span>}
                        </td>
                      )}

                      {/* Col 10: Actions */}
                      <td className="col-start-1 col-span-3 wide:pl-2 wide:pr-4 wide:py-4 align-top">
                        <div className={`flex flex-wrap items-center wide:justify-end gap-1.5 wide:ml-auto [@container(min-width:1280px)]:w-[260px] ${showFacts ? 'wide:w-[150px]' : 'wide:w-[170px]'}`}>
                          {/* Journal Button */}
                          <button
                            type="button"
                            onClick={() => setExpandedSymbol(expandedSymbol === h.symbol ? null : h.symbol)}
                            className={`h-8 px-2.5 rounded-lg border text-xs font-bold transition-all flex items-center justify-center gap-1 shadow-sm ${
                              expandedSymbol === h.symbol
                                ? 'border-flow-blue bg-flow-blue text-white shadow-sm'
                                : 'border-sky-200 bg-sky-50 text-sky-700 hover:bg-sky-600 hover:text-white'
                            }`}
                            title="ดู/เขียน Trading Journal สำหรับหุ้นนี้"
                          >
                            <JournalIcon className="h-4 w-4" />
                            <span>{ownEntryCount}</span>
                          </button>

                          {/* Transactions Button */}
                          {onViewTransactions && h.asset_type !== 'Cash' && (
                            <button
                              type="button"
                              onClick={() => onViewTransactions(h.symbol)}
                              className="h-8 px-2.5 rounded-lg border border-emerald-200 bg-emerald-50 text-xs font-bold text-emerald-700 hover:bg-emerald-600 hover:text-white transition-all flex items-center justify-center gap-1 shadow-sm"
                              title={isPvd ? `ดูประวัติ Statement ของ ${h.symbol}` : `ดูประวัติ Transactions ของ ${h.symbol}`}
                            >
                              <TradeIcon className="h-4 w-4" />
                              <span>{isPvd ? 'Statement' : 'เทรด'}</span>
                            </button>
                          )}

                          {/* Position Review Modal Trigger Button */}
                          {!isPvd && isCompany(h) && (
                            <button
                              type="button"
                              onClick={() => setReviewHolding(h)}
                              className="h-8 px-2 rounded-lg border border-blue-200 bg-blue-50 text-xs font-bold text-blue-700 hover:bg-blue-600 hover:text-white transition-all flex items-center justify-center shadow-sm"
                              title={`ดู Position Review ของ ${h.symbol}`}
                            >
                              🔍
                            </button>
                          )}

                          {/* Edit Button */}
                          {!isPvd && h.asset_type !== 'Cash' && (
                            <button
                              type="button"
                              onClick={() => setEditingHolding(h)}
                              className="h-8 w-8 rounded-lg border border-sky-200 bg-sky-50 text-flow-blue hover:bg-flow-blue hover:text-white transition-all flex items-center justify-center shadow-sm"
                              title="แก้ไข / ปรับปรุงข้อมูล"
                            >
                              <EditIcon className="h-4 w-4" />
                            </button>
                          )}

                          {/* Delete Button */}
                          {onSuccess && !isPvd && h.asset_type !== 'Cash' && (
                            <button
                              type="button"
                              onClick={() => handleRemoveSingle(h.symbol)}
                              className="h-8 w-8 rounded-lg border border-rose-200 bg-rose-50 text-rose-600 hover:bg-rose-600 hover:text-white transition-all flex items-center justify-center shadow-sm"
                              title="ลบ Holding ออกจากพอร์ต"
                            >
                              <DeleteIcon className="h-3.5 w-3.5" />
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>

                    {expandedSymbol === h.symbol && (
                      <tr className="block wide:table-row bg-sky-50/70 border-b border-sky-200 animate-fade-in">
                        <td colSpan={columns} className="block wide:table-cell px-4 wide:px-6 py-5" aria-label="Journal Details">
                          {hasFacts(h) && (
                            <div className="mb-3 hidden wide:block roomy:hidden">
                              <HoldingFacts holding={h} />
                            </div>
                          )}
                          <div className="rounded-xl border border-sky-200 bg-white p-4 shadow-sm space-y-4 text-left">
                            <div className="flex flex-col sm:flex-row sm:items-center justify-between border-b border-sky-100 pb-3 gap-2">
                              <div className="flex items-center gap-2">
                                <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-flow-blue/10 text-flow-blue">
                                  <JournalIcon className="h-4 w-4" />
                                </span>
                                <h4 className="font-bold text-slate-900 text-sm">
                                  บันทึกของ {h.symbol} ({ownEntryCount})
                                </h4>
                              </div>
                              {onSuccessJournal && (
                                <button
                                  type="button"
                                  onClick={() => {
                                    setJournalModalSymbol(h.symbol)
                                    setJournalModalOpen(true)
                                  }}
                                  className="rounded-lg bg-flow-blue px-3 py-1.5 text-xs font-bold text-white shadow-sm hover:bg-sky-600 transition-colors shrink-0"
                                >
                                  + เขียนบันทึก
                                </button>
                              )}
                            </div>

                            <div className="max-h-60 overflow-y-auto pr-1">
                              <JournalEntryList
                                entries={symbolEntries}
                                emptyText={`ยังไม่มีบันทึกที่กล่าวถึง ${h.symbol}`}
                              />
                            </div>
                          </div>
                        </td>
                      </tr>
                    )}


                  </Fragment>
                )
              })}
              {emptied.length > 0 && (
                <tr className="block wide:table-row">
                  <td colSpan={columns} className="block wide:table-cell">
                    <button
                      type="button"
                      aria-expanded={showEmptied}
                      onClick={toggleEmptied}
                      className="min-h-11 w-full px-4 text-left text-xs font-semibold text-slate-600 hover:bg-sky-50"
                    >
                      {showEmptied ? '▾ ซ่อน' : '▸ ดู'}รายการที่ไม่มียอดคงเหลือ ({emptied.length})
                    </button>
                  </td>
                </tr>
              )}
              {sortedHoldings.length === 0 && (
                <tr className="block wide:table-row">
                  <td colSpan={columns} className="block wide:table-cell py-16 text-center">
                    {holdings.length === 0 ? (
                      <div className="mx-auto max-w-md flex flex-col items-center justify-center space-y-4 animate-fade-in">
                        <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-sky-50 border border-sky-100 text-flow-blue shadow-sm">
                          <TradeIcon className="h-8 w-8" />
                        </div>
                        <div className="space-y-1">
                          <h4 className="text-base font-extrabold text-slate-900">ยังไม่มีสินทรัพย์ในพอร์ตการลงทุน</h4>
                          <p className="text-xs text-slate-500 max-w-sm">
                            เริ่มต้นสร้างพอร์ตของคุณด้วยการบันทึกรายการเทรด ซื้อหุ้น หรือกองทุนแรกของคุณเข้าสู่ระบบ
                          </p>
                        </div>
                        {onOpenTradeModal && (
                          <button
                            type="button"
                            onClick={onOpenTradeModal}
                            className="inline-flex items-center gap-2 rounded-xl bg-flow-blue px-4 py-2.5 text-xs font-bold text-white shadow-md hover:bg-sky-600 transition-all hover:scale-105"
                          >
                            <TradeIcon className="h-4 w-4" />
                            <span>บันทึกเทรดแรกของคุณทันที</span>
                          </button>
                        )}
                      </div>
                    ) : (
                      <div className="mx-auto max-w-md flex flex-col items-center justify-center space-y-3 py-4 animate-fade-in">
                        <span className="text-3xl">🔍</span>
                        <div className="space-y-1">
                          <h4 className="text-sm font-bold text-slate-800">ไม่พบรายการ Holding ตามเงื่อนไขตัวกรอง</h4>
                          <p className="text-xs text-slate-500">
                            {selectedBucket ? 'ไม่มีสินทรัพย์ใน Bucket ที่เลือก' : 'ไม่มีหุ้นหรือสินทรัพย์ที่ตรงกับการค้นหาปัจจุบัน'}
                          </p>
                        </div>
                        {selectedBucket && (
                          <button
                            type="button"
                            onClick={onClearBucketFilter}
                            className="rounded-xl border border-sky-300 bg-sky-50 px-3 py-1.5 text-xs font-bold text-flow-blue shadow-sm hover:bg-sky-100 transition-colors"
                          >
                            🧹 ล้างตัวกรอง Bucket
                          </button>
                        )}
                      </div>
                    )}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {batchAssignModalOpen && onSuccess && (
        <BatchAssignBucketModal
          portfolioId={portfolioId}
          symbols={Array.from(selectedSymbols)}
          targets={targets}
          onClose={() => setBatchAssignModalOpen(false)}
          onSuccess={(state) => {
            setSelectedSymbols(new Set())
            onSuccess(state)
          }}
        />
      )}

      {editingHolding && onSuccess && (
        <HoldingCorrectionModal
          portfolioId={portfolioId}
          holding={editingHolding}
          targets={targets}
          onClose={() => setEditingHolding(null)}
          onSuccess={(state) => {
            onSuccess(state)
          }}
        />
      )}

      {allEntriesModalOpen && onSuccessJournal && (
        <Modal
          titleId="all-journal-entries-title"
          onClose={() => setAllEntriesModalOpen(false)}
          panelClassName="max-w-3xl rounded-2xl border border-sky-100 bg-white p-6 shadow-2xl space-y-4"
        >
          <div className="flex items-center justify-between border-b border-sky-100 pb-3">
            <h3 id="all-journal-entries-title" className="text-base font-bold text-slate-900 flex items-center gap-2">
              <span>📓 Trading Journal</span>
              <span className="rounded-full bg-sky-100 px-2.5 py-0.5 text-xs text-flow-blue">
                {journalRows.filter((e) => isOwnNote(e.content)).length} บันทึก
              </span>
            </h3>
            <button
              type="button"
              onClick={() => setAllEntriesModalOpen(false)}
              className="text-slate-500 hover:text-slate-600"
            >
              ✕
            </button>
          </div>

          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 bg-sky-50/50 p-3 rounded-xl border border-sky-100">
            <div className="relative flex-1">
              <input
                type="text"
                placeholder="ค้นหาในบันทึก เช่น AAPL"
                value={journalKeyword || ''}
                onChange={(e) => onChangeJournalKeyword?.(e.target.value)}
                className="w-full rounded-xl border border-sky-200 bg-white px-3.5 py-1.5 text-xs text-slate-800 focus:border-flow-blue focus:outline-none"
              />
              {journalKeyword && (
                <button
                  type="button"
                  onClick={() => onChangeJournalKeyword?.('')}
                  className="absolute right-3 top-2 text-xs text-slate-500 hover:text-slate-600"
                >
                  ✕
                </button>
              )}
            </div>
            <button
              type="button"
              onClick={() => {
                setJournalModalSymbol(undefined)
                setJournalModalOpen(true)
              }}
              className="rounded-xl bg-flow-blue px-3.5 py-1.5 text-xs font-bold text-white shadow-md hover:bg-sky-600 transition-colors shrink-0"
            >
              + เขียนบันทึก Journal ใหม่
            </button>
          </div>

          <div className="max-h-96 overflow-y-auto pr-1">
            <JournalEntryList
              entries={journalRows}
              emptyText={journalKeyword ? 'ไม่พบบันทึกที่ตรงกับคำค้นหา' : 'ยังไม่มีบันทึก'}
            />
          </div>

          <div className="flex justify-end pt-2 border-t border-sky-100">
            <button
              type="button"
              onClick={() => setAllEntriesModalOpen(false)}
              className="rounded-xl border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
            >
              ปิดหน้าต่าง
            </button>
          </div>
        </Modal>
      )}

      {journalModalOpen && onSuccessJournal && (
        <JournalModal
          portfolioId={portfolioId}
          initialSymbol={journalModalSymbol}
          onClose={() => {
            setJournalModalOpen(false)
            setJournalModalSymbol(undefined)
          }}
          onSuccess={onSuccessJournal}
        />
      )}

      {/* Slide-Over Side Drawer for Fund Look-Through (Bloomberg / Notion Style) */}
      <FundLookThroughDrawer
        isOpen={Boolean(drawerFundSymbol)}
        onClose={() => setDrawerFundSymbol(null)}
        selectedFundSymbol={drawerFundSymbol}
        onSelectFund={(sym) => openLookThroughDrawer(sym)}
        availableFunds={fundHoldings}
        constituentsData={drawerFundSymbol ? fundConstituentsCache[drawerFundSymbol] : null}
        loading={drawerFundSymbol ? Boolean(fundLoadingMap[drawerFundSymbol]) : false}
        directHoldingsSymbols={directHoldingsSymbols}
        watchlistedSymbols={watchlistedSymbols}
        onQuickAddToWatchlist={(draft) => setWatchlistDraft(draft)}
        portfolioId={portfolioId}
        isPvdFund={drawerFundSymbol ? isPvdFundSymbol(drawerFundSymbol) : false}
        currentProxySymbol={
          drawerFundSymbol
            ? pvdMenu?.funds?.find(
                (f) => f.fund_code.trim().toUpperCase() === drawerFundSymbol.trim().toUpperCase(),
              )?.proxy_symbol ?? null
            : null
        }
        onSaveProxyMapping={handleSaveProxyMapping}
        savingProxy={savingProxyMapping}
      />

      {/* Quick Add Watchlist Modal from Look-Through Constituent */}
      {watchlistDraft && (
        <WatchlistModal
          portfolioId={portfolioId}
          initialDraft={watchlistDraft}
          onClose={() => setWatchlistDraft(null)}
          onSuccess={() => {
            setWatchlistDraft(null)
            onWatchlistChanged?.()
          }}
        />
      )}

      {reviewHolding && (
        <PositionReviewModal
          isOpen={true}
          onClose={() => setReviewHolding(null)}
          ticker={reviewHolding.symbol}
          market={holdingMarket(reviewHolding)}
          portfolioId={portfolioId}
        />
      )}
    </div>
  )
}
