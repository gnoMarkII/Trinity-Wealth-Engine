import { useState, useMemo, useEffect } from 'react'
import type { ActualHoldingDTO, ActualPortfolioStateDTO, DividendRoundDTO, IncomeRecordDTO, SyncDividendsResponseDTO } from '../../api/types'
import { api } from '../../api/client'
import { assetTypeLabel, isEstimate } from '../../lib/coop'
import { dividendPayers, hasDividendFeed } from '../../lib/dividendPayers'
import { westernDay } from '../../lib/dateFormat'
import { daysUntil, isDue } from '../../lib/dividendRounds'
import { holdingCurrency } from '../../lib/holdingCurrency'
import { formatTHB } from '../../utils/formatters'
import { CalendarIcon, CloseIcon } from '../ui/AppIcons'
import { InPlaceDialog } from '../ui/Modal'
import { IncomeIcon } from './icons/PortfolioIcons'
import CoopDividendRates from './CoopDividendRates'
import DividendsToConfirm from './DividendsToConfirm'
import IncomeModal from './Modals/IncomeModal'

interface Props {
  state: ActualPortfolioStateDTO | null
  selectedPortfolioId: string
  onSuccess: (state: ActualPortfolioStateDTO) => void
  onOpenIncomeModal?: () => void
}

function receivedTotal(rounds: DividendRoundDTO[], field: 'net_thb' | 'net_native'): number {
  return rounds.filter((r) => r.status === 'received').reduce((sum, r) => sum + (r[field] || 0), 0)
}

function getDaysUntil(dateStr: string | null | undefined): { text: string; isPast: boolean; isToday: boolean } {
  if (!dateStr) return { text: '—', isPast: false, isToday: false }
  try {
    const diffDays = daysUntil(dateStr)
    if (diffDays === 0) return { text: 'วันนี้ 🔔', isPast: false, isToday: true }
    if (diffDays > 0) return { text: `อีก ${diffDays} วัน`, isPast: false, isToday: false }
    return { text: `ผ่านมาแล้ว ${Math.abs(diffDays)} วัน`, isPast: true, isToday: false }
  } catch {
    return { text: dateStr, isPast: false, isToday: false }
  }
}

export default function PortfolioIncomesTab({
  state,
  selectedPortfolioId,
  onSuccess,
  onOpenIncomeModal,
}: Props) {
  const [activeSubTab, setActiveSubTab] = useState<'received' | 'upcoming'>('received')
  const [syncing, setSyncing] = useState(false)
  const [syncError, setSyncError] = useState<string | null>(null)
  const [syncResult, setSyncResult] = useState<SyncDividendsResponseDTO | null>(null)
  const [searchQuery, setSearchQuery] = useState('')
  const [sourceFilter, setSourceFilter] = useState<'ALL' | 'synced' | 'manual' | 'none'>('ALL')
  const [selectedSymbolRounds, setSelectedSymbolRounds] = useState<{
    symbol: string
    rounds: DividendRoundDTO[]
  } | null>(null)

  const stockHoldings = useMemo(
    () => (state?.holdings || []).filter((h) => h.asset_type !== 'Cash'),
    [state?.holdings]
  )

  // Funds have no dividend feed; whether one pays at all comes from its own fact sheet
  const [nonPayingFunds, setNonPayingFunds] = useState<Set<string>>(new Set())
  const fundSymbols = stockHoldings.filter((h) => h.asset_type === 'Fund').map((h) => h.symbol).join('|')
  useEffect(() => {
    let alive = true
    for (const symbol of fundSymbols ? fundSymbols.split('|') : []) {
      api.getFundPerformance(symbol)
        .then((fund) => {
          if (alive && fund.dividend_policy === 'NON_PAYING') setNonPayingFunds((prev) => new Set(prev).add(symbol))
        })
        .catch(() => {}) // stays "record it yourself"
    }
    return () => { alive = false }
  }, [fundSymbols])

  const totalAccDividend = state?.summary.total_accumulated_dividend ?? 0

  // Dividends of shares since sold: no holding to list them under, but part of the totals.
  const soldDividends = useMemo(() => {
    const bySymbol = new Map<string, DividendRoundDTO[]>()
    for (const r of state?.closed_dividend_rounds || []) bySymbol.set(r.symbol, [...(bySymbol.get(r.symbol) || []), r])
    return [...bySymbol]
      .map(([symbol, rounds]) => ({ symbol, rounds, thb: receivedTotal(rounds, 'net_thb') }))
      .sort((a, b) => b.thb - a.thb)
  }, [state?.closed_dividend_rounds])
  const soldTotalThb = soldDividends.reduce((sum, s) => sum + s.thb, 0)

  const incomeRecords = useMemo(
    () => [...(state?.income_records || [])].sort((a, b) => b.date.localeCompare(a.date)),
    [state?.income_records]
  )
  const [deletingIncomeId, setDeletingIncomeId] = useState<string | null>(null)
  const [incomeError, setIncomeError] = useState<string | null>(null)
  const [editingIncome, setEditingIncome] = useState<IncomeRecordDTO | null>(null)

  const handleDeleteIncome = async (rec: IncomeRecordDTO) => {
    const effect = rec.cash_amount == null
      ? 'ระบบจะหักเงินสดคืนและปรับยอดรายได้/ปันผลสะสมให้'
      : `ปันผลรอบนี้จะกลับไปรอยืนยัน ${rec.cash_amount > 0 ? 'และหักเงินสดที่เพิ่มไว้คืน' : 'เงินสดไม่เปลี่ยน'}`
    if (!window.confirm(`ลบรายการรายได้ ${westernDay(rec.date)} ${formatTHB(rec.amount_thb)} หรือไม่?\n${effect}`)) return
    const incomeId = rec.income_id
    setDeletingIncomeId(incomeId)
    setIncomeError(null)
    try {
      onSuccess(await api.deleteIncome(incomeId, selectedPortfolioId))
    } catch (err: any) {
      setIncomeError(err?.message || 'ลบรายการรายได้ไม่สำเร็จ')
    } finally {
      setDeletingIncomeId(null)
    }
  }

  const handleSyncDividends = async () => {
    setSyncing(true)
    setSyncError(null)
    try {
      const res = await api.syncDividends(selectedPortfolioId)
      setSyncResult(res)
      // Reload updated portfolio state
      const freshState = await api.getActualPortfolioState(false, false, selectedPortfolioId)
      onSuccess(freshState)
    } catch (err: any) {
      setSyncError(err?.message || 'เกิดข้อผิดพลาดในการซิงค์ข้อมูลเงินปันผล')
    } finally {
      setSyncing(false)
    }
  }

  // Aggregate all upcoming rounds across holdings
  const allUpcomingRounds = useMemo(() => {
    const list: Array<DividendRoundDTO & { company_name?: string | null }> = []
    for (const h of stockHoldings) {
      const rounds = h.dividend_rounds?.length ? h.dividend_rounds : syncResult?.details?.[h.symbol] || []
      for (const r of rounds) {
        if (r.status === 'upcoming') {
          list.push({ ...r, company_name: h.company_name })
        }
      }
    }
    list.push(...(state?.closed_dividend_rounds || []).filter((r) => r.status === 'upcoming'))
    // Sort chronological: upcoming earliest date first
    list.sort((a, b) => {
      const dateA = a.pay_date || a.ex_date
      const dateB = b.pay_date || b.ex_date
      return dateA.localeCompare(dateB)
    })
    return list
  }, [stockHoldings, syncResult, state?.closed_dividend_rounds])

  const dueRounds = allUpcomingRounds.filter(isDue)
  const nextRound = allUpcomingRounds.find((r) => !isDue(r))

  const totalUpcomingThb = useMemo(() => {
    return allUpcomingRounds.reduce((acc, r) => acc + (r.net_thb || 0), 0)
  }, [allUpcomingRounds])

  const totalUpcomingUsd = useMemo(() => {
    return allUpcomingRounds
      .filter((r) => r.currency === 'USD')
      .reduce((acc, r) => acc + (r.net_native || 0), 0)
  }, [allUpcomingRounds])

  // Filtered holdings list for Received tab
  const filteredHoldings = useMemo(() => {
    return stockHoldings
      .filter((h) => {
        if (!searchQuery.trim()) return true
        const q = searchQuery.trim().toUpperCase()
        return (
          h.symbol.toUpperCase().includes(q) ||
          (h.company_name && h.company_name.toUpperCase().includes(q))
        )
      })
      .filter((h) => {
        if (sourceFilter === 'ALL') return true
        if (sourceFilter === 'synced') return h.dividend_source === 'synced'
        if (sourceFilter === 'manual') return h.dividend_source === 'manual'
        if (sourceFilter === 'none') return hasDividendFeed(h) && !h.dividend_source
        return true
      })
      .sort((a, b) => (b.accumulated_dividend_thb ?? 0) - (a.accumulated_dividend_thb ?? 0))
  }, [stockHoldings, searchQuery, sourceFilter])

  // Assets known to pay nothing are folded away; a search still finds them
  const paysNothing = (h: ActualHoldingDTO) =>
    !h.accumulated_dividend_thb && !h.dividend_rounds?.length && (
      h.asset_type === 'Gold' || nonPayingFunds.has(h.symbol) || (h.dividend_source === 'synced' && !h.dividend_per_share)
    )
  const [showNonPayers, setShowNonPayers] = useState(false)
  const nonPayers = searchQuery.trim() ? [] : filteredHoldings.filter(paysNothing)
  const listedHoldings = [
    ...filteredHoldings.filter((h) => !nonPayers.includes(h)),
    ...(showNonPayers ? nonPayers : []),
  ]

  // Filtered upcoming rounds for Upcoming tab
  const filteredUpcomingRounds = useMemo(() => {
    if (!searchQuery.trim()) return allUpcomingRounds
    const q = searchQuery.trim().toUpperCase()
    return allUpcomingRounds.filter(
      (r) =>
        r.symbol.toUpperCase().includes(q) ||
        (r.company_name && r.company_name.toUpperCase().includes(q))
    )
  }, [allUpcomingRounds, searchQuery])

  // Count stats
  const feedCount = stockHoldings.filter(hasDividendFeed).length
  const syncedCount = stockHoldings.filter((h) => h.dividend_source === 'synced').length
  const manualCount = stockHoldings.filter((h) => h.dividend_source === 'manual').length
  const unsyncedCount = stockHoldings.filter((h) => hasDividendFeed(h) && !h.dividend_source).length

  // Calculate total USD received dividend across holdings
  const totalUsdReceived = useMemo(() => {
    const held = stockHoldings
      .filter((h) => holdingCurrency(h) === 'USD')
      .reduce((acc, h) => acc + (h.accumulated_dividend_native || 0), 0)
    const sold = (state?.closed_dividend_rounds || []).filter((r) => r.currency === 'USD')
    return held + receivedTotal(sold, 'net_native')
  }, [stockHoldings, state?.closed_dividend_rounds])

  return (
    <div className="space-y-6">
      {/* Top Banner / Sync Controls */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 rounded-2xl border border-sky-200 bg-gradient-to-r from-sky-50 via-white to-cyan-50/60 p-5 sm:p-6 shadow-sm">
        <div className="flex items-center gap-3.5">
          <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-flow-blue/10 border border-flow-blue/20 text-flow-blue shadow-inner">
            <IncomeIcon className="h-6 w-6" />
          </div>
          <div>
            <h2 className="text-base sm:text-lg font-bold text-slate-900 tracking-tight flex items-center gap-2">
              ประวัติเงินปันผลและรายรับ (Dividends & Passive Income)
            </h2>
            <p className="text-xs text-slate-500">
              แยกส่วนได้รับแล้วสะสม และรอรับเงินปันผล พร้อมคำนวณสกุลเงินดั้งเดิมอัตโนมัติ
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {onOpenIncomeModal && (
            <button
              type="button"
              onClick={onOpenIncomeModal}
              className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-sky-200 bg-white hover:bg-sky-50 px-3.5 py-2 text-xs font-semibold text-sky-800 shadow-sm transition-all cursor-pointer"
            >
              <span>✏️</span> บันทึกปันผลเอง
            </button>
          )}

          <button
            type="button"
            onClick={handleSyncDividends}
            disabled={syncing}
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-flow-blue hover:bg-sky-600 px-4 py-2 text-xs font-bold text-white shadow-sm hover:shadow transition-all active:scale-[0.98] disabled:opacity-50 cursor-pointer"
          >
            <span className={syncing ? 'animate-spin' : ''}>🔄</span>
            <span>{syncing ? 'กำลังซิงค์ประวัติปันผล...' : 'ซิงค์เงินปันผลอัตโนมัติ'}</span>
          </button>
        </div>
      </div>

      {/* Sync Error Alert */}
      {syncError && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-900 flex items-center justify-between shadow-sm animate-fade-in">
          <div className="flex items-center gap-2">
            <span>🚨</span>
            <span className="font-medium">{syncError}</span>
          </div>
          <button
            type="button"
            onClick={() => setSyncError(null)}
            className="text-rose-500 hover:text-rose-700 font-bold cursor-pointer"
          >
            ✕
          </button>
        </div>
      )}

      {/* Sync Result Banner */}
      {syncResult && (
        <div className="rounded-xl border border-emerald-200 bg-emerald-50/90 p-4 space-y-2 text-xs shadow-sm animate-fade-in">
          <div className="flex items-center justify-between text-emerald-900 font-semibold">
            <div className="flex items-center gap-2">
              <span className="text-base">✅</span>
              <span>
                ซิงค์สำเร็จ {syncResult.synced_symbols} สินทรัพย์ รวม {syncResult.total_rounds} รอบการจ่าย
                — ได้รับแล้ว {formatTHB(syncResult.total_dividend_thb)}
                {syncResult.total_upcoming_thb ? ` • รอจ่าย ${formatTHB(syncResult.total_upcoming_thb)}` : ''}
              </span>
            </div>
            <button
              type="button"
              onClick={() => setSyncResult(null)}
              className="text-emerald-700 hover:text-emerald-900 font-bold cursor-pointer"
            >
              ✕
            </button>
          </div>

          {syncResult.skipped_manual.length > 0 && (
            <div className="flex items-center gap-2 text-amber-900 bg-amber-50 border border-amber-200 rounded-lg px-3 py-1.5">
              <span>⚠️</span>
              <span>
                ข้าม {syncResult.skipped_manual.join(', ')} เนื่องจากเคยถูกแก้ไขแบบกำหนดเอง (Manual Protection)
              </span>
            </div>
          )}
          {(syncResult.fetch_failed?.length ?? 0) > 0 && (
            <div className="flex items-center gap-2 text-amber-900 bg-amber-50 border border-amber-200 rounded-lg px-3 py-1.5">
              <span>⚠️</span>
              <span>ดึงข้อมูล {syncResult.fetch_failed?.join(', ')} ไม่ได้ จึงคงยอดปันผลเดิมไว้</span>
            </div>
          )}
        </div>
      )}

      <DividendsToConfirm rounds={dueRounds} portfolioId={selectedPortfolioId} onSuccess={onSuccess} />
      <CoopDividendRates holdings={stockHoldings} portfolioId={selectedPortfolioId} onSuccess={onSuccess} />

      {/* SUB-TABS SWITCHER */}
      <div className="flex flex-wrap items-center gap-2 sm:gap-3 border-b border-sky-100 pb-2">
        <button
          type="button"
          onClick={() => setActiveSubTab('received')}
          className={`flex items-center gap-2.5 rounded-xl px-3.5 sm:px-5 py-3 text-sm sm:text-base font-bold whitespace-nowrap transition-all cursor-pointer shadow-sm ${
            activeSubTab === 'received'
              ? 'bg-flow-blue text-white shadow-md'
              : 'border border-sky-200 bg-white text-slate-600 hover:bg-sky-50'
          }`}
        >
          <span>💰</span>
          <span>ได้รับแล้ว (Received)</span>
        </button>

        <button
          type="button"
          onClick={() => setActiveSubTab('upcoming')}
          className={`flex items-center gap-2.5 rounded-xl px-3.5 sm:px-5 py-3 text-sm sm:text-base font-bold whitespace-nowrap transition-all cursor-pointer shadow-sm ${
            activeSubTab === 'upcoming'
              ? 'bg-flow-blue text-white shadow-md'
              : 'border border-sky-200 bg-white text-slate-600 hover:bg-sky-50'
          }`}
        >
          <span>🕒</span>
          <span>รอรับเงิน (Upcoming)</span>
          <span
            className={`rounded-full px-2.5 py-0.5 text-xs font-mono font-bold ${
              activeSubTab === 'upcoming' ? 'bg-white/20 text-white' : 'bg-amber-100 text-amber-900'
            }`}
          >
            {allUpcomingRounds.length} รอบ ({formatTHB(totalUpcomingThb)})
          </span>
        </button>
      </div>

      {/* SUBTAB 1: RECEIVED DIVIDENDS */}
      {activeSubTab === 'received' && (
        <div className="space-y-6 animate-fade-in">
          {/* KPI Summary Cards */}
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
            {/* Card 1: Total Received */}
            <div className="flex flex-col justify-between rounded-2xl border border-sky-100 bg-gradient-to-br from-panel via-panel to-sky-50/40 p-5 sm:p-6 shadow-sm transition-all hover:shadow-md relative overflow-hidden">
              <div className="flex items-center justify-between text-xs sm:text-sm font-bold uppercase tracking-wider text-slate-500">
                <span>เงินปันผลสะสมทั้งหมด (Total Accumulated)</span>
              </div>
              <div className="mt-2.5 text-2xl sm:text-3xl lg:text-4xl font-extrabold font-mono text-emerald-600 flex flex-wrap items-baseline gap-x-2">
                <span>{formatTHB(totalAccDividend)}</span>
                {totalUsdReceived > 0 && (
                  <span className="text-sm font-bold text-slate-500 font-sans">
                    (${totalUsdReceived.toFixed(2)} USD)
                  </span>
                )}
              </div>
              <div className="mt-1.5 text-xs text-slate-500 font-medium">
                คำนวณสุทธิหลังหักภาษี ณ ที่จ่าย (WHT 10% / 15%)
              </div>
            </div>

            {/* Card 2: Sync Status */}
            <div className="flex flex-col justify-between rounded-2xl border border-sky-100 bg-gradient-to-br from-panel via-panel to-sky-50/40 p-5 sm:p-6 shadow-sm transition-all hover:shadow-md relative overflow-hidden">
              <div className="flex items-center justify-between text-xs sm:text-sm font-bold uppercase tracking-wider text-slate-500">
                <span>สถานะการเชื่อมต่อ (Sync Status)</span>
              </div>
              <div className="mt-2.5 flex items-baseline gap-2">
                <span className="text-2xl sm:text-3xl lg:text-4xl font-extrabold font-mono text-slate-900">{syncedCount}</span>
                <span className="text-sm font-semibold text-slate-500">/ {feedCount} หุ้น</span>
              </div>
              <div className="mt-1.5 flex flex-wrap items-center gap-2 text-xs font-medium">
                <span className="text-emerald-700 font-bold bg-emerald-50 px-2 py-0.5 rounded-md border border-emerald-200">🤖 {syncedCount} Synced</span>
                <span className="text-slate-500">•</span>
                <span className="text-amber-700 font-bold bg-amber-50 px-2 py-0.5 rounded-md border border-amber-200">✏️ {manualCount} Manual</span>
                {unsyncedCount > 0 && (
                  <>
                    <span className="text-slate-500">•</span>
                    <span className="text-slate-500">{unsyncedCount} ยังไม่ซิงค์</span>
                  </>
                )}
              </div>
            </div>

          </div>

          {/* Table Filter Bar */}
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pt-2">
            <div className="flex items-center gap-2">
              <div className="relative">
                <input
                  type="text"
                  placeholder="🔍 ค้นหาสัญลักษณ์หุ้น..."
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  className="w-64 rounded-xl border border-sky-200 bg-white px-3.5 py-2 text-xs text-slate-900 placeholder-slate-400 focus:border-flow-blue focus:outline-none focus:ring-1 focus:ring-flow-blue shadow-sm"
                />
              </div>
              {searchQuery && (
                <button
                  type="button"
                  onClick={() => setSearchQuery('')}
                  className="rounded-lg border border-sky-200 bg-white px-2.5 py-1.5 text-xs text-slate-500 hover:text-slate-900 shadow-sm cursor-pointer"
                >
                  ล้าง
                </button>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              {(['ALL', 'synced', 'manual', 'none'] as const).map((filterKey) => {
                const labels: Record<string, string> = {
                  ALL: 'ทั้งหมด',
                  synced: '🤖 Synced',
                  manual: '✏️ Manual',
                  none: 'ยังไม่ซิงค์',
                }
                const isActive = sourceFilter === filterKey
                return (
                  <button
                    key={filterKey}
                    type="button"
                    onClick={() => setSourceFilter(filterKey)}
                    className={`rounded-xl px-3 py-1.5 text-xs font-semibold transition-all cursor-pointer shadow-sm ${
                      isActive
                        ? 'bg-flow-blue text-white shadow-md'
                        : 'border border-sky-200 bg-white text-slate-600 hover:bg-sky-50'
                    }`}
                  >
                    {labels[filterKey]}
                  </button>
                )
              })}
            </div>
          </div>

          {/* Holdings Received Dividend Table */}
          <div className="rounded-2xl border border-sky-100 bg-panel shadow-sm overflow-hidden">
            <div className="overflow-x-auto custom-scrollbar [container-type:inline-size]">
              {/* On a phone each asset is laid out as a card */}
              <table className="block wide:table w-full text-left text-sm">
                <thead className="hidden wide:table-header-group border-b border-sky-100 bg-sky-50/80 text-xs font-bold uppercase tracking-wider text-slate-700 whitespace-nowrap">
                  <tr>
                    <th className="px-4 py-3.5 whitespace-nowrap">สัญลักษณ์</th>
                    <th className="px-3 py-3.5 whitespace-nowrap">ประเภท</th>
                    <th className="px-3 py-3.5 text-right whitespace-nowrap">จำนวนหน่วย</th>
                    <th className="px-3 py-3.5 text-right whitespace-nowrap">ปันผลต่อหุ้น</th>
                    <th className="px-3 py-3.5 text-right whitespace-nowrap">Yield</th>
                    <th className="px-3 py-3.5 text-right font-bold text-emerald-700 whitespace-nowrap">ได้รับสุทธิ</th>
                    <th className="px-3 py-3.5 text-center whitespace-nowrap">ที่มา</th>
                    <th className="px-4 py-3.5 text-center whitespace-nowrap">รายละเอียด</th>
                  </tr>
                </thead>
                <tbody className="block wide:table-row-group divide-y divide-sky-100/60 font-sans">
                  {filteredHoldings.length === 0 ? (
                    <tr className="block wide:table-row">
                      <td colSpan={8} className="block wide:table-cell py-12 text-center text-slate-500 font-medium">
                        ไม่พบข้อมูลสินทรัพย์ตามเงื่อนไขที่ค้นหา
                      </td>
                    </tr>
                  ) : (
                    listedHoldings.map((h, idx) => {
                      const symbolRounds = h.dividend_rounds?.length ? h.dividend_rounds : syncResult?.details?.[h.symbol] || []
                      const hasRounds = symbolRounds.length > 0
                      const isUSD = holdingCurrency(h) === 'USD'

                      return (
                        <tr key={`${h.symbol}-${idx}`} className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 gap-y-1.5 px-4 py-3.5 wide:table-row hover:bg-sky-50/50 transition-colors">
                          <td className="col-start-1 row-start-1 min-w-0 wide:px-4 wide:py-3.5 font-sans">
                            <div className="font-extrabold text-slate-900 flex snug:flex-col snug:items-start items-center gap-x-2 text-base font-mono">
                              <span>{h.symbol}</span>
                              {h.company_name && (
                                <span className="text-xs text-slate-500 font-sans font-medium truncate max-w-[160px]">
                                  {h.company_name}
                                </span>
                              )}
                            </div>
                          </td>

                          <td className="hidden wide:table-cell px-3 py-3.5 font-sans">
                            <span className="rounded-md bg-sky-50 border border-sky-100 px-2 py-0.5 text-xs font-bold text-sky-800">
                              {assetTypeLabel(h.asset_type)}
                            </span>
                          </td>

                          <td className="col-start-1 row-start-2 wide:px-3 wide:py-3.5 wide:text-right font-mono font-semibold text-slate-900 text-sm sm:text-base">
                            {h.units.toLocaleString('en-US', { minimumFractionDigits: 2 })}
                            <span className="wide:hidden font-sans text-xs text-slate-500"> หน่วย</span>
                          </td>

                          <td className={`${h.dividend_per_share == null ? 'hidden wide:table-cell' : ''} col-start-1 row-start-3 wide:px-3 wide:py-3.5 wide:text-right font-mono font-semibold text-slate-800 text-sm sm:text-base`}>
                            <span className="wide:hidden font-sans text-xs text-slate-500">ต่อหุ้น </span>
                            {h.dividend_per_share !== null && h.dividend_per_share !== undefined
                              ? isUSD
                                ? `$${h.dividend_per_share.toFixed(2)}`
                                : `฿${h.dividend_per_share.toFixed(2)}`
                              : '-'}
                          </td>

                          <td className={`${h.dividend_yield == null ? 'hidden wide:table-cell' : ''} col-start-1 row-start-4 wide:px-3 wide:py-3.5 wide:text-right font-mono font-semibold text-slate-800 text-sm sm:text-base`}>
                            <span className="wide:hidden font-sans text-xs text-slate-500">Yield </span>
                            {h.dividend_yield !== null && h.dividend_yield !== undefined
                              ? `${h.dividend_yield.toFixed(2)}%`
                              : '-'}
                          </td>

                          <td className="col-start-2 row-start-1 wide:px-3 wide:py-3.5 text-right font-mono">
                            {isUSD ? (
                              <div className="flex flex-col items-end">
                                <span className="font-extrabold text-emerald-600 text-sm sm:text-base">
                                  ${(h.accumulated_dividend_native ?? 0).toFixed(2)}
                                </span>
                                <span className="text-xs text-slate-500 font-sans font-medium">
                                  ({formatTHB(h.accumulated_dividend_thb ?? 0)})
                                </span>
                              </div>
                            ) : (
                              <span className="font-extrabold text-emerald-600 text-sm sm:text-base">
                                {formatTHB(h.accumulated_dividend_thb ?? 0)}
                              </span>
                            )}
                          </td>

                          <td className="col-start-2 row-start-2 justify-self-end wide:px-3 wide:py-3.5 text-center font-sans">
                            {h.dividend_source === 'synced' ? (
                              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 border border-emerald-200 px-2.5 py-1 text-xs font-bold text-emerald-700">
                                <span>🤖</span> Synced
                              </span>
                            ) : h.dividend_source === 'manual' ? (
                              <span
                                title="สินทรัพย์นี้ถูกแก้ไขแบบ Manual — ระบบจะไม่ทับค่าอัตโนมัติ"
                                className="inline-flex items-center gap-1 rounded-full bg-amber-50 border border-amber-200 px-2.5 py-1 text-xs font-bold text-amber-700"
                              >
                                <span>✏️</span> Manual
                              </span>
                            ) : (
                              <span
                                title={hasDividendFeed(h) ? undefined : 'ไม่มีแหล่งข้อมูลปันผลให้ซิงค์ ถ้าได้รับเงินให้กด "บันทึกปันผลเอง"'}
                                className="inline-flex items-center whitespace-nowrap rounded-full bg-slate-100 border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-500"
                              >
                                {hasDividendFeed(h)
                                  ? 'ยังไม่ซิงค์'
                                  : h.asset_type === 'Gold' || nonPayingFunds.has(h.symbol)
                                  ? 'ไม่จ่ายปันผล'
                                  : 'บันทึกเอง'}
                              </span>
                            )}
                          </td>

                          <td className={`${hasRounds ? '' : 'hidden wide:table-cell'} col-start-2 row-start-3 row-span-2 wide:px-4 wide:py-3.5 text-center font-sans`}>
                            {hasRounds ? (
                              <button
                                type="button"
                                onClick={() =>
                                  setSelectedSymbolRounds({
                                    symbol: h.symbol,
                                    rounds: symbolRounds,
                                  })
                                }
                                className="rounded-xl border border-sky-200 bg-white hover:bg-sky-50 px-3 py-1.5 text-xs sm:text-sm font-bold text-sky-800 shadow-sm transition-all cursor-pointer hover:scale-105"
                              >
                                🔍 ดู {symbolRounds.length} รอบ
                              </button>
                            ) : (
                              <span className="text-xs text-slate-500 font-medium">—</span>
                            )}
                          </td>
                        </tr>
                      )
                    })
                  )}
                  {nonPayers.length > 0 && (
                    <tr className="block wide:table-row">
                      <td colSpan={8} className="block wide:table-cell">
                        <button
                          type="button"
                          aria-expanded={showNonPayers}
                          onClick={() => setShowNonPayers(!showNonPayers)}
                          className="min-h-11 w-full px-4 text-left text-xs font-semibold text-slate-600 hover:bg-sky-50"
                        >
                          {showNonPayers ? '▾ ซ่อน' : '▸ ดู'}สินทรัพย์ที่ไม่จ่ายปันผล ({nonPayers.length})
                        </button>
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* Dividends of shares since sold */}
      {activeSubTab === 'received' && soldDividends.length > 0 && (
        <div className="rounded-2xl border border-slate-200 bg-white px-4 py-3 shadow-sm">
          <h3 className="text-sm font-bold text-slate-900">
            หุ้นที่ขายไปแล้ว <span className="font-mono text-emerald-600">{formatTHB(soldTotalThb)}</span>
          </h3>
          <p className="text-xs text-slate-500">ปันผลที่ได้รับตอนยังถืออยู่ รวมอยู่ในยอดสะสมด้านบนแล้ว</p>
          <div className="mt-2.5 flex flex-wrap gap-2">
            {soldDividends.map((s) => (
              <button
                key={s.symbol}
                type="button"
                onClick={() => setSelectedSymbolRounds({ symbol: s.symbol, rounds: s.rounds })}
                className="rounded-lg border border-sky-200 px-2.5 py-1 text-xs text-slate-700 hover:bg-sky-50 cursor-pointer"
              >
                <span className="font-mono font-bold text-slate-900">{s.symbol}</span> {formatTHB(s.thb)} · {s.rounds.length} รอบ
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Recorded income entries (deletable) */}
      {activeSubTab === 'received' && incomeRecords.length > 0 && (
        <div className="rounded-2xl border border-slate-200 bg-white shadow-sm overflow-hidden">
          <div className="px-4 py-3 border-b border-slate-100">
            <h3 className="text-sm font-bold text-slate-900">รายได้ที่บันทึกแล้ว ({incomeRecords.length} รายการ)</h3>
            <p className="text-xs text-slate-500">แก้ไขหรือลบรายการที่บันทึกผิดได้ — ระบบปรับเงินสดตามส่วนต่างและคำนวณยอดใหม่</p>
          </div>
          {incomeError && (
            <div role="alert" className="mx-4 mt-3 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-900">
              {incomeError}
            </div>
          )}
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="bg-slate-50 text-xs font-bold text-slate-600">
                <tr>
                  <th className="px-4 py-2.5">วันที่</th>
                  <th className="px-3 py-2.5">ประเภท</th>
                  <th className="px-3 py-2.5">หุ้น</th>
                  <th className="px-3 py-2.5 text-right">ยอด (THB)</th>
                  <th className="px-3 py-2.5">หมายเหตุ</th>
                  <th className="px-3 py-2.5"><span className="sr-only">จัดการ</span></th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {incomeRecords.map((rec) => (
                  <tr key={rec.income_id}>
                    <td className="px-4 py-2.5 font-mono text-slate-800">{westernDay(rec.date)}</td>
                    <td className="px-3 py-2.5 text-slate-700">{rec.income_type}</td>
                    <td className="px-3 py-2.5 font-mono font-semibold text-slate-900">{rec.source_symbol || '-'}</td>
                    <td className="px-3 py-2.5 text-right font-mono font-bold text-emerald-600">{formatTHB(rec.amount_thb)}</td>
                    <td className="px-3 py-2.5 text-xs text-slate-500">{rec.notes || ''}</td>
                    <td className="px-3 py-2.5 text-right whitespace-nowrap">
                      {rec.cash_amount == null && <button
                        type="button"
                        onClick={() => setEditingIncome(rec)}
                        disabled={deletingIncomeId !== null}
                        aria-label={`แก้ไขรายได้ ${westernDay(rec.date)} ${rec.source_symbol || rec.income_type}`}
                        className="mr-1.5 rounded-lg border border-sky-200 px-2.5 py-1 text-xs font-semibold text-sky-800 hover:bg-sky-50 disabled:opacity-50 cursor-pointer"
                      >
                        แก้ไข
                      </button>}
                      <button
                        type="button"
                        onClick={() => handleDeleteIncome(rec)}
                        disabled={deletingIncomeId !== null}
                        aria-label={`ลบรายได้ ${westernDay(rec.date)} ${rec.source_symbol || rec.income_type}`}
                        className="rounded-lg border border-rose-200 px-2.5 py-1 text-xs font-semibold text-rose-700 hover:bg-rose-50 disabled:opacity-50 cursor-pointer"
                      >
                        {deletingIncomeId === rec.income_id ? 'กำลังลบ...' : 'ลบ'}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {editingIncome && (
        <IncomeModal
          holdingsSymbols={dividendPayers(stockHoldings)}
          selectedPortfolioId={selectedPortfolioId}
          editRecord={editingIncome}
          onClose={() => setEditingIncome(null)}
          onSuccess={onSuccess}
        />
      )}

      {/* SUBTAB 2: UPCOMING DIVIDENDS */}
      {activeSubTab === 'upcoming' && (
        <div className="space-y-6 animate-fade-in">
          {/* Upcoming KPI Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            {/* Card 1: Total Upcoming */}
            <div className="flex flex-col justify-between rounded-2xl border border-amber-100 bg-gradient-to-br from-panel via-panel to-amber-50/40 p-5 sm:p-6 shadow-sm transition-all hover:shadow-md relative overflow-hidden">
              <div className="flex items-center justify-between text-xs sm:text-sm font-bold uppercase tracking-wider text-slate-500">
                <span>เงินปันผลที่รอรับทั้งหมด (Total Upcoming)</span>
                <span className="rounded-full bg-amber-50 border border-amber-200 px-2.5 py-0.5 text-xs font-bold text-amber-800">PENDING PAY</span>
              </div>
              <div className="mt-2.5 text-2xl sm:text-3xl lg:text-4xl font-extrabold font-mono text-amber-600 flex items-baseline gap-2">
                <span>{formatTHB(totalUpcomingThb)}</span>
                {totalUpcomingUsd > 0 && (
                  <span className="text-sm font-bold text-slate-500 font-sans">
                    (${totalUpcomingUsd.toFixed(2)} USD)
                  </span>
                )}
              </div>
              <div className="mt-1.5 text-xs text-slate-500 font-medium">
                เมื่อถึงวันจ่าย กด "เงินเข้าแล้ว" เพื่อเพิ่มเงินสดในพอร์ต
              </div>
            </div>

            {/* Card 2: Upcoming Rounds Count */}
            <div className="flex flex-col justify-between rounded-2xl border border-sky-100 bg-gradient-to-br from-panel via-panel to-sky-50/40 p-5 sm:p-6 shadow-sm transition-all hover:shadow-md relative overflow-hidden">
              <div className="flex items-center justify-between text-xs sm:text-sm font-bold uppercase tracking-wider text-slate-500">
                <span>รอบการจ่ายที่รออยู่ (Upcoming Rounds)</span>
                <span className="rounded-full bg-sky-50 border border-sky-200 px-2.5 py-0.5 text-xs font-bold text-flow-blue">SCHEDULE</span>
              </div>
              <div className="mt-2.5 text-2xl sm:text-3xl lg:text-4xl font-extrabold font-mono text-slate-900">
                {allUpcomingRounds.length} <span className="text-sm font-semibold text-slate-500">รายการ</span>
              </div>
              <div className="mt-1.5 text-xs text-slate-500 font-medium">
                ตามการขึ้นเครื่องหมาย XD และปฏิทินจ่ายเงิน
              </div>
            </div>

            {/* Card 3: Next Payout */}
            <div className="flex flex-col justify-between rounded-2xl border border-sky-100 bg-gradient-to-br from-panel via-panel to-sky-50/40 p-5 sm:p-6 shadow-sm transition-all hover:shadow-md relative overflow-hidden">
              <div className="flex items-center justify-between text-xs sm:text-sm font-bold uppercase tracking-wider text-slate-500">
                <span>กำหนดจ่ายถัดไป (Next Payout)</span>
                <span className="rounded-full bg-cyan-50 border border-cyan-200 px-2.5 py-0.5 text-xs font-bold text-cyan-700">NEXT</span>
              </div>
              <div className="mt-2.5 text-xl sm:text-2xl font-extrabold text-flow-blue">
                {nextRound ? `${westernDay(nextRound.pay_date || nextRound.ex_date)} (${nextRound.symbol})` : 'ไม่มีรายการรอจ่าย'}
              </div>
              <div className="mt-1.5 text-xs text-slate-600 font-mono font-medium">
                {nextRound ? getDaysUntil(nextRound.pay_date || nextRound.ex_date).text : 'ไม่มีรอบที่ประกาศไว้'}
              </div>
            </div>
          </div>

          {/* Table Filter Bar for Upcoming */}
          <div className="flex items-center gap-2 pt-2">
            <input
              type="text"
              placeholder="🔍 ค้นหาสัญลักษณ์หุ้น..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="w-64 rounded-xl border border-sky-200 bg-white px-3.5 py-2 text-xs sm:text-sm text-slate-900 placeholder-slate-400 focus:border-flow-blue focus:outline-none focus:ring-1 focus:ring-flow-blue shadow-sm"
            />
            {searchQuery && (
              <button
                type="button"
                onClick={() => setSearchQuery('')}
                className="rounded-xl border border-sky-200 bg-white px-3 py-2 text-xs sm:text-sm font-bold text-slate-600 hover:text-slate-900 shadow-sm cursor-pointer"
              >
                ล้าง
              </button>
            )}
          </div>

          {/* Upcoming Schedule Table */}
          <div className="rounded-2xl border border-amber-100 bg-panel shadow-sm overflow-hidden">
            <div className="overflow-x-auto custom-scrollbar [container-type:inline-size]">
              <table className="block wide:table w-full text-left text-sm">
                <thead className="hidden wide:table-header-group border-b border-amber-100 bg-amber-50/80 text-xs font-bold uppercase tracking-wider text-slate-700 whitespace-nowrap">
                  <tr>
                    <th className="px-4 py-3.5 whitespace-nowrap">สัญลักษณ์</th>
                    <th className="px-3 py-3.5 whitespace-nowrap">วัน XD</th>
                    <th className="px-3 py-3.5 whitespace-nowrap">วันจ่ายเงิน</th>
                    <th className="px-3 py-3.5 text-center whitespace-nowrap">นับถอยหลัง</th>
                    <th className="px-3 py-3.5 text-right whitespace-nowrap">จำนวนหน่วย</th>
                    <th className="px-3 py-3.5 text-right whitespace-nowrap">ปันผลต่อหุ้น</th>
                    <th className="px-3 py-3.5 text-right whitespace-nowrap">ภาษี</th>
                    <th className="px-4 py-3.5 text-right font-bold text-amber-700 whitespace-nowrap">สุทธิคาดการณ์</th>
                  </tr>
                </thead>
                <tbody className="block wide:table-row-group divide-y divide-amber-100/60 font-sans">
                  {filteredUpcomingRounds.length === 0 ? (
                    <tr className="block wide:table-row">
                      <td colSpan={8} className="block wide:table-cell py-12 text-center text-slate-500 font-medium">
                        🎉 ไม่มีรายการเงินปันผลที่รอจ่ายในขณะนี้
                      </td>
                    </tr>
                  ) : (
                    filteredUpcomingRounds.map((r, idx) => {
                      const isUSD = r.currency === 'USD'
                      const countdown = getDaysUntil(r.pay_date || r.ex_date)

                      return (
                        <tr key={`upcoming-${r.symbol}-${r.ex_date}-${idx}`} className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 gap-y-1.5 px-4 py-3.5 wide:table-row hover:bg-amber-50/40 transition-colors">
                          <td className="col-start-1 row-start-1 min-w-0 wide:px-4 wide:py-3.5 font-sans">
                            <div className="font-extrabold text-slate-900 flex snug:flex-col snug:items-start items-center gap-x-2 text-base font-mono">
                              <span>{r.symbol}</span>
                              {isEstimate(r) && (
                                <span className="rounded-full border border-amber-200 bg-amber-50 px-2 py-0.5 font-sans text-xs font-bold text-amber-800">ประมาณการ</span>
                              )}
                              {r.company_name && (
                                <span className="text-xs text-slate-500 font-sans font-medium truncate max-w-[160px]">
                                  {r.company_name}
                                </span>
                              )}
                            </div>
                          </td>

                          <td className="col-start-1 row-start-2 whitespace-nowrap wide:px-3 wide:py-3.5 font-mono font-semibold text-slate-700 text-sm sm:text-base"><span className="wide:hidden font-sans text-xs font-medium text-slate-500">{r.coop_year ? 'สิ้นปีบัญชี ' : 'XD '}</span>{westernDay(r.ex_date)}{r.coop_year && <span className="hidden wide:block font-sans text-xs font-medium text-slate-500">สิ้นปีบัญชี</span>}</td>

                          <td className="col-start-1 row-start-3 whitespace-nowrap wide:px-3 wide:py-3.5 font-mono font-bold text-slate-900 text-sm sm:text-base">
                            <span className="wide:hidden font-sans text-xs font-medium text-slate-500">จ่าย </span>{westernDay(r.pay_date || '—')}
                          </td>

                          <td className="col-start-2 row-start-2 justify-self-end whitespace-nowrap wide:px-3 wide:py-3.5 text-center">
                            <span
                              className={`inline-flex items-center rounded-full px-3 py-1 text-xs font-bold ${
                                countdown.isToday
                                  ? 'bg-rose-100 text-rose-800 border border-rose-200 animate-pulse'
                                  : countdown.isPast
                                  ? 'bg-slate-100 text-slate-600 border border-slate-200'
                                  : 'bg-amber-100 text-amber-800 border border-amber-200'
                              }`}
                            >
                              {isDue(r) ? 'รอยืนยัน' : countdown.text}
                            </span>
                          </td>

                          <td className="col-start-1 row-start-4 wide:px-3 wide:py-3.5 wide:text-right font-mono font-semibold text-slate-800 text-sm sm:text-base">
                            {r.units_held.toLocaleString('en-US', { minimumFractionDigits: 2 })}<span className="wide:hidden font-sans text-xs font-medium text-slate-500"> หน่วย</span>
                          </td>

                          <td className="col-start-2 row-start-3 wide:px-3 wide:py-3.5 text-right font-mono font-semibold text-slate-800 text-sm sm:text-base">
                            <span className="wide:hidden font-sans text-xs font-medium text-slate-500">ต่อหุ้น </span>{isUSD ? `$${r.dps.toFixed(4)}` : `฿${r.dps.toFixed(4)}`}
                          </td>

                          <td className="col-start-2 row-start-4 wide:px-3 wide:py-3.5 text-right font-mono font-bold text-rose-600 text-sm sm:text-base">
                            <span className="wide:hidden font-sans text-xs font-medium text-slate-500">ภาษี </span>{(r.tax_rate * 100).toFixed(0)}%
                          </td>

                          <td className="col-start-2 row-start-1 wide:px-4 wide:py-3.5 text-right font-mono">
                            {isUSD ? (
                              <div className="flex flex-col items-end">
                                <span className="font-extrabold text-amber-600 text-sm sm:text-base">
                                  ${(r.net_native ?? 0).toFixed(2)}
                                </span>
                                <span className="text-xs text-slate-500 font-sans font-medium">
                                  ({formatTHB(r.net_thb)})
                                </span>
                              </div>
                            ) : (
                              <span className="font-extrabold text-amber-600 text-sm sm:text-base">{formatTHB(r.net_thb)}</span>
                            )}
                          </td>
                        </tr>
                      )
                    })
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* Detailed Rounds Modal */}
      {selectedSymbolRounds && (
        <InPlaceDialog
          titleId="income-rounds-modal-title"
          onClose={() => setSelectedSymbolRounds(null)}
          backdropClassName="absolute inset-0 bg-slate-900/60 backdrop-blur-sm"
          panelClassName="w-full max-w-4xl rounded-2xl border border-sky-100 bg-panel p-6 shadow-2xl space-y-4"
        >
            <div className="flex items-center justify-between border-b border-sky-100 pb-3">
              <div>
                <h3 id="income-rounds-modal-title" className="text-lg font-bold text-slate-900 flex items-center gap-2">
                  <CalendarIcon className="h-5 w-5 text-section-accent shrink-0" />
                  <span>รายละเอียดรอบเงินปันผล: {selectedSymbolRounds.symbol}</span>
                </h3>
                <p className="text-xs text-slate-500 font-medium">
                  รวม {selectedSymbolRounds.rounds.length} รอบตามประวัติการถือครอง
                </p>
              </div>
              <button
                type="button"
                aria-label="ปิดหน้าต่าง"
                onClick={() => setSelectedSymbolRounds(null)}
                className="rounded-xl border border-sky-200 bg-white hover:bg-sky-50 p-2 text-slate-500 hover:text-slate-900 transition-colors shadow-sm cursor-pointer"
              >
                <CloseIcon className="h-4 w-4" />
              </button>
            </div>

            <div className="overflow-x-auto max-h-[60vh]">
              <table className="w-full text-left text-sm">
                <thead className="border-b border-sky-100 bg-sky-50/80 text-xs sm:text-sm font-bold uppercase tracking-wider text-slate-700">
                  <tr>
                    <th className="px-3 py-3">รอบ</th>
                    <th className="px-3 py-3">สถานะ</th>
                    <th className="px-3 py-3">วัน XD</th>
                    <th className="px-3 py-3">วันจ่ายเงิน (Pay Date)</th>
                    <th className="px-3 py-3 text-right">DPS</th>
                    <th className="px-3 py-3 text-right">หน่วยที่ถือ</th>
                    <th className="px-3 py-3 text-right">WHT</th>
                    <th className="px-3 py-3 text-right">สุทธิ (Native)</th>
                    <th className="px-3 py-3 text-right">FX Rate</th>
                    <th className="px-3 py-3 text-right font-bold text-emerald-700">สุทธิ (THB)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-sky-100/60 font-mono">
                  {selectedSymbolRounds.rounds.map((r, idx) => {
                    const isUSD = r.currency === 'USD'
                    const isUpcoming = r.status === 'upcoming'

                    return (
                      <tr key={`${r.symbol}-${r.ex_date}-${idx}`} className="hover:bg-sky-50/40 transition-colors">
                        <td className="px-3 py-3 text-slate-500 text-xs">#{selectedSymbolRounds.rounds.length - idx}</td>

                        <td className="px-3 py-3 font-sans">
                          {isUpcoming ? (
                            <span className="inline-flex items-center rounded-full bg-amber-50 border border-amber-200 px-2.5 py-0.5 text-xs font-bold text-amber-700">
                              {isDue(r) ? '⏳ รอยืนยัน' : '⏳ รอจ่าย'}
                            </span>
                          ) : (
                            <span className="inline-flex items-center rounded-full bg-emerald-50 border border-emerald-200 px-2.5 py-0.5 text-xs font-bold text-emerald-700">
                              ✅ ได้รับแล้ว
                            </span>
                          )}
                        </td>

                        <td className="px-3 py-3 text-slate-900 font-bold">{westernDay(r.ex_date)}</td>

                        <td className="px-3 py-3 text-slate-700 font-semibold">{westernDay(r.pay_date || '—')}</td>

                        <td className="px-3 py-3 text-right text-slate-800 font-semibold">{r.dps.toFixed(4)}</td>

                        <td className="px-3 py-3 text-right text-slate-800 font-semibold">{r.units_held.toLocaleString('en-US')}</td>

                        <td className="px-3 py-3 text-right text-rose-600 font-bold">
                          {(r.tax_rate * 100).toFixed(0)}%
                        </td>

                        <td className="px-3 py-3 text-right font-bold text-slate-900">
                          {isUSD ? `$${(r.net_native ?? (r.net_thb / (r.fx_rate || 1))).toFixed(2)}` : formatTHB(r.net_thb)}
                        </td>

                        <td className="px-3 py-3 text-right text-slate-600">
                          {isUSD ? r.fx_rate.toFixed(4) : '-'}
                        </td>

                        <td className="px-3 py-2 text-right font-bold text-emerald-600">
                          {formatTHB(r.net_thb)}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>

            <div className="flex justify-end pt-3 border-t border-sky-100">
              <button
                type="button"
                onClick={() => setSelectedSymbolRounds(null)}
                className="rounded-xl border border-sky-200 bg-white hover:bg-sky-50 px-4 py-2 text-xs font-semibold text-slate-700 transition-colors shadow-sm cursor-pointer"
              >
                ปิด
              </button>
            </div>
        </InPlaceDialog>
      )}
    </div>
  )
}
