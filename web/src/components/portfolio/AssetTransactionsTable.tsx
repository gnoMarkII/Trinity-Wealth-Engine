/* eslint-disable jsx-a11y/control-has-associated-label */
import { useState, useEffect, useMemo } from 'react'
import type { TransactionItemDTO, TransactionSummaryDTO, ActualPortfolioStateDTO, ActualHoldingDTO } from '../../api/types'
import { api } from '../../api/client'
import { westernDay, westernDayTime } from '../../lib/dateFormat'
import { PHONE_QUERY, useMediaQuery } from '../../hooks/useMediaQuery'
import { formatTHB } from '../../utils/formatters'
import { actionName, cancelledTradeIds, readableNote } from '../../lib/cancelledTrades'
import { TradeIcon, EditIcon, PlusIcon, DeleteIcon } from './icons/PortfolioIcons'
import EditTransactionModal from './Modals/EditTransactionModal'
import DimeSyncModal from './Modals/DimeSyncModal'
import Modal from '../ui/Modal'

interface Props {
  portfolioId: string
  transactions: TransactionItemDTO[]
  summary: TransactionSummaryDTO | null
  loading: boolean
  active: boolean
  onRefresh: () => Promise<void>
  initialSymbol?: string | null
  holdings?: ActualHoldingDTO[]
  onClearSymbolFilter?: () => void
  onOpenTradeModal?: () => void
  onSuccess?: (state: ActualPortfolioStateDTO) => void
}

type SortField = 'timestamp' | 'symbol' | 'units' | 'price' | 'cost_thb' | 'realized_pnl_thb'

export default function AssetTransactionsTable({
  portfolioId,
  transactions,
  summary,
  loading,
  active,
  onRefresh,
  initialSymbol,
  holdings,
  onClearSymbolFilter,
  onOpenTradeModal,
  onSuccess,
}: Props) {

  // Filters & Sorting
  const [searchQuery, setSearchQuery] = useState<string>(initialSymbol || '')
  const [actionFilter, setActionFilter] = useState<'ALL' | 'BUY' | 'SELL'>('ALL')
  const [sortField, setSortField] = useState<SortField>('timestamp')
  const [sortAsc, setSortAsc] = useState<boolean>(false)
  const [currencyView, setCurrencyView] = useState<'NATIVE' | 'THB'>('NATIVE')

  // Pagination
  const [chosenPageSize, setPageSize] = useState<number | null>(null)
  // A trade is a tall card on a phone, so 50 of them put the page buttons many screens away
  const phone = useMediaQuery(PHONE_QUERY)
  const pageSize = chosenPageSize ?? (phone ? 10 : 50)
  const [currentPage, setCurrentPage] = useState<number>(1)

  // Full Edit Modal State
  const [editingTx, setEditingTx] = useState<TransactionItemDTO | null>(null)

  // Dime Sync Modal State
  const [dimeModalOpen, setDimeModalOpen] = useState<boolean>(false)

  // Void Dialog State
  const [deletingTx, setDeletingTx] = useState<TransactionItemDTO | null>(null)
  const [deletingLoading, setDeletingLoading] = useState<boolean>(false)
  const [deletingError, setDeletingError] = useState<string | null>(null)

  // Inline Note Editor
  const [editingTxId, setEditingTxId] = useState<string | null>(null)
  const [editingNote, setEditingNote] = useState<string>('')
  const [savingNote, setSavingNote] = useState<boolean>(false)

  // Sync searchQuery when initialSymbol prop changes
  useEffect(() => {
    if (initialSymbol) {
      setSearchQuery(initialSymbol)
      setCurrentPage(1)
    }
  }, [initialSymbol])

  useEffect(() => {
    if (!active) {
      setEditingTx(null)
      setDimeModalOpen(false)
      setDeletingTx(null)
      setDeletingError(null)
      setEditingTxId(null)
      setEditingNote('')
    }
  }, [active])

  const cancelledIds = useMemo(() => cancelledTradeIds(transactions), [transactions])

  // Filtered & Sorted items
  const filteredItems = useMemo(() => {
    let list = [...transactions]

    if (searchQuery.trim()) {
      const q = searchQuery.trim().toUpperCase()
      list = list.filter(
        (t) => t.symbol.toUpperCase().includes(q) || (t.notes && t.notes.toUpperCase().includes(q))
      )
    }

    if (actionFilter !== 'ALL') {
      list = list.filter((t) => t.action.toUpperCase() === actionFilter)
    }

    list.sort((a, b) => {
      let valA: any
      let valB: any

      if (sortField === 'cost_thb') {
        const isBuyA = a.action.toUpperCase() === 'BUY'
        const isBuyB = b.action.toUpperCase() === 'BUY'
        valA = isBuyA ? a.cost_thb : a.cost_thb + (a.realized_pnl_thb ?? 0)
        valB = isBuyB ? b.cost_thb : b.cost_thb + (b.realized_pnl_thb ?? 0)
      } else {
        valA = a[sortField]
        valB = b[sortField]
      }

      if (valA === null || valA === undefined) valA = -Infinity
      if (valB === null || valB === undefined) valB = -Infinity

      if (typeof valA === 'string' && typeof valB === 'string') {
        return sortAsc ? valA.localeCompare(valB) : valB.localeCompare(valA)
      }
      return sortAsc ? valA - valB : valB - valA
    })

    return list
  }, [transactions, searchQuery, actionFilter, sortField, sortAsc])

  // Paginated items
  const totalPages = Math.max(1, Math.ceil(filteredItems.length / pageSize))
  useEffect(() => {
    if (currentPage > totalPages) setCurrentPage(totalPages)
  }, [currentPage, totalPages])
  const paginatedItems = useMemo(() => {
    const start = (currentPage - 1) * pageSize
    return filteredItems.slice(start, start + pageSize)
  }, [filteredItems, currentPage, pageSize])

  // Totals for filtered items
  const filteredTotals = useMemo(() => {
    let totalShares = 0
    let totalRealizedPnL = 0
    let totalBuyTHB = 0
    let totalSellTHB = 0

    for (const item of filteredItems) {
      const action = item.action.toUpperCase()
      if (action !== 'BUY' && action !== 'SELL') continue
      totalShares += item.units
      const isBuy = action === 'BUY'
      const summTHB = isBuy ? item.cost_thb : item.cost_thb + (item.realized_pnl_thb ?? 0)
      if (isBuy) {
        totalBuyTHB += summTHB
      } else {
        totalSellTHB += summTHB
      }
      if (item.realized_pnl_thb !== null && item.realized_pnl_thb !== undefined) {
        totalRealizedPnL += item.realized_pnl_thb
      }
    }

    return {
      oneSymbol: new Set(filteredItems.map((item) => item.symbol)).size === 1,
      totalShares,
      totalRealizedPnL,
      totalBuyTHB,
      totalSellTHB,
      totalNetTHB: totalSellTHB - totalBuyTHB,
    }
  }, [filteredItems])

  const handleSort = (field: SortField) => {
    if (sortField === field) {
      setSortAsc(!sortAsc)
    } else {
      setSortField(field)
      setSortAsc(false)
    }
  }

  const startEditNote = (tx: TransactionItemDTO) => {
    setEditingTxId(tx.transaction_id)
    setEditingNote(readableNote(tx.notes))
  }

  const cancelEditNote = () => {
    setEditingTxId(null)
    setEditingNote('')
  }

  const saveNote = async (txId: string) => {
    setSavingNote(true)
    try {
      await api.updateTransactionNote(txId, editingNote, portfolioId)
      setEditingTxId(null)
      setEditingNote('')
      void onRefresh()
    } catch (err: any) {
      alert(err?.message || 'บันทึก Note ไม่สำเร็จ')
    } finally {
      setSavingNote(false)
    }
  }

  const handleEditSuccess = (updatedState: ActualPortfolioStateDTO) => {
    onSuccess?.(updatedState)
    setEditingTx(null)
    void onRefresh()
  }

  const handleDeleteTransaction = async () => {
    if (!deletingTx) return
    setDeletingLoading(true)
    setDeletingError(null)
    try {
      const updatedState = await api.voidTransaction(
        deletingTx.transaction_id,
        portfolioId
      )
      onSuccess?.(updatedState)
      setDeletingTx(null)
      void onRefresh()
    } catch (err: any) {
      setDeletingError(err?.message || 'ยกเลิกรายการไม่สำเร็จ')
    } finally {
      setDeletingLoading(false)
    }
  }

  const formatPrice = (price: number, currency: string) => {
    if (currency === 'USD') {
      return `$${price.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
    }
    // Fund prices are quoted to four decimals
    return `฿${price.toLocaleString('th-TH', { minimumFractionDigits: 2, maximumFractionDigits: 4 })}`
  }

  const formatSumm = (item: TransactionItemDTO) => {
    const isBuy = item.action.toUpperCase() === 'BUY'
    const sign = isBuy ? '-' : '+'

    if (currencyView === 'THB') {
      const summTHB = isBuy
        ? item.cost_thb
        : item.cost_thb + (item.realized_pnl_thb ?? 0)
      return `${sign}${formatTHB(summTHB)}`
    }

    // What was really paid or received, fees and the broker's rounding included
    const net = parseFloat(item.net_amount ?? '')
    const nativeAmount = Number.isFinite(net) ? net : item.units * item.price
    if (item.currency === 'USD') {
      return `${sign}$${nativeAmount.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
    }
    return `${sign}฿${nativeAmount.toLocaleString('th-TH', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
  }

  const renderSortIndicator = (field: SortField) => {
    if (sortField !== field) return <span className="opacity-20 ml-1">⇅</span>
    return <span className="text-flow-blue ml-1 font-bold">{sortAsc ? '▲' : '▼'}</span>
  }

  return (
    <div className="space-y-4 animate-fade-in">
      {/* Top Filter Banner when Symbol Filter is active */}
      {initialSymbol && (
        <div className="flex items-center justify-between rounded-xl border border-sky-200 bg-sky-50/80 px-4 py-3 text-sm text-sky-900 shadow-sm animate-fade-in">
          <div className="flex items-center gap-2">
            <span className="font-bold">🔍 กำลังกรองเฉพาะสินทรัพย์:</span>
            <span className="rounded-lg bg-flow-blue px-2.5 py-0.5 font-mono tabular-nums text-xs font-semibold text-white">
              {initialSymbol}
            </span>
            <span className="text-xs text-sky-700">({filteredItems.length} รายการ)</span>
          </div>
          {onClearSymbolFilter && (
            <button
              type="button"
              onClick={() => {
                setSearchQuery('')
                onClearSymbolFilter()
              }}
              className="rounded-lg border border-sky-300 bg-white px-3 py-1 text-xs font-semibold text-sky-700 shadow-sm hover:bg-sky-50 transition-colors"
            >
              ล้างตัวกรอง
            </button>
          )}
        </div>
      )}

      {/* Header Bar: Actions & Summary Stats */}
      <div className="flex flex-wrap items-center justify-between gap-3 bg-panel rounded-2xl border border-sky-100 p-4 shadow-sm backdrop-blur-sm">
        {/* Left Side: + Add button & Stat Pills */}
        <div className="flex flex-wrap items-center gap-2.5">
          {onOpenTradeModal && (
            <button
              type="button"
              onClick={onOpenTradeModal}
              className="inline-flex items-center gap-1.5 rounded-xl bg-flow-blue px-4 py-2 text-xs sm:text-sm font-bold text-white shadow-md hover:bg-sky-600 active:scale-95 transition-all"
            >
              <PlusIcon className="w-4 h-4" />
              <span>Add</span>
            </button>
          )}

          <button
            type="button"
            onClick={() => setDimeModalOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-sky-50/80 px-3.5 py-2 text-xs sm:text-sm font-bold text-sky-800 shadow-sm hover:bg-sky-100 hover:border-sky-300 active:scale-95 transition-all cursor-pointer"
            title="นำเข้ารายการธุรกรรม (Transaction Ingestion / Sync) จากโบรกเกอร์ เช่น Dime"
          >
            <span>📥 นำเข้ารายการ (Sync)</span>
          </button>

          {/* Stat Pills */}
          {summary && (
            <div className="flex flex-wrap items-center gap-2">
              <div className="inline-flex items-center gap-1.5 rounded-xl border border-sky-100 bg-sky-50/70 px-3 py-1.5 text-xs sm:text-sm font-medium text-sky-900">
                <span className="h-2.5 w-2.5 rounded-full bg-emerald-500"></span>
                <span>Buy</span>
                <span className="font-mono font-bold text-slate-900">{formatTHB(summary.total_buy_thb)}</span>
                <span className="text-xs text-sky-700">({summary.total_buy_count} trades)</span>
              </div>

              {summary.total_sell_count > 0 && (
                <div className="inline-flex items-center gap-1.5 rounded-xl border border-sky-100 bg-sky-50/70 px-3 py-1.5 text-xs sm:text-sm font-medium text-sky-900">
                  <span className="h-2.5 w-2.5 rounded-full bg-rose-500"></span>
                  <span>Sell</span>
                  <span className="font-mono font-bold text-slate-900">{formatTHB(summary.total_sell_thb)}</span>
                  <span className="text-xs text-sky-700">({summary.total_sell_count} trades)</span>
                </div>
              )}

              {summary.total_realized_pnl_thb !== 0 && (
                <div className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs sm:text-sm font-semibold ${
                  summary.total_realized_pnl_thb >= 0
                    ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                    : 'border-rose-200 bg-rose-50 text-rose-800'
                }`}>
                  <span>Realized PnL:</span>
                  <span className="font-mono font-bold">
                    {summary.total_realized_pnl_thb >= 0 ? '+' : ''}
                    {formatTHB(summary.total_realized_pnl_thb)}
                  </span>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right Side: Filters, Search, Currency Toggle */}
        <div className="flex flex-wrap items-center gap-2">
          {/* Action Filter */}
          <div className="flex rounded-xl border border-sky-200 bg-sky-50/50 p-0.5 text-xs sm:text-sm">
            <button
              type="button"
              onClick={() => {
                setActionFilter('ALL')
                setCurrentPage(1)
              }}
              className={`rounded-lg px-2.5 py-1 font-bold transition-all ${
                actionFilter === 'ALL' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-500 hover:text-slate-800'
              }`}
            >
              All
            </button>
            <button
              type="button"
              onClick={() => {
                setActionFilter('BUY')
                setCurrentPage(1)
              }}
              className={`rounded-lg px-2.5 py-1 font-bold transition-all ${
                actionFilter === 'BUY' ? 'bg-emerald-500 text-white shadow-sm' : 'text-slate-500 hover:text-slate-800'
              }`}
            >
              Buy
            </button>
            <button
              type="button"
              onClick={() => {
                setActionFilter('SELL')
                setCurrentPage(1)
              }}
              className={`rounded-lg px-2.5 py-1 font-bold transition-all ${
                actionFilter === 'SELL' ? 'bg-rose-500 text-white shadow-sm' : 'text-slate-500 hover:text-slate-800'
              }`}
            >
              Sell
            </button>
          </div>

          {/* Search Box */}
          <div className="relative">
            <input
              type="text"
              placeholder="ค้นหา Symbol / Note..."
              value={searchQuery}
              onChange={(e) => {
                setSearchQuery(e.target.value)
                setCurrentPage(1)
              }}
              className="w-44 sm:w-56 rounded-xl border border-sky-200 bg-white px-3 py-1.5 text-xs sm:text-sm text-slate-800 focus:border-flow-blue focus:outline-none shadow-sm"
            />
            {searchQuery && (
              <button
                type="button"
                onClick={() => {
                  setSearchQuery('')
                  onClearSymbolFilter?.()
                }}
                className="absolute right-2.5 top-2 text-xs text-slate-500 hover:text-slate-600"
              >
                ✕
              </button>
            )}
          </div>

          {/* Currency Toggle */}
          <div className="flex rounded-xl border border-sky-200 bg-sky-50/50 p-0.5 text-xs sm:text-sm">
            <button
              type="button"
              onClick={() => setCurrencyView('NATIVE')}
              className={`rounded-lg px-2.5 py-1 font-bold transition-all ${
                currencyView === 'NATIVE' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-500 hover:text-slate-800'
              }`}
              title="แสดงตามสกุลเงินดั้งเดิมของสินทรัพย์ (USD/THB)"
            >
              Native
            </button>
            <button
              type="button"
              onClick={() => setCurrencyView('THB')}
              className={`rounded-lg px-2.5 py-1 font-bold transition-all ${
                currencyView === 'THB' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-500 hover:text-slate-800'
              }`}
              title="แปลงมูลค่าเป็น THB ทั้งหมด"
            >
              THB
            </button>
          </div>
        </div>
      </div>

      {/* Main Table */}
      <div className="overflow-hidden rounded-2xl border border-sky-100 bg-panel shadow-sm backdrop-blur-sm">
        <div className="overflow-x-auto custom-scrollbar [container-type:inline-size]">
          {/* On a phone each trade is laid out as a card */}
          <table className="block wide:table w-full text-left text-sm border-collapse">
            <thead className="hidden wide:table-header-group">
              <tr className="border-b border-sky-100 bg-sky-50/80 text-slate-700 font-bold uppercase tracking-wider text-xs select-none whitespace-nowrap">
                <th className="py-3.5 px-3 cursor-pointer hover:text-flow-blue" onClick={() => handleSort('symbol')}>
                  Holding {renderSortIndicator('symbol')}
                </th>
                <th className="py-3.5 px-3 cursor-pointer hover:text-flow-blue" onClick={() => handleSort('timestamp')}>
                  Date {renderSortIndicator('timestamp')}
                </th>
                <th className="py-3.5 px-3 text-right">
                  {([['units', 'Units'], ['price', 'Price']] as [SortField, string][]).map(([field, label], i) => (
                    <button
                      key={field}
                      type="button"
                      onClick={() => handleSort(field)}
                      className={`font-bold uppercase tracking-wider hover:text-flow-blue ${i ? 'ml-2' : ''}`}
                    >
                      {label} {renderSortIndicator(field)}
                    </button>
                  ))}
                </th>
                <th className="py-3.5 px-3 text-right cursor-pointer hover:text-flow-blue" onClick={() => handleSort('cost_thb')}>
                  Amount {renderSortIndicator('cost_thb')}
                </th>
                <th className="py-3.5 px-3 text-right cursor-pointer hover:text-flow-blue" onClick={() => handleSort('realized_pnl_thb')}>
                  Realized {renderSortIndicator('realized_pnl_thb')}
                </th>
                <th className="py-3.5 px-3">Note</th>
                <th className="py-3.5 px-3"><span className="sr-only">Action</span></th>
              </tr>
            </thead>
            <tbody className="block wide:table-row-group divide-y divide-sky-100 wide:divide-sky-50">
              {paginatedItems.map((tx, idx) => {
                const isVoid = tx.action.startsWith('VOID_')
                const isBuy = tx.action.includes('BUY')
                const isDime = (tx.source || '').toUpperCase() === 'DIME'
                const isCancelled = cancelledIds.has(tx.transaction_id)
                const note = readableNote(tx.notes)
                const isVoidedOrReversal = isVoid || isCancelled || Boolean(tx.related_transaction_id && tx.related_transaction_id.trim().length > 0)
                const isEditing = editingTxId === tx.transaction_id
                const [tradeDay, tradeTime] = tx.timestamp.replace('T', ' ').split(' ')
                const fee = [tx.commission, tx.vat, tx.other_fees].reduce((sum, part) => sum + parseFloat(part || '0'), 0)

                return (
                  <tr
                    key={`${tx.transaction_id || tx.timestamp}-${idx}`}
                    className={`grid grid-cols-[minmax(0,1fr)_auto] gap-x-3 gap-y-1.5 p-4 wide:table-row hover:bg-sky-50/40 transition-colors group ${isVoid || isCancelled ? 'opacity-60 bg-slate-50/40' : ''}`}
                  >
                    {/* What was traded */}
                    <td className="col-start-1 row-start-1 min-w-0 wide:py-3.5 wide:px-3 align-top">
                      <div className="flex flex-col">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span
                            className={`rounded-md border px-1.5 py-0.5 text-[11px] font-bold ${
                              isVoid || isCancelled
                                ? 'bg-slate-100 text-slate-600 border-slate-300'
                                : isBuy
                                ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                                : 'bg-rose-50 text-rose-700 border-rose-200'
                            }`}
                          >
                            {actionName(tx.action)}
                          </span>
                          <span className={`font-extrabold font-mono text-base tracking-tight ${isVoid || isCancelled ? 'text-slate-500 line-through' : 'text-slate-900'}`}>
                            {tx.symbol}
                          </span>
                          {isCancelled && (
                            <span className="rounded bg-slate-200 px-1.5 py-0.5 text-[11px] font-bold text-slate-700">ยกเลิกแล้ว</span>
                          )}
                          {isDime && (
  <span className="rounded bg-sky-100 px-1.5 py-0.5 text-[11px] font-bold text-sky-700">
                              Dime
                            </span>
                          )}
                        </div>
                        <span className="text-xs text-slate-500 font-medium">
                          {tx.currency === 'USD' && tx.fx_rate ? `USD @ ${tx.fx_rate.toFixed(2)}` : tx.currency}
                        </span>
                      </div>
                    </td>

                    {/* Date; noon stands for "no time given" */}
                    <td className="col-start-1 row-start-3 wide:py-3.5 wide:px-3 align-top text-slate-600 tabular-nums text-xs sm:text-sm whitespace-nowrap">
                      {westernDay(tradeDay ?? '')}
                      {tradeTime && tradeTime !== '12:00:00' && (
                        <span className="ml-1.5 wide:ml-0 wide:block text-xs text-slate-400">{tradeTime}</span>
                      )}
                    </td>

                    {/* Units and price */}
                    <td className="col-start-1 row-start-2 wide:py-3.5 wide:px-3 align-top wide:text-right font-mono tabular-nums whitespace-nowrap">
                      <span className={`font-bold text-sm ${isVoid ? 'text-slate-500 line-through' : 'text-slate-900'}`}>
                        {tx.units.toLocaleString(undefined, { maximumFractionDigits: 6 })}
                      </span>
                      <span className="ml-1.5 wide:ml-0 wide:block text-xs text-slate-500">@ {formatPrice(tx.price, tx.currency)}</span>
                    </td>

                    {/* Summ */}
                    <td className="col-start-2 row-start-1 wide:py-3.5 wide:px-3 align-top text-right font-mono tabular-nums font-extrabold text-sm sm:text-base whitespace-nowrap">
                      <span className={isVoid ? 'text-slate-500 line-through' : isBuy ? 'text-slate-900' : 'text-emerald-700'}>
                        {formatSumm(tx)}
                      </span>
                      {fee > 0 && (
                        <span className="block text-xs font-medium text-slate-500">
                          ค่าธรรมเนียม {tx.fee_currency === 'USD' || tx.currency === 'USD' ? '$' : '฿'}{fee.toFixed(2)}
                        </span>
                      )}
                    </td>

                    {/* Realized PnL */}
                    <td className="col-start-2 row-start-2 wide:py-3.5 wide:px-3 align-top text-right font-mono tabular-nums text-sm font-semibold whitespace-nowrap">
                      {tx.realized_pnl_thb !== null && tx.realized_pnl_thb !== undefined ? (
                        <span
                          className={
                            tx.realized_pnl_thb > 0
                              ? 'text-emerald-600'
                              : tx.realized_pnl_thb < 0
                              ? 'text-rose-600'
                              : 'text-slate-500'
                          }
                        >
                          {tx.realized_pnl_thb > 0 ? '+' : ''}
                          {formatTHB(tx.realized_pnl_thb)}
                          {tx.realized_fx_pnl_thb !== null && tx.realized_fx_pnl_thb !== undefined && (
                            <span
                              className="block text-xs font-medium text-slate-500"
                              title="ส่วนที่มาจากค่าเงิน (FX วันซื้อเทียบ FX วันขาย)"
                            >
                              ค่าเงิน {tx.realized_fx_pnl_thb > 0 ? '+' : ''}
                              {formatTHB(tx.realized_fx_pnl_thb)}
                            </span>
                          )}
                        </span>
                      ) : (
                        <span className="hidden wide:inline text-slate-300">-</span>
                      )}
                    </td>

                    {/* Notes (Inline Editable) */}
                    <td className="col-span-2 row-start-4 wide:py-2 wide:px-3 align-top wide:min-w-[130px]">
                      {isEditing ? (
                        <div className="flex items-center gap-1.5 animate-fade-in">
                          <input
                            type="text"
                            value={editingNote}
                            onChange={(e) => setEditingNote(e.target.value)}
                            onKeyDown={(e) => {
                              if (e.key === 'Enter') saveNote(tx.transaction_id)
                              if (e.key === 'Escape') cancelEditNote()
                            }}
                            disabled={savingNote}
                            placeholder="ระบุบันทึกช่วยจำ..."
                            className="flex-1 rounded-lg border border-flow-blue px-2.5 py-1 text-xs sm:text-sm focus:outline-none focus:ring-1 focus:ring-flow-blue bg-white shadow-inner"
                            autoFocus
                          />
                          <button
                            type="button"
                            onClick={() => saveNote(tx.transaction_id)}
                            disabled={savingNote}
                            className="rounded-md bg-flow-blue p-1 text-white hover:bg-sky-600 transition-colors disabled:opacity-50"
                            title="บันทึก (Enter)"
                          >
                            ✓
                          </button>
                          <button
                            type="button"
                            onClick={cancelEditNote}
                            disabled={savingNote}
                            className="rounded-md bg-slate-200 p-1 text-slate-600 hover:bg-slate-300 transition-colors"
                            title="ยกเลิก (Esc)"
                          >
                            ✕
                          </button>
                        </div>
                      ) : (
                        <button
                          type="button"
                          onClick={() => startEditNote(tx)}
                          className="w-full text-left cursor-pointer group/note rounded-lg wide:px-2 py-1.5 hover:bg-sky-50 transition-colors"
                          title={note || 'คลิกเพื่อแก้ไข Note ด่วน'}
                        >
                          {note ? (
                            <span className="line-clamp-2 text-xs text-slate-700 font-medium leading-snug [overflow-wrap:anywhere]">
                              {note}
                            </span>
                          ) : (
                            <span className="text-xs text-slate-500 italic group-hover/note:text-slate-600">
                              + เพิ่มบันทึกช่วยจำ...
                            </span>
                          )}
                        </button>
                      )}
                    </td>

                    {/* Action Buttons */}
                    <td className="col-start-2 row-start-3 wide:py-2 wide:px-3 align-top text-right">
                      {!isEditing && (
                        <div className="flex items-center justify-end gap-1">
                          <button
                            type="button"
                            onClick={() => setEditingTx({ ...tx, notes: note })}
                            className="text-slate-500 hover:text-flow-blue transition-colors p-2 rounded-lg hover:bg-sky-100 shadow-sm cursor-pointer"
                            title={isDime ? 'แก้ไข Note (ตัวเลขเศรษฐศาสตร์ถูกล็อค)' : 'แก้ไขข้อมูล Transaction (วัน, จำนวนหุ้น, ราคา, Note)'}
                          >
                            <EditIcon className="w-4 h-4" />
                          </button>
                          <button
                            type="button"
                            disabled={isVoidedOrReversal}
                            onClick={() => {
                              if (isVoidedOrReversal) return
                              setDeletingTx(tx)
                              setDeletingError(null)
                            }}
                            className={`p-2 rounded-lg transition-colors shadow-sm ${
                              isVoidedOrReversal
                                ? 'text-slate-300 cursor-not-allowed opacity-30'
                                : 'text-slate-500 hover:text-rose-600 hover:bg-rose-50 cursor-pointer'
                            }`}
                            title={
                              isVoidedOrReversal
                                ? 'รายการนี้ยกเลิกไปแล้ว'
                                : 'ยกเลิกรายการนี้'
                            }
                          >
                            <DeleteIcon className="w-4 h-4" />
                          </button>
                        </div>
                      )}
                    </td>
                  </tr>
                )
              })}

              {/* Empty State */}
              {paginatedItems.length === 0 && !loading && (
                <tr className="block wide:table-row">
                  <td colSpan={7} className="block wide:table-cell py-16 text-center">
                    <div className="mx-auto max-w-sm flex flex-col items-center justify-center space-y-3">
                      <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-sky-50 border border-sky-100 text-flow-blue">
                        <TradeIcon className="h-6 w-6" />
                      </div>
                      <div className="space-y-1">
                        <h4 className="text-sm font-bold text-slate-900">
                          {searchQuery || actionFilter !== 'ALL'
                            ? 'ไม่พบรายการ Transactions ตามเงื่อนไข'
                            : 'ยังไม่มีประวัติการซื้อขายในพอร์ตนี้'}
                        </h4>
                        <p className="text-xs text-slate-500">
                          {searchQuery || actionFilter !== 'ALL'
                            ? 'ลองล้างตัวกรองหรือคำค้นหาเพื่อดูรายการทั้งหมด'
                            : 'เริ่มต้นบันทึกการซื้อขายหุ้นหรือสินทรัพย์ตัวแรกเข้าสู่ระบบ'}
                        </p>
                      </div>
                      {onOpenTradeModal && !searchQuery && actionFilter === 'ALL' && (
                        <button
                          type="button"
                          onClick={onOpenTradeModal}
                          className="inline-flex items-center gap-1.5 rounded-xl bg-flow-blue px-4 py-2 text-xs font-bold text-white shadow-md hover:bg-sky-600 transition-all"
                        >
                          <PlusIcon className="w-3.5 h-3.5" />
                          <span>บันทึกการซื้อขายแรก</span>
                        </button>
                      )}
                    </div>
                  </td>
                </tr>
              )}
            </tbody>

            {/* Table Footer: Total Summary */}
            {filteredItems.length > 0 && (
              <tfoot className="block wide:table-footer-group">
                <tr className="flex flex-wrap items-center justify-between wide:table-row border-t-2 border-sky-200 bg-sky-50/70 font-bold text-slate-900">
                  <td className="py-3 px-4 wide:px-3" colSpan={2}>
                    Total ({filteredItems.length} รายการ)
                  </td>
                  {/* Units add up only within one asset */}
                  <td className="py-3 px-3 text-right font-mono tabular-nums">
                    {filteredTotals.oneSymbol && filteredTotals.totalShares.toLocaleString(undefined, { maximumFractionDigits: 6 })}
                  </td>
                  <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-900 whitespace-nowrap">
                    {actionFilter === 'BUY'
                      ? `-${formatTHB(filteredTotals.totalBuyTHB)}`
                      : actionFilter === 'SELL'
                      ? `+${formatTHB(filteredTotals.totalSellTHB)}`
                      : filteredTotals.totalSellTHB === 0
                      ? `-${formatTHB(filteredTotals.totalBuyTHB)}`
                      : filteredTotals.totalBuyTHB === 0
                      ? `+${formatTHB(filteredTotals.totalSellTHB)}`
                      : `${filteredTotals.totalNetTHB >= 0 ? '+' : '-'}${formatTHB(Math.abs(filteredTotals.totalNetTHB))}`}
                  </td>
                  <td className="py-3 px-3 text-right font-mono tabular-nums whitespace-nowrap">
                    {filteredTotals.totalRealizedPnL !== 0 ? (
                      <span
                        className={
                          filteredTotals.totalRealizedPnL >= 0 ? 'text-emerald-700' : 'text-rose-700'
                        }
                      >
                        {filteredTotals.totalRealizedPnL >= 0 ? '+' : ''}
                        {formatTHB(filteredTotals.totalRealizedPnL)}
                      </span>
                    ) : (
                      <span className="text-slate-500">-</span>
                    )}
                  </td>
                  <td className="hidden wide:table-cell" colSpan={2} aria-hidden="true">&nbsp;</td>
                </tr>
              </tfoot>
            )}
          </table>
        </div>

        {/* Pagination & Controls Bar */}
        {filteredItems.length > 0 && (
          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-sky-100 bg-white/60 px-4 py-3 text-xs text-slate-500">
            {/* Page Size */}
            <div className="flex items-center gap-2">
              <span>แสดงแถวต่อหน้า:</span>
              <select
                value={pageSize}
                onChange={(e) => {
                  setPageSize(Number(e.target.value))
                  setCurrentPage(1)
                }}
                className="rounded-lg border border-sky-200 bg-white px-2 py-1 text-xs text-slate-800 focus:border-flow-blue focus:outline-none shadow-sm"
              >
                <option value={10}>10</option>
                <option value={25}>25</option>
                <option value={50}>50</option>
                <option value={100}>100</option>
              </select>
            </div>

            {/* Page indicator & navigation buttons */}
            <div className="flex items-center gap-3">
              <span>
                See {Math.min((currentPage - 1) * pageSize + 1, filteredItems.length)}-
                {Math.min(currentPage * pageSize, filteredItems.length)} from {filteredItems.length}
              </span>
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  disabled={currentPage <= 1}
                  onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
                  className="rounded-lg border border-sky-200 bg-white px-2.5 py-1 text-xs font-semibold text-slate-700 shadow-sm hover:bg-sky-50 disabled:opacity-40 disabled:cursor-not-allowed"
                >
                  ◀
                </button>
                <span className="px-2 font-mono font-bold text-slate-800">
                  {currentPage} / {totalPages}
                </span>
                <button
                  type="button"
                  disabled={currentPage >= totalPages}
                  onClick={() => setCurrentPage((p) => Math.min(totalPages, p + 1))}
                  className="rounded-lg border border-sky-200 bg-white px-2.5 py-1 text-xs font-semibold text-slate-700 shadow-sm hover:bg-sky-50 disabled:opacity-40 disabled:cursor-not-allowed"
                >
                  ▶
                </button>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Edit Transaction Modal */}
      {editingTx && (
        <EditTransactionModal
          transaction={editingTx}
          selectedPortfolioId={portfolioId}
          holdings={holdings}
          onClose={() => setEditingTx(null)}
          onSuccess={handleEditSuccess}
        />
      )}

      {/* Void Confirmation Modal */}
      {deletingTx && (
        <Modal
          titleId="void-tx-title"
          onClose={() => setDeletingTx(null)}
  panelClassName="max-w-md rounded-2xl border border-rose-100 bg-white p-6 shadow-2xl"
        >
  <div className="flex items-center justify-between border-b border-slate-100 pb-3">
  <h3 id="void-tx-title"className="flex items-center gap-2 text-base font-bold text-slate-900">
              <DeleteIcon className="w-5 h-5 text-rose-500" />
              <span>ยกเลิกรายการนี้?</span>
            </h3>
            <button
              type="button"
              onClick={() => setDeletingTx(null)}
              className="rounded-lg p-1 text-slate-500 hover:bg-slate-100 hover:text-slate-600 transition-colors"
            >
              ✕
            </button>
          </div>

          <div className="mt-4 space-y-4 text-xs">
            {deletingError && (
  <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 font-semibold text-rose-800">
                ⚠️ {deletingError}
              </div>
            )}

  <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-3 space-y-1.5">
              <div className="flex justify-between">
                <span className="text-slate-500">สินทรัพย์:</span>
  <span className="font-bold text-slate-900">{deletingTx.symbol} ({deletingTx.action})</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-500">จำนวน:</span>
  <span className="font-mono font-semibold text-slate-900">{deletingTx.units} units</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-500">ราคา:</span>
  <span className="font-mono text-slate-900">{formatPrice(deletingTx.price, deletingTx.currency)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-500">วันที่:</span>
  <span className="font-mono text-slate-600">{westernDayTime(deletingTx.timestamp)}</span>
              </div>
            </div>

  <div className="rounded-xl border border-amber-200 bg-amber-50/80 p-3 text-amber-900 text-[11px] leading-relaxed">
              ⚠️ <strong>ข้อควรระวัง:</strong> ต้นทุนเฉลี่ยและกำไร/ขาดทุนของ {deletingTx.symbol} จะถูกคิดใหม่โดยไม่นับรายการนี้
            </div>

  <div className="rounded-xl border border-sky-200 bg-sky-50/80 p-3 text-sky-950 text-[11px] leading-relaxed">
              ℹ️ รายการเดิมจะยังอยู่และขึ้นว่ายกเลิกแล้ว {deletingTx.cash_adjusted === 'NO' ? 'ยอดเงินสดไม่เปลี่ยน' : 'เงินสดจะปรับกลับตามยอดของรายการนี้'}
            </div>

  <div className="flex justify-end gap-2 border-t border-slate-100 pt-4">
              <button
                type="button"
                onClick={() => setDeletingTx(null)}
                disabled={deletingLoading}
  className="rounded-xl border border-slate-300 bg-white px-4 py-2 font-semibold text-slate-700 hover:bg-slate-50 transition-colors"
              >
                ยกเลิก
              </button>
              <button
                type="button"
                onClick={handleDeleteTransaction}
                disabled={deletingLoading}
                className="rounded-xl bg-rose-600 px-5 py-2 font-bold text-white shadow-md hover:bg-rose-700 transition-colors disabled:opacity-50 cursor-pointer"
              >
                {deletingLoading ? 'กำลังยกเลิกรายการ...' : 'ยืนยันยกเลิกรายการ'}
              </button>
            </div>
          </div>
        </Modal>
      )}

      {/* Dime Sync Modal */}
      {dimeModalOpen && (
        <DimeSyncModal
          portfolioId={portfolioId}
          onClose={() => setDimeModalOpen(false)}
          onSuccess={(newState) => {
            onSuccess?.(newState)
            void onRefresh()
          }}
        />
      )}
    </div>
  )
}
