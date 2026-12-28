import { useCallback, useEffect, useState } from 'react'
import { api } from '../../../api/client'
import type { ActualPortfolioStateDTO, CashFlowItemDTO } from '../../../api/types'
import { westernDay } from '../../../lib/dateFormat'

interface Props {
  portfolioId: string
  onUndone: (state: ActualPortfolioStateDTO) => void
}

/** Past deposits and withdrawals, with a way back from a mistaken one. */
export default function RecentCashFlows({ portfolioId, onUndone }: Props) {
  const [items, setItems] = useState<CashFlowItemDTO[] | null>(null)
  const [confirmingId, setConfirmingId] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(async () => {
    try {
      setItems(await api.listCashFlows(portfolioId))
    } catch (err: any) {
      setError(err?.message || 'โหลดรายการฝาก/ถอนไม่สำเร็จ')
    }
  }, [portfolioId])

  useEffect(() => {
    void load()
  }, [load])

  const undo = async (eventId: string) => {
    setBusy(true)
    setError(null)
    try {
      onUndone(await api.undoCashFlow(eventId, portfolioId))
      setConfirmingId(null)
      await load()
    } catch (err: any) {
      setError(err?.message || 'ยกเลิกรายการไม่สำเร็จ')
    } finally {
      setBusy(false)
    }
  }

  // A cancelled entry is shown struck through, so the entry that cancelled it adds nothing.
  const entries = items?.filter((item) => !item.reverses_event_id)

  return (
    <section aria-label="ฝาก/ถอนล่าสุด" className="border-t border-slate-100 pt-3">
      <h4 className="font-bold text-slate-700">ฝาก/ถอนล่าสุด</h4>
      {error && <p role="alert" className="mt-1 font-semibold text-rose-700">{error}</p>}
      {!items && !error && <p className="mt-1 text-slate-500">กำลังโหลด...</p>}
      {entries?.length === 0 && (
        <p className="mt-1 text-slate-500">ยังไม่มีรายการ</p>
      )}
      {!!entries?.length && (
        <ul className="mt-1 max-h-44 divide-y divide-slate-100 overflow-y-auto custom-scrollbar">
          {entries.map((item) => (
            <li key={item.event_id} className="flex items-center gap-3 py-2">
              <div className="min-w-0 flex-1">
                <span className="text-slate-600">{westernDay(item.date)}{item.with_trade ? ' · คู่กับรายการซื้อ' : item.history_only && ' · รายการเก่า'}</span>
                {item.notes && <span className="block truncate text-slate-500" title={item.notes}>{item.notes}</span>}
              </div>
              <span
                className={`whitespace-nowrap font-mono font-bold tabular-nums ${
                  !item.can_undo && !item.with_trade
                    ? 'text-slate-500 line-through'
                    : item.action === 'deposit' ? 'text-emerald-700' : 'text-slate-900'
                }`}
              >
                {item.action === 'deposit' ? '+' : '-'}{item.currency === 'USD' ? '$' : '฿'}
                {item.amount.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
              </span>
              <span className="flex w-[92px] shrink-0 justify-end gap-1">
                {item.with_trade ? (
                  <span className="text-slate-500" title="ยกเลิกที่รายการซื้อในประวัติซื้อขาย">แก้ที่รายการซื้อ</span>
                ) : !item.can_undo ? (
                  <span className="text-slate-500">ยกเลิกแล้ว</span>
                ) : confirmingId === item.event_id ? (
                  <>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => undo(item.event_id)}
                      className="rounded-lg bg-rose-600 px-2 py-1 font-bold text-white hover:bg-rose-700 disabled:opacity-50"
                    >
                      ยืนยัน
                    </button>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => setConfirmingId(null)}
                      className="rounded-lg px-2 py-1 font-semibold text-slate-600 hover:bg-slate-100"
                    >
                      ไม่
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => setConfirmingId(item.event_id)}
                    className="whitespace-nowrap rounded-lg border border-slate-300 px-2 py-1 font-semibold text-slate-700 hover:bg-slate-50"
                  >
                    ยกเลิกรายการ
                  </button>
                )}
              </span>
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}
