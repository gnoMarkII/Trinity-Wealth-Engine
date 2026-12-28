import { useState } from 'react'
import { api } from '../../api/client'
import type { ActualPortfolioStateDTO, DividendRoundDTO } from '../../api/types'
import { isEstimate } from '../../lib/coop'
import { westernDay } from '../../lib/dateFormat'

interface Props {
  rounds: DividendRoundDTO[]
  portfolioId: string
  onSuccess: (state: ActualPortfolioStateDTO) => void
}

const keyOf = (r: DividendRoundDTO) => `${r.symbol}|${r.ex_date}`

/** Dividends past their pay date. Cash only rises once the user says the money really arrived. */
export default function DividendsToConfirm({ rounds, portfolioId, onSuccess }: Props) {
  const [amounts, setAmounts] = useState<Record<string, string>>({})
  const [saving, setSaving] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  if (rounds.length === 0) return null

  const confirm = async (r: DividendRoundDTO, alreadyInCash: boolean) => {
    setSaving(keyOf(r))
    setError(null)
    try {
      const typed = amounts[keyOf(r)]
      onSuccess(await api.confirmDividend({
        symbol: r.symbol,
        ex_date: r.ex_date,
        amount: typed === undefined ? null : Number(typed),
        already_in_cash: alreadyInCash,
      }, portfolioId))
    } catch (err: any) {
      setError(err?.message || 'บันทึกไม่สำเร็จ')
    } finally {
      setSaving(null)
    }
  }

  return (
    <section aria-label="ปันผลที่ถึงวันจ่ายแล้ว" className="rounded-2xl border border-amber-200 bg-amber-50/70 px-4 py-3 shadow-sm">
      <h3 className="text-sm font-bold text-slate-900">ถึงวันจ่ายแล้ว {rounds.length} รายการ เงินเข้าบัญชีหรือยัง?</h3>
      <p className="text-xs text-slate-600">กด "เงินเข้าแล้ว" เพื่อเพิ่มเงินสดในพอร์ต ถ้ายอดจริงต่างจากที่ประเมิน แก้ตัวเลขก่อนกดได้</p>
      {error && <div role="alert" className="mt-2 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-900">{error}</div>}
      <ul className="mt-2 divide-y divide-amber-200/70">
        {rounds.map((r) => {
          const value = amounts[keyOf(r)] ?? (r.net_native ?? r.net_thb).toFixed(2)
          const disabled = saving !== null || !(Number(value) > 0)
          return (
            <li key={keyOf(r)} className="flex flex-wrap items-center gap-x-4 gap-y-2 py-2">
              <span className="min-w-[150px]">
                <span className="font-mono font-extrabold text-slate-900">{r.symbol}</span>
                <span className="ml-2 whitespace-nowrap text-xs text-slate-600">จ่าย {westernDay(r.pay_date ?? '')}</span>
                {isEstimate(r) && <span className="ml-2 whitespace-nowrap text-xs font-semibold text-amber-900">ยอดประมาณการ ใส่ยอดจริงก่อนกด</span>}
              </span>
              <label className="flex items-center gap-1.5 text-sm font-semibold text-slate-700">
                <span>{r.currency === 'USD' ? '$' : '฿'}</span>
                <input
                  type="number"
                  min="0.01"
                  step="0.01"
                  value={value}
                  onChange={(e) => setAmounts((prev) => ({ ...prev, [keyOf(r)]: e.target.value }))}
                  aria-label={`ยอดที่ได้รับจาก ${r.symbol}`}
                  className="w-28 rounded-lg border border-amber-300 bg-white px-2.5 py-2 text-right font-mono text-slate-900 focus:border-flow-blue focus:outline-none"
                />
              </label>
              <button
                type="button"
                disabled={disabled}
                onClick={() => confirm(r, false)}
                aria-label={`เงินเข้าแล้ว ${r.symbol}`}
                className="min-h-10 rounded-xl bg-emerald-700 px-4 text-sm font-bold text-white shadow-sm hover:bg-emerald-800 disabled:opacity-50"
              >
                {saving === keyOf(r) ? 'กำลังบันทึก...' : 'เงินเข้าแล้ว'}
              </button>
              <button
                type="button"
                disabled={disabled}
                onClick={() => confirm(r, true)}
                aria-label={`ยอดเงินสดรวม ${r.symbol} ไว้แล้ว`}
                title="ใช้เมื่อปรับยอดเงินสดเองไปแล้ว ระบบจะบันทึกปันผลโดยไม่เพิ่มเงินสดซ้ำ"
                className="min-h-10 text-xs font-semibold text-slate-600 underline underline-offset-2 hover:text-slate-900 disabled:opacity-50"
              >
                รวมในเงินสดไว้แล้ว
              </button>
            </li>
          )
        })}
      </ul>
    </section>
  )
}
