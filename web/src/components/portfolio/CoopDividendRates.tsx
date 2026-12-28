import { useState } from 'react'
import { api } from '../../api/client'
import type { ActualHoldingDTO, ActualPortfolioStateDTO, DividendRoundDTO } from '../../api/types'
import { coopYears, isCoop, lastDayOfMonth, lacksCurrentYear, nextYearEnd } from '../../lib/coop'
import { westernDay } from '../../lib/dateFormat'
import { formatTHB } from '../../utils/formatters'

interface Props {
  holdings: ActualHoldingDTO[]
  portfolioId: string
  onSuccess: (state: ActualPortfolioStateDTO) => void
}

const FIELD = 'mt-1 block min-h-10 rounded-lg border border-sky-200 bg-white px-2.5 text-sm text-slate-900 focus:border-flow-blue focus:outline-none'
const LINK = 'min-h-10 text-xs font-semibold text-sky-800 underline underline-offset-2 hover:text-sky-950 disabled:opacity-50'

/** The rate of each accounting year of cooperative shares; the server works the dividend out from it. */
export default function CoopDividendRates({ holdings, portfolioId, onSuccess }: Props) {
  const coops = holdings.filter((h) => isCoop(h.asset_type))
  if (coops.length === 0) return null
  return (
    <section aria-label="ปันผลหุ้นสหกรณ์" className="rounded-2xl border border-sky-100 bg-panel px-4 py-3 shadow-sm">
      <h3 className="text-sm font-bold text-slate-900">ปันผลหุ้นสหกรณ์</h3>
      <p className="text-xs text-slate-600">
        ใส่อัตราของแต่ละปีบัญชี ระบบจะประมาณยอดจากหุ้นที่ถือเต็มเดือน ยอดนี้ยังไม่นับในมูลค่าพอร์ตจนกว่าเงินจะเข้า
      </p>
      {coops.map((h) => <Rates key={h.symbol} holding={h} portfolioId={portfolioId} onSuccess={onSuccess} />)}
    </section>
  )
}

function Rates({ holding, portfolioId, onSuccess }: { holding: ActualHoldingDTO } & Omit<Props, 'holdings'>) {
  const years = coopYears(holding)
  const [form, setForm] = useState<{ month: string; rate: string; pays: string; isNew: boolean } | null>(null)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const run = async (change: Promise<ActualPortfolioStateDTO>) => {
    setSaving(true)
    setError(null)
    try {
      onSuccess(await change)
      setForm(null)
    } catch (err: any) {
      setError(err?.message || 'บันทึกไม่สำเร็จ')
    } finally {
      setSaving(false)
    }
  }

  const save = (e: React.FormEvent) => {
    e.preventDefault()
    if (!form) return
    void run(api.setCoopDividendYear(
      holding.symbol, lastDayOfMonth(form.month), { rate_percent: Number(form.rate), pay_date: form.pays }, portfolioId,
    ))
  }

  const remove = (r: DividendRoundDTO) => {
    if (!window.confirm(`ลบอัตราของปีบัญชีที่สิ้นสุด ${westernDay(r.ex_date)} หรือไม่?`)) return
    void run(api.removeCoopDividendYear(holding.symbol, r.coop_year!.year_end, portfolioId))
  }

  return (
    <div className="mt-3 border-t border-sky-100 pt-2">
      <div className="flex flex-wrap items-center justify-between gap-x-3">
        <span className="font-mono font-extrabold text-slate-900">{holding.symbol}</span>
        {!form && (
          <button
            type="button"
            className={LINK}
            onClick={() => setForm({ month: nextYearEnd(years).slice(0, 7), rate: '', pays: '', isNew: true })}
          >
            เพิ่มปีบัญชี
          </button>
        )}
      </div>
      {lacksCurrentYear(years) && <p className="text-xs text-amber-800">ปีบัญชีปัจจุบันยังไม่มีอัตราปันผล</p>}
      {error && <div role="alert" className="mt-1 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-900">{error}</div>}
      <ul className="divide-y divide-sky-100/70">
        {years.map((r) => (
          <li key={r.ex_date} className="flex flex-wrap items-center gap-x-4 gap-y-1 py-1.5 text-sm text-slate-700">
            <span>ปีบัญชีสิ้นสุด {westernDay(r.ex_date)}</span>
            <span>อัตรา {r.coop_year!.rate_percent}%</span>
            <span>{r.status === 'upcoming' ? 'คาดว่าจ่าย' : 'จ่าย'} {westernDay(r.pay_date ?? '')}</span>
            <span className="font-semibold text-slate-900">
              {r.status === 'upcoming' ? 'ประมาณการ' : 'รับแล้ว'} <span className="font-mono">{formatTHB(r.net_thb)}</span>
            </span>
            {r.status === 'upcoming' && (
              <span className="ml-auto flex gap-3">
                <button
                  type="button"
                  className={LINK}
                  disabled={saving}
                  aria-label={`แก้ปีบัญชีสิ้นสุด ${westernDay(r.ex_date)}`}
                  onClick={() => setForm({
                    month: r.coop_year!.year_end.slice(0, 7),
                    rate: String(r.coop_year!.rate_percent),
                    pays: r.coop_year!.pay_date,
                    isNew: false,
                  })}
                >
                  แก้
                </button>
                <button type="button" className={LINK} disabled={saving} aria-label={`ลบปีบัญชีสิ้นสุด ${westernDay(r.ex_date)}`} onClick={() => remove(r)}>
                  ลบ
                </button>
              </span>
            )}
          </li>
        ))}
      </ul>
      {form && (
        <form onSubmit={save} className="mt-2 flex flex-wrap items-end gap-3 text-xs font-semibold text-slate-700">
          <label>
            เดือนสิ้นปีบัญชี
            <input type="month" required disabled={!form.isNew} value={form.month} onChange={(e) => setForm({ ...form, month: e.target.value })} className={FIELD} />
          </label>
          <label>
            อัตราปันผล (%)
            <input type="number" required min="0.01" max="100" step="any" value={form.rate} onChange={(e) => setForm({ ...form, rate: e.target.value })} className={`${FIELD} w-28 font-mono`} />
          </label>
          <label>
            วันที่คาดว่าจ่าย
            <input type="date" required value={form.pays} onChange={(e) => setForm({ ...form, pays: e.target.value })} className={FIELD} />
          </label>
          <button type="submit" disabled={saving} className="min-h-10 rounded-xl bg-flow-blue px-4 text-sm font-bold text-white hover:bg-sky-600 disabled:opacity-50">
            {saving ? 'กำลังบันทึก...' : 'บันทึก'}
          </button>
          <button type="button" className={LINK} onClick={() => { setForm(null); setError(null) }}>ยกเลิก</button>
        </form>
      )}
    </div>
  )
}
