import { useEffect, useState, type FormEvent } from 'react'
import { api } from '../../api/client'
import type { AiBudgetDTO, AiCostLineDTO, AiCostsDTO } from '../../api/types'
import { announceAiBudget } from '../../hooks/useAiBudget'
import { westernDay } from '../../lib/dateFormat'
import Button from '../ui/Button'
import { TopLoadingRibbon } from '../ui/FlowSkeleton'

const MONTH = new Intl.DateTimeFormat('th-TH-u-ca-gregory', { month: 'long', year: 'numeric', timeZone: 'UTC' })
const monthName = (month: string) => MONTH.format(new Date(`${month}-01T00:00:00Z`))

function usd(value: number): string {
  if (value > 0 && value < 0.01) return 'ไม่ถึง $0.01'
  return `$${value.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
}

const LEVELS: Record<AiBudgetDTO['level'], { bar: string; note?: string; box?: string }> = {
  none: { bar: '' },
  ok: { bar: 'bg-emerald-500' },
  near: { bar: 'bg-amber-400', note: 'ใกล้เต็มงบเดือนนี้แล้ว', box: 'border-amber-200 bg-amber-50 text-amber-900' },
  over: { bar: 'bg-rose-500', note: 'ใช้ครบงบเดือนนี้แล้ว AI ยังทำงานต่อ เพราะงบนี้มีไว้เตือนเท่านั้น', box: 'border-rose-200 bg-rose-50 text-rose-800' },
}

function Budget({ budget, onChanged }: { budget: AiBudgetDTO; onChanged: (budget: AiBudgetDTO) => void }) {
  const [editing, setEditing] = useState(false)
  const [value, setValue] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const level = LEVELS[budget.level]

  const save = async (amount: number | null) => {
    setBusy(true)
    setError('')
    try {
      onChanged(await api.setAiBudget(amount))
      setEditing(false)
    } catch {
      setError('บันทึกงบไม่สำเร็จ ลองอีกครั้ง')
    } finally {
      setBusy(false)
    }
  }
  const submit = (event: FormEvent) => {
    event.preventDefault()
    const amount = Number(value)
    if (!/^\d+(\.\d{1,2})?$/.test(value.trim()) || amount <= 0 || amount > 10_000) {
      setError('ใส่ตัวเลขมากกว่า 0 แต่ไม่เกิน 10,000 ทศนิยมไม่เกิน 2 ตำแหน่ง')
      return
    }
    void save(amount)
  }

  if (editing) {
    return (
      <form onSubmit={submit} noValidate className="space-y-2">
        <label htmlFor="ai-budget" className="block text-xs font-semibold text-slate-700">งบต่อเดือน (ดอลลาร์)</label>
        <div className="flex flex-wrap items-center gap-2">
          <input
            id="ai-budget" type="text" inputMode="decimal" autoFocus autoComplete="off" value={value}
            onChange={(event) => setValue(event.target.value)}
            aria-invalid={error !== ''} aria-describedby={error ? 'ai-budget-error' : undefined}
            className="w-28 rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-sm tabular-nums text-slate-900 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
          />
          <Button type="submit" size="sm" disabled={busy}>บันทึก</Button>
          <Button type="button" size="sm" variant="ghost" disabled={busy} onClick={() => setEditing(false)}>ยกเลิก</Button>
          {budget.usd !== null && (
            <Button type="button" size="sm" variant="ghost" disabled={busy} onClick={() => void save(null)}>เลิกใช้งบ</Button>
          )}
        </div>
        {error && <p id="ai-budget-error" role="alert" className="text-xs font-semibold text-rose-800">{error}</p>}
      </form>
    )
  }
  const edit = () => {
    setValue(budget.usd === null ? '' : String(budget.usd))
    setError('')
    setEditing(true)
  }
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1">
        <p className="text-sm text-slate-800">
          {budget.usd === null ? 'ยังไม่ได้ตั้งงบต่อเดือน' : <>งบเดือนนี้ {usd(budget.usd)} ใช้ไป <strong>{budget.used_pct}%</strong></>}
        </p>
        <Button type="button" size="sm" variant="secondary" onClick={edit}>{budget.usd === null ? 'ตั้งงบ' : 'แก้งบ'}</Button>
      </div>
      {budget.used_pct !== null && (
        <div aria-hidden="true" className="h-2 overflow-hidden rounded-full bg-slate-200">
          <div className={`h-full rounded-full ${level.bar}`} style={{ width: `${Math.min(budget.used_pct, 100)}%` }} />
        </div>
      )}
      {level.note && <p role="status" className={`rounded-xl border px-3 py-2 text-xs font-semibold ${level.box}`}>{level.note}</p>}
    </div>
  )
}

function Days({ month, days }: { month: string; days: AiCostLineDTO[] }) {
  const count = new Date(Date.UTC(Number(month.slice(0, 4)), Number(month.slice(5)), 0)).getUTCDate()
  const byDay = new Map(days.map((day) => [Number(day.name.slice(8)), day]))
  const most = days.reduce((a, b) => (b.cost > a.cost ? b : a))
  if (most.cost === 0) return null
  const height = (value: number) => `${(value / most.cost) * 100}%`
  return (
    <section>
      <h2 className="mb-2 text-sm font-bold text-slate-900">รายวัน</h2>
      <div className="rounded-2xl border border-edge bg-white px-4 py-3.5">
        <div role="img" aria-label={`ค่า AI รายวัน สูงสุดวันที่ ${westernDay(most.name)} ${usd(most.cost)}`} className="flex h-24 items-end gap-[2px]">
          {Array.from({ length: count }, (_, index) => {
            const day = byDay.get(index + 1)
            const label = `${index + 1}: ${day ? `${usd(day.cost)} (ใช้จริง ${usd(day.real)} ทดลอง ${usd(day.trial)})` : 'ไม่ได้ใช้'}`
            return (
              <span key={index} title={`วันที่ ${label}`} className="flex h-full min-w-0 flex-1 flex-col justify-end border-b border-slate-200">
                {day && day.trial > 0 && <span className="min-h-[2px] rounded-t-sm bg-amber-400" style={{ height: height(day.trial) }} />}
                {day && day.real > 0 && <span className={`min-h-[2px] bg-sky-600 ${day.trial > 0 ? '' : 'rounded-t-sm'}`} style={{ height: height(day.real) }} />}
              </span>
            )
          })}
        </div>
        <div aria-hidden="true" className="mt-1 flex justify-between text-[11px] tabular-nums text-slate-600"><span>1</span><span>{count}</span></div>
        <p className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-700">
          <span className="flex items-center gap-1.5"><span aria-hidden="true" className="h-2.5 w-2.5 rounded-sm bg-sky-600" />ใช้จริง</span>
          <span className="flex items-center gap-1.5"><span aria-hidden="true" className="h-2.5 w-2.5 rounded-sm bg-amber-400" />ทดลอง</span>
          <span>สูงสุด {usd(most.cost)} เมื่อ {westernDay(most.name)}</span>
        </p>
      </div>
    </section>
  )
}

function Lines({ title, lines }: { title: string; lines: AiCostLineDTO[] }) {
  return (
    <section className="min-w-0">
      <h2 className="mb-2 text-sm font-bold text-slate-900">{title}</h2>
      <ul className="divide-y divide-slate-100 rounded-2xl border border-edge bg-white">
        {lines.map((line) => (
          <li key={line.name} className="flex items-baseline justify-between gap-4 px-4 py-3 text-sm text-slate-800">
            <span className="min-w-0">
              <span className="break-words font-semibold">{line.name}</span>
              <span className="block text-xs text-slate-600">
                {line.calls.toLocaleString('th-TH')} ครั้ง
                {line.real > 0 && line.trial > 0 && ` ทดลอง ${usd(line.trial)}`}
                {line.real === 0 && line.trial > 0 && ' ทดลองทั้งหมด'}
              </span>
            </span>
            <span className="shrink-0 text-right font-bold tabular-nums text-slate-900">
              {line.unpriced_calls === line.calls ? 'ไม่รู้ราคา' : usd(line.cost)}
              {line.unpriced_calls > 0 && line.unpriced_calls < line.calls && (
                <span className="block text-xs font-normal text-slate-600">ไม่รู้ราคาอีก {line.unpriced_calls} ครั้ง</span>
              )}
            </span>
          </li>
        ))}
      </ul>
    </section>
  )
}

export default function AiCostPanel() {
  const [month, setMonth] = useState<string | undefined>()
  const [data, setData] = useState<AiCostsDTO | null>(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    let cancelled = false
    api.getAiCosts(month).then(
      (result) => {
        if (cancelled) return
        setData(result)
        setFailed(false)
      },
      () => { if (!cancelled) setFailed(true) },
    )
    return () => { cancelled = true }
  }, [month])

  if (failed) {
    return (
      <p role="alert" className="rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs font-semibold text-rose-800">
        โหลดค่า AI ไม่สำเร็จ
      </p>
    )
  }
  if (!data) return <TopLoadingRibbon label="กำลังโหลดค่า AI..." />

  const { total, budget } = data
  const place = data.months.indexOf(data.month)
  const older = data.months[place + 1]
  const newer = place > 0 ? data.months[place - 1] : undefined
  const changed = (next: AiBudgetDTO) => {
    setData({ ...data, budget: next })
    announceAiBudget(next)
  }
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-base font-bold text-slate-900">{monthName(data.month)}</h2>
        {data.months.length > 1 && (
          <div className="flex gap-2">
            <Button type="button" size="sm" variant="secondary" disabled={!older} onClick={() => setMonth(older)}>เดือนก่อน</Button>
            <Button type="button" size="sm" variant="secondary" disabled={!newer} onClick={() => setMonth(newer)}>เดือนถัดไป</Button>
          </div>
        )}
      </div>

      <div className="space-y-3 rounded-2xl border border-edge bg-white px-4 py-3.5">
        <div>
          <p className="text-xs font-semibold text-slate-700">ใช้ไปโดยประมาณ</p>
          <p className="mt-0.5 text-3xl font-bold tabular-nums text-slate-900">
            {usd(total.cost)}
            {data.thb_per_usd !== null && total.cost >= 0.01 && (
              <span className="ml-2 text-base font-semibold text-slate-700">
                ราว {(total.cost * data.thb_per_usd).toLocaleString('th-TH', { maximumFractionDigits: total.cost < 1 ? 1 : 0 })} บาท
              </span>
            )}
          </p>
          <p className="mt-1 text-xs text-slate-700">
            ใช้จริง {usd(total.real)} และทดลอง {usd(total.trial)} จากการถาม AI {total.calls.toLocaleString('th-TH')} ครั้ง
          </p>
        </div>
        {budget && <Budget budget={budget} onChanged={changed} />}
      </div>

      {total.unpriced_calls > 0 && (
        <p className="rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-xs font-semibold text-amber-900">
          ยอดจริงอาจสูงกว่านี้ มี {total.unpriced_calls.toLocaleString('th-TH')} ครั้งที่ไม่รู้ราคาหรือจำนวน token
        </p>
      )}
      {data.unreadable_lines > 0 && (
        <p className="rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-xs font-semibold text-amber-900">
          ยอดจริงอาจสูงกว่านี้ มีบันทึก {data.unreadable_lines.toLocaleString('th-TH')} รายการที่อ่านไม่ได้
        </p>
      )}
      {data.prices_are_old && (
        <p className="rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-xs font-semibold text-amber-900">
          ไม่ได้ตรวจราคามานานกว่า 90 วัน ราคาอาจเปลี่ยนไปแล้ว
        </p>
      )}

      {total.calls === 0 ? (
        <p className="text-sm text-slate-700">ยังไม่มีการใช้ AI ในเดือนนี้</p>
      ) : (
        <>
          <Days month={data.month} days={data.by_day} />
          <div className="grid gap-5 lg:grid-cols-2">
            <Lines title="ตามงาน" lines={data.by_task} />
            <Lines title="ตามรุ่น AI" lines={data.by_model} />
          </div>
        </>
      )}

      <p className="max-w-2xl text-xs text-slate-600">
        ยอดนี้คิดจากราคาของ Google ที่ตรวจเมื่อ {westernDay(data.prices_checked_on)} ไม่ใช่บิล และไม่รวมภาษี
        {data.counted_since && ` เริ่มจดเมื่อ ${westernDay(data.counted_since)} การใช้ก่อนหน้านั้นไม่อยู่ในยอด`} ดูบิลจริงได้ใน Google AI Studio
      </p>
    </div>
  )
}
