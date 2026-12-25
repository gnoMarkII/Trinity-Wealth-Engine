import { useState, type FormEvent } from 'react'
import { api } from '../../api/client'
import type { RuleReadingDTO } from '../../api/types'

const STATE = {
  ok: { label: 'ผ่าน', style: 'border-emerald-200 bg-emerald-50 text-emerald-800' },
  breached: { label: 'หลุดเกณฑ์', style: 'border-rose-200 bg-rose-50 text-rose-700' },
  unchecked: { label: 'ตรวจไม่ได้', style: 'border-amber-200 bg-amber-50 text-amber-800' },
}

function formatValue(value: string, unit: string) {
  const amount = Number(value)
  const text = (n: number) => n.toLocaleString('en-US', { maximumFractionDigits: 2 })
  if (unit === 'PERCENT') return `${text(amount)}%`
  if (Math.abs(amount) >= 1e9) return `${text(amount / 1e9)} พันล้าน ${unit}`
  return `${text(amount)} ${unit}`
}

interface Props {
  ticker: string
  reading: RuleReadingDTO
  onSaved: (readings: RuleReadingDTO[]) => void
}

export function ThesisRuleReading({ ticker, reading, onSaved }: Props) {
  const [open, setOpen] = useState(false)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const isMoney = reading.unit !== 'PERCENT'
  const state = STATE[reading.state]

  const save = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    const text = (name: string) => String(form.get(name) ?? '').trim()
    setSaving(true)
    setError('')
    try {
      const readings = await api.enterThesisFigure(ticker, {
        metric_name: reading.metric_name,
        value: text('value'),
        in_billions: isMoney,
        period: text('period'),
        period_end: text('period_end'),
        source_url: text('source_url'),
      })
      setOpen(false)
      onSaved(readings)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'บันทึกไม่สำเร็จ')
    } finally {
      setSaving(false)
    }
  }

  const input = 'mt-0.5 w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900'
  return (
    <div className="space-y-2 rounded-lg border border-slate-200 bg-white p-2.5 text-xs">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
        <span className={`rounded border px-1.5 py-0.5 font-bold ${state.style}`}>{state.label}</span>
        {reading.value != null && (
          <span className="font-bold text-slate-900">ล่าสุด {formatValue(reading.value, reading.unit)}</span>
        )}
        {reading.period && <span className="text-slate-600">งวด {reading.period} (จบ {reading.period_end})</span>}
        {reading.source_url ? (
          <a href={reading.source_url} target="_blank" rel="noreferrer" className="text-sky-700 underline">
            {reading.source}
          </a>
        ) : (
          reading.source && <span className="text-slate-500">{reading.source}</span>
        )}
      </div>
      {reading.state === 'unchecked' && (
        <p className="text-slate-600">{reading.note || 'ยังไม่มีตัวเลขมาเทียบเกณฑ์นี้'}</p>
      )}
      {reading.can_enter && !open && (
        <button type="button" onClick={() => setOpen(true)} className="font-semibold text-sky-700 hover:underline">
          กรอกตัวเลขไตรมาสใหม่
        </button>
      )}
      {open && (
        <form onSubmit={save} className="grid grid-cols-2 gap-2">
          <label>
            {isMoney ? `ค่า (พันล้าน ${reading.unit})` : 'ค่า (%)'}
            <input name="value" type="number" step="any" required className={input} />
          </label>
          <label>
            งวด
            <input name="period" required maxLength={20} placeholder="FY27 Q1" className={input} />
          </label>
          <label>
            วันจบงวด
            <input name="period_end" type="date" required className={input} />
          </label>
          <label>
            ลิงก์แหล่งที่มา
            <input name="source_url" type="url" required placeholder="https://" className={input} />
          </label>
          {error && <p role="alert" className="col-span-2 text-rose-700">{error}</p>}
          <div className="col-span-2 flex gap-3">
            <button type="submit" disabled={saving} className="rounded-lg bg-sky-700 px-3 py-1.5 font-semibold text-white disabled:opacity-50">
              {saving ? 'กำลังบันทึก…' : 'บันทึก'}
            </button>
            <button type="button" onClick={() => setOpen(false)} className="text-slate-600">
              ยกเลิก
            </button>
          </div>
        </form>
      )}
    </div>
  )
}
