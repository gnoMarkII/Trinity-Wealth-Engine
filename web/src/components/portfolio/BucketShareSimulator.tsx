import { useState } from 'react'
import { api } from '../../api/client'
import type { BucketAllocationSummaryDTO } from '../../api/types'
import { useDebouncedRequest } from '../../hooks/useDebouncedRequest'
import { FULL, moveShare, splitInProportion } from '../../lib/bucketShares'
import { formatTHB } from '../../utils/formatters'

interface Props {
  portfolioId: string
  /** Buckets with money sorted into them; holdings in no bucket are left out. */
  buckets: BucketAllocationSummaryDTO[]
  colorOf: (bucketId: string) => string
}

const percent = (hundredths: number) => `${(hundredths / 100).toFixed(1)}%`

/** Lets the reader drag bucket shares and see the baht to move. Nothing is saved. */
export default function BucketShareSimulator({ portfolioId, buckets, colorOf }: Props) {
  const [open, setOpen] = useState(false)
  const [shares, setShares] = useState<number[] | null>(null)
  // The shares before the current slider was moved, so that dragging it back brings the others back too.
  const [moving, setMoving] = useState<{ index: number; from: number[] } | null>(null)

  const today = splitInProportion(buckets.map((b) => b.actual_value_thb), FULL)
  const targets = buckets.map((b) => Math.round(b.target_percent * 100))
  const hasFullTargets = targets.reduce((a, b) => a + b, 0) === FULL
  const current = shares ?? today

  const key = open && shares ? JSON.stringify([portfolioId, shares, buckets.map((b) => b.actual_value_thb)]) : null
  const { result, pending, failed } = useDebouncedRequest(key, () =>
    api.simulateBucketShares(
      { shares: buckets.map((b, i) => ({ bucket_id: b.bucket_id, share_pct: (current[i] ?? 0) / 100 })) },
      portfolioId,
    ),
  )
  const reset = (next: number[] | null) => {
    setShares(next)
    setMoving(null)
  }
  const move = (index: number, value: number) => {
    const from = moving?.index === index ? moving.from : current
    if (moving?.index !== index) setMoving({ index, from })
    setShares(moveShare(from, index, value, today))
  }
  const changeOf = new Map(result?.buckets.map((b) => [b.bucket_id, b.change_thb]))
  const [moveIn, moveOut] = result?.pvd === 'only' ? ['สับเปลี่ยนเข้า', 'สับเปลี่ยนออก'] : ['ซื้อเพิ่ม', 'ขายออก']

  return (
    <section className="rounded-2xl border border-sky-100 bg-panel shadow-sm">
      <button
        type="button"
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        className="flex w-full cursor-pointer items-center justify-between gap-3 rounded-2xl px-4 py-3.5 text-left hover:bg-sky-50/50 sm:px-6"
      >
        <span>
          <span className="block text-base font-bold text-slate-900">ลองปรับสัดส่วน</span>
          <span className="block text-xs text-slate-600">เลื่อนสัดส่วนแล้วดูว่าต้องย้ายเงินเท่าไร ไม่กระทบพอร์ตจริง</span>
        </span>
        <span className="shrink-0 rounded-full border border-slate-300 bg-white px-3 py-1 text-xs font-bold text-slate-700">{open ? 'ซ่อน' : 'ลองปรับ'}</span>
      </button>

      {open && (
        <div className="space-y-4 border-t border-sky-100 px-4 py-4 sm:px-6">
          <div className="flex flex-wrap gap-2">
            {hasFullTargets && (
              <button
                type="button"
                onClick={() => reset(targets)}
                className="cursor-pointer rounded-xl bg-flow-blue px-3 py-1.5 text-xs font-bold text-white hover:bg-sky-600"
              >
                ปรับให้ตรงเป้าหมาย
              </button>
            )}
            <button
              type="button"
              disabled={!shares}
              onClick={() => reset(null)}
              className="cursor-pointer rounded-xl border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:cursor-default disabled:opacity-40"
            >
              กลับไปสัดส่วนวันนี้
            </button>
          </div>

          <div className="flex h-4 overflow-hidden rounded-full bg-slate-100" aria-hidden="true">
            {buckets.map((b, i) => (
              <div
                key={b.bucket_id}
                className="h-full transition-[width] duration-150"
                style={{ width: `${(current[i] ?? 0) / 100}%`, backgroundColor: colorOf(b.bucket_id) }}
              />
            ))}
          </div>

          <ul className="divide-y divide-sky-50" aria-busy={pending}>
            {buckets.map((b, i) => {
              const change = shares ? changeOf.get(b.bucket_id) : undefined
              return (
                <li key={b.bucket_id} className="grid items-center gap-x-5 gap-y-1 py-2.5 md:grid-cols-[minmax(0,14rem)_minmax(0,1fr)_13rem]">
                  <div className="min-w-0">
                    <div className="flex items-center gap-2 text-sm font-bold text-slate-900">
                      <span className="h-3 w-3 shrink-0 rounded-full" style={{ backgroundColor: colorOf(b.bucket_id) }} aria-hidden="true" />
                      <span className="truncate" title={b.name}>{b.name}</span>
                    </div>
                    <div className="text-[11px] tabular-nums text-slate-600">
                      วันนี้ {percent(today[i] ?? 0)} · เป้า {b.target_percent.toFixed(1)}%
                    </div>
                  </div>
                  <div className="flex items-center gap-3">
                    <input
                      type="range"
                      aria-label={`สัดส่วน ${b.name}`}
                      aria-valuetext={percent(current[i] ?? 0)}
                      min={0}
                      max={100}
                      step={1}
                      value={(current[i] ?? 0) / 100}
                      onChange={(e) => move(i, Number(e.target.value) * 100)}
                      className="h-6 min-w-0 flex-1 cursor-pointer accent-sky-600"
                    />
                    <span className="w-14 text-right font-mono text-sm font-bold tabular-nums text-slate-900">{percent(current[i] ?? 0)}</span>
                  </div>
                  <div className={`text-right text-xs tabular-nums transition-opacity ${pending ? 'opacity-50' : ''}`}>
                    {change === undefined || change === 0 ? (
                      <span className="text-slate-500">ไม่ต้องย้าย</span>
                    ) : (
                      <>
                        <span className={change > 0 ? 'font-semibold text-emerald-700' : 'font-semibold text-amber-800'}>{change > 0 ? moveIn : moveOut}</span>{' '}
                        <span className="font-mono font-bold text-slate-900">{formatTHB(Math.abs(change))}</span>
                      </>
                    )}
                  </div>
                </li>
              )
            })}
          </ul>

          <div className="space-y-1 text-xs text-slate-600" aria-live="polite">
            {failed && <p className="font-semibold text-rose-700">คำนวณไม่สำเร็จ ลองขยับแถบอีกครั้ง</p>}
            {result && (
              <p className="text-sm text-slate-800">
                ย้ายเงินรวม <strong className="font-mono tabular-nums">{formatTHB(result.moved_thb)}</strong> จาก {formatTHB(result.total_thb)}
              </p>
            )}
            {result && result.left_out_thb > 0 && <p>ไม่รวมสินทรัพย์ที่ยังไม่ได้จัดกลุ่ม {formatTHB(result.left_out_thb)}</p>}
            {result?.pvd === 'mixed' && (
              <p className="text-amber-900">มีกองทุนสำรองเลี้ยงชีพรวมอยู่ เงินส่วนนี้สับเปลี่ยนได้ภายในกองทุนเท่านั้น ย้ายไปซื้อสินทรัพย์อื่นไม่ได้</p>
            )}
            <p>ยังไม่รวมค่าธรรมเนียม ภาษี และขั้นต่ำในการซื้อขาย เป็นผลคำนวณ ไม่ใช่คำแนะนำ</p>
          </div>
        </div>
      )}
    </section>
  )
}
