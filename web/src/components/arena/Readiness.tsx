import { useState } from 'react'
import { api, ApiError } from '../../api/client'
import type { ArenaReadinessDTO, ArenaReadyItemDTO } from '../../api/types'
import { westernDayTime } from '../../lib/dateFormat'
import Button from '../ui/Button'
import { foundText, PARTS, STATES } from './readyLabels'

const TONE: Record<ArenaReadyItemDTO['state'], string> = {
  ready: 'text-emerald-700 dark:text-emerald-300',
  old: 'text-amber-800 dark:text-amber-200',
  partial: 'text-amber-800 dark:text-amber-200',
  missing: 'text-rose-700 dark:text-rose-300',
}

/** What the contestants will decide on. When something is lacking the round waits here for the user. */
export default function Readiness({ readiness, onDone }: { readiness: ArenaReadinessDTO; onDone: () => void }) {
  const [sending, setSending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const { step, items, waiting, asked } = readiness

  const send = async (fetchAgain: ArenaReadyItemDTO['what'] | null) => {
    setSending(true)
    setError(null)
    try {
      await api.seeToArenaData({ step, fetch_again: fetchAgain })
      onDone()
    } catch (exc) {
      setError(exc instanceof ApiError && exc.status === 409 ? exc.message : 'สั่งไม่สำเร็จ ลองใหม่อีกครั้ง')
    } finally {
      setSending(false)
    }
  }

  return (
    <section aria-label="ความพร้อมของข้อมูล" className="mt-3 border-t border-slate-200 pt-3 dark:border-white/15">
      <h3 className="font-bold text-slate-900 dark:text-white">ความพร้อมของข้อมูล</h3>
      <p className="text-[11px] text-slate-500 dark:text-slate-400">ตรวจเมื่อ {westernDayTime(readiness.checked_at)}</p>
      <ul className="mt-2 space-y-2">
        {items.map((item) => (
          <li key={item.what} className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
            <p className="min-w-0 flex-1 basis-52">
              <strong>{PARTS[item.what]}</strong> <strong className={TONE[item.state]}>{STATES[item.state]}</strong>
              <span className="block break-words text-slate-600 dark:text-slate-300">{foundText(item)}</span>
            </p>
            {waiting && !asked && item.state !== 'ready' && (
              <Button size="sm" variant="secondary" disabled={sending} aria-label={`ดึง${PARTS[item.what]}ใหม่`} onClick={() => void send(item.what)}>ดึงใหม่</Button>
            )}
          </li>
        ))}
      </ul>
      {asked && <p role="status" className="mt-3 font-semibold">รับคำสั่งแล้ว กำลังทำงาน รายงานเศรษฐกิจอาจใช้เวลาหลายนาที</p>}
      {waiting && !asked && (
        <div className="mt-3">
          <Button size="sm" disabled={sending || !readiness.can_go_on} onClick={() => void send(null)}>ใช้เท่าที่มี ไปต่อเลย</Button>
          <p className="mt-1.5 text-slate-600 dark:text-slate-300">
            {readiness.can_go_on ? '' : 'ยังไปต่อไม่ได้เพราะไม่มีรายชื่อหุ้น '}
            ระบบลองใหม่เองทุก 30 นาที ถ้าไม่กดอะไรจะไปต่อเองหลัง {westernDayTime(readiness.waits_until)}
          </p>
        </div>
      )}
      {error && <p role="alert" className="mt-2 font-semibold text-rose-700 dark:text-rose-300">{error}</p>}
    </section>
  )
}
