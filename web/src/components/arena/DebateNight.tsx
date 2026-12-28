import { useEffect, useMemo, useState } from 'react'
import { api } from '../../api/client'
import type { ArenaTalkDTO } from '../../api/types'
import { longDay } from '../../lib/yearlyReport'
import Button from '../ui/Button'
import { CARD, lookOf } from './arenaLabels'
import Cites from './Cites'
import { debateLines, type DebateLine } from './debateLines'

const STANCE = { for: 'น่าถือ', against: 'ไม่น่าถือ' }

function Line({ line }: { line: DebateLine }) {
  return (
    <>
      <p className="font-bold" style={{ color: lookOf(line.speaker).ink }}>
        {lookOf(line.speaker).short}
        <span className="font-semibold text-slate-600 dark:text-slate-300">
          {line.symbol ? ` · ${line.symbol}` : ' · สรุป'}{line.stance && ` · ${STANCE[line.stance]}`}
        </span>
      </p>
      <p className="mt-0.5 whitespace-pre-line text-slate-800 dark:text-slate-100">{line.text}</p>
      <Cites cites={line.cites} />
    </>
  )
}

/** The evening on which the AI contestants argued before choosing, one speaker at a time. */
export default function DebateNight({ round, onSpeak }: { round: number; onSpeak: (line: DebateLine | null) => void }) {
  const [talk, setTalk] = useState<ArenaTalkDTO | null>(null)
  const [failed, setFailed] = useState(false)
  const [attempt, setAttempt] = useState(0)
  const [step, setStep] = useState<number | null>(null)

  useEffect(() => {
    let cancelled = false
    api
      .getArenaTalk(round)
      .then((found) => !cancelled && (setTalk(found), setFailed(false)))
      .catch(() => !cancelled && setFailed(true))
    return () => {
      cancelled = true
    }
  }, [round, attempt])

  const lines = useMemo(() => (talk ? debateLines(talk) : []), [talk])
  const line = step == null ? undefined : lines[step]
  const go = (next: number | null) => {
    setStep(next)
    onSpeak(next == null ? null : (lines[next] ?? null))
  }

  return (
    <section aria-label="คืนถก" className={`${CARD} text-xs text-slate-700 dark:text-slate-200`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-bold text-slate-900 dark:text-white">คืนถกก่อนเลือกหุ้น รอบที่ {round}</h2>
        {talk && step == null && <Button size="sm" onClick={() => go(0)}>ดูคืนถก</Button>}
        {line && <Button size="sm" variant="ghost" onClick={() => go(null)}>ปิด</Button>}
      </div>
      {failed && (
        <p role="alert" className="mt-2 text-rose-800 dark:text-rose-300">
          โหลดวงถกไม่สำเร็จ <Button size="sm" variant="secondary" onClick={() => setAttempt((n) => n + 1)}>ลองใหม่</Button>
        </p>
      )}
      {talk && !line && (
        <p className="mt-1">
          {talk.stocks.length > 0 ? `ถกกันเรื่อง ${talk.stocks.map((s) => s.symbol).join(', ')}` : 'รอบนี้ไม่มีวงถก ดูได้แค่ผลการตัดสินใจ'}
        </p>
      )}
      {line && step != null && (
        <div className="mt-3">
          <div aria-live="polite" className="min-h-24 rounded-xl bg-slate-50 dark:bg-white/10 px-4 py-3 text-sm">
            <Line line={line} />
          </div>
          <div className="mt-2 flex items-center gap-2">
            <Button size="sm" variant="secondary" disabled={step === 0} onClick={() => go(step - 1)}>ก่อนหน้า</Button>
            <Button size="sm" disabled={step === lines.length - 1} onClick={() => go(step + 1)}>ถัดไป</Button>
            <span className="tabular-nums text-slate-500 dark:text-slate-400">{step + 1} จาก {lines.length}</span>
          </div>
        </div>
      )}
      {talk && (
        // Over the city only the speaker's words stay while they argue
        <div className={line ? 'dark:hidden' : ''}>
          {talk.overlap_before_pct != null && talk.overlap_after_pct != null && (
            <p className="mt-3">
              พอร์ตของ AI ซ้ำกันเฉลี่ย {talk.overlap_before_pct.toFixed(0)}% ก่อนถก และ {talk.overlap_after_pct.toFixed(0)}% หลังถก
              {talk.too_alike && <span className="font-semibold text-amber-800 dark:text-amber-300"> คล้ายกันเกินไป ผลจึงบอกได้น้อยว่าแนวคิดไหนเก่งกว่า</span>}
            </p>
          )}
          <p className="mt-1 text-slate-500 dark:text-slate-400">
            {talk.economy_report_on ? `ใช้รายงานเศรษฐกิจวันที่ ${longDay(talk.economy_report_on)}` : 'ไม่มีรายงานเศรษฐกิจที่ใหม่พอ ใช้แค่ตัวเลขเศรษฐกิจ'}
          </p>
          <details className="mt-3">
            <summary className="cursor-pointer font-semibold text-slate-800 dark:text-slate-100">อ่านทั้งหมด</summary>
            <ol className="mt-2 space-y-3">{lines.map((l) => <li key={`${l.speaker}${l.symbol}`}><Line line={l} /></li>)}</ol>
          </details>
        </div>
      )}
    </section>
  )
}
