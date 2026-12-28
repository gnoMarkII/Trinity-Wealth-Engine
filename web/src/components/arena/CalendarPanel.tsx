import { useEffect, useState } from 'react'
import { api } from '../../api/client'
import type { ArenaCalendarDTO } from '../../api/types'
import { longDay, monthName, weekdayOf } from '../../lib/yearlyReport'
import Button from '../ui/Button'
import { CARD, lookOf } from './arenaLabels'
import { moveMonth, tellDay, type CalendarDay } from './calendar'

const WEEKDAYS = ['จ', 'อ', 'พ', 'พฤ', 'ศ', 'ส', 'อา']

function DayCell({ day, isToday }: { day: CalendarDay; isToday: boolean }) {
  const told = tellDay(day)
  const look = day.keep_on
    ? 'bg-emerald-100 text-emerald-950 dark:bg-emerald-400/25 dark:text-emerald-50'
    : day.market_open
      ? 'text-slate-800 dark:text-slate-100'
      : 'bg-slate-100 text-slate-500 dark:bg-white/5 dark:text-slate-400'
  return (
    <td className="p-0.5" title={told || undefined} aria-current={isToday ? 'date' : undefined}>
      <div className={`relative flex h-12 flex-col items-center rounded-lg pt-1 tabular-nums ${look} ${isToday ? 'ring-2 ring-inset ring-sky-600 dark:ring-sky-300' : ''}`}>
        <span className="font-semibold">{Number(day.day.slice(8))}</span>
        <span aria-hidden="true" className="text-sm leading-tight">
          {day.starts_round && '🏁'}{day.ends_round && '🏆'}{day.events > 0 && !day.starts_round && !day.ends_round && '⚡'}
        </span>
        {told && <span className="sr-only">{told}</span>}
      </div>
    </td>
  )
}

/** When rounds begin and end, and when the app has to be on for them. */
export default function CalendarPanel({ version }: { version: string }) {
  const [month, setMonth] = useState<string | undefined>(undefined)
  const [shown, setShown] = useState<ArenaCalendarDTO | null>(null)
  const [failed, setFailed] = useState(false)
  const [tries, setTries] = useState(0)
  useEffect(() => {
    let cancelled = false
    api
      .getArenaCalendar(month)
      .then((found) => {
        if (cancelled) return
        setShown(found)
        setFailed(false)
      })
      .catch(() => !cancelled && setFailed(true))
    return () => {
      cancelled = true
    }
  }, [month, version, tries])

  if (!shown) {
    return failed ? (
      <div role="alert" className={`${CARD} text-xs text-slate-700 dark:text-slate-200`}>
        <p>โหลดปฏิทินไม่สำเร็จ</p>
        <Button className="mt-2" size="sm" variant="secondary" onClick={() => setTries((n) => n + 1)}>ลองใหม่</Button>
      </div>
    ) : <p className="text-xs text-slate-600 dark:text-slate-300">กำลังโหลดปฏิทิน...</p>
  }

  const cells: (CalendarDay | null)[] = [...Array<null>(weekdayOf(`${shown.month}-01`)).fill(null), ...shown.days]
  const weeks = Array.from({ length: Math.ceil(cells.length / 7) }, (_, i) => cells.slice(i * 7, i * 7 + 7))
  const start = shown.days.find((d) => d.starts_round)
  const end = shown.days.find((d) => d.ends_round)
  const name = shown.round_number ? `รอบที่ ${shown.round_number}` : shown.is_plan ? 'ถ้าเริ่มแข่ง' : 'รอบนี้'
  return (
    <section aria-label="ปฏิทิน" className={`${CARD} text-xs text-slate-700 dark:text-slate-200`}>
      <div className="flex items-center justify-between gap-2">
        <Button size="sm" variant="secondary" aria-label="เดือนก่อน" onClick={() => setMonth(moveMonth(shown.month, -1))}>‹</Button>
        <h2 className="text-sm font-bold text-slate-900 dark:text-white">{monthName(shown.month)} {shown.month.slice(0, 4)}</h2>
        <Button size="sm" variant="secondary" aria-label="เดือนถัดไป" onClick={() => setMonth(moveMonth(shown.month, 1))}>›</Button>
      </div>
      {failed && <p role="alert" className="mt-2 font-semibold text-rose-800 dark:text-rose-200">โหลดเดือนนี้ไม่สำเร็จ กำลังแสดงเดือนเดิม</p>}
      <table className="mt-2 w-full table-fixed text-center">
        <thead>
          <tr>{WEEKDAYS.map((d) => <th key={d} scope="col" className="pb-1 font-semibold">{d}</th>)}</tr>
        </thead>
        <tbody>
          {weeks.map((week, i) => (
            <tr key={i}>{week.map((day, n) => day ? <DayCell key={day.day} day={day} isToday={day.day === shown.today} /> : <td key={n} aria-hidden="true" />)}</tr>
          ))}
        </tbody>
      </table>
      <p className="mt-2">
        {start
          ? `${name}: ${longDay(start.day)}${end ? ` ถึง ${longDay(end.day)}` : ''}${shown.champion ? ` · แชมป์ ${lookOf(shown.champion).short}` : ''}`
          : 'เดือนนี้ไม่มีรอบแข่ง'}
      </p>
      <ul className="mt-2 flex flex-wrap gap-x-3 gap-y-1">
        <li><span aria-hidden="true" className="mr-1 inline-block h-3 w-3 rounded bg-emerald-200 align-middle dark:bg-emerald-400/50" />เปิดแอปไว้สักครั้ง เพื่อให้ทันราคาเปิดวันแรก</li>
        <li><span aria-hidden="true">🏁</span> เริ่มรอบ</li>
        <li><span aria-hidden="true">🏆</span> วันสุดท้าย ผลมาเช้าวันถัดไป</li>
        <li><span aria-hidden="true">⚡</span> มีเหตุการณ์</li>
        <li><span aria-hidden="true" className="mr-1 inline-block h-3 w-3 rounded bg-slate-200 align-middle dark:bg-white/20" />ตลาดหุ้นสหรัฐปิด</li>
      </ul>
    </section>
  )
}
