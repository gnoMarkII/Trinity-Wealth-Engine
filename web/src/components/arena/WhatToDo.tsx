import { useEffect, useState } from 'react'
import type { ArenaOverviewDTO } from '../../api/types'
import { longDay } from '../../lib/yearlyReport'
import Button from '../ui/Button'
import { CARD } from './arenaLabels'
import { timeLeft } from './calendar'
import Readiness from './Readiness'

/** One line on what there is to do now, with its button. */
export default function WhatToDo({ arena, busy, onStart, onRun, onChange }: {
  arena: ArenaOverviewDTO
  busy: boolean
  onStart: (kind: 'practice' | 'season') => void
  onRun: () => void
  onChange: () => void
}) {
  const [now, setNow] = useState(Date.now)
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 60_000)
    return () => clearInterval(timer)
  }, [])
  if (!arena.enabled) return null
  const { season, next_start: next } = arena
  const card = `${CARD} text-xs text-slate-700 dark:text-slate-200`
  if (season?.status === 'active') {
    if (season.opening_for) {
      const { readiness } = arena
      return (
        <section aria-label="ต้องทำอะไรตอนนี้" className={card}>
          <h2 className="text-sm font-bold text-slate-900 dark:text-white">{readiness?.waiting ? `รอบที่ ${arena.rounds.length + 1} รอคุณดูข้อมูล` : `กำลังเตรียมรอบที่ ${arena.rounds.length + 1}`}</h2>
          <p className="mt-1">
            {readiness?.waiting ? `ข้อมูลบางส่วนยังไม่พร้อม ผู้แข่งจึงหยุดรอ รอบนี้ใช้ราคาเปิดวันที่ ${longDay(season.opening_for)}` : `ผู้แข่งกำลังเลือกหุ้น ใช้เวลาราว 10 นาที และจะได้ราคาเปิดวันที่ ${longDay(season.opening_for)} เปิดแอปไว้จนกว่าจะเสร็จ`}
          </p>
          {!readiness?.waiting && <Button className="mt-3" size="sm" disabled={busy} onClick={onRun}>เปิดรอบนี้เลย</Button>}
          {readiness && <Readiness key={readiness.step} readiness={readiness} onDone={onChange} />}
        </section>
      )
    }
    return (
      <p className={card}>
        {season.next_round_on
          ? `ตอนนี้ไม่ต้องกดอะไร รอบถัดไปเริ่ม ${longDay(season.next_round_on)} แค่เปิดแอปไว้ในวันสีเขียวของปฏิทิน`
          : 'รอบสุดท้ายของฤดูกาลเริ่มแล้ว ไม่ต้องกดอะไรอีก'}
      </p>
    )
  }
  const atOnce = next.season === next.practice
  return (
    <section aria-label="ต้องทำอะไรตอนนี้" className={card}>
      <h2 className="text-sm font-bold text-slate-900 dark:text-white">เริ่มการแข่งใหม่</h2>
      <p className="mt-1">AI 4 รายที่มีแนวคิดต่างกัน สูตรของเราที่คัดหุ้นคุณภาพดี ราคาไม่แพง ปันผลโต และลิงปาเป้า แข่งกันเดือนละรอบ เทียบกับ SPY และพอร์ตที่สุ่มหุ้นมา</p>
      <p className="mt-2">
        กดได้ทุกเวลา {atOnce ? 'ถ้าเริ่มตอนนี้' : 'รอบซ้อมที่เริ่มตอนนี้'} ผู้แข่งจะได้ราคาเปิดวันที่ <strong>{longDay(next.practice)}</strong> เหลือเวลาอีก {timeLeft(next.press_before, now)}
        {!atOnce && <> ส่วนฤดูกาลจริงจะเริ่ม <strong>{longDay(next.season)}</strong> เพราะเดือนนี้เหลือวันแข่งน้อยเกินไป</>}
      </p>
      <div className="mt-3 flex flex-wrap gap-2">
        <Button size="sm" onClick={() => onStart('season')}>เริ่มฤดูกาลจริง</Button>
        <Button size="sm" variant="secondary" onClick={() => onStart('practice')}>เริ่มรอบซ้อม</Button>
      </div>
    </section>
  )
}
