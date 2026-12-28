import type { ArenaCalendarDTO } from '../../api/types'

export type CalendarDay = ArenaCalendarDTO['days'][number]

export function moveMonth(month: string, by: number): string {
  const at = Number(month.slice(0, 4)) * 12 + Number(month.slice(5, 7)) - 1 + by
  return `${Math.floor(at / 12)}-${String((at % 12) + 1).padStart(2, '0')}`
}

/** What a day means, in words: the marks alone would say nothing to a screen reader. */
export function tellDay(day: CalendarDay): string {
  return [
    day.starts_round && 'เริ่มรอบ ใช้ราคาเปิดวันนี้',
    day.ends_round && 'วันสุดท้ายของรอบ',
    day.keep_on && 'เปิดแอปไว้',
    day.events > 0 && `เหตุการณ์ ${day.events} เรื่อง`,
    !day.market_open && 'ตลาดหุ้นสหรัฐปิด',
  ].filter(Boolean).join(' · ')
}

export function timeLeft(until: string, now: number): string {
  const minutes = Math.max(0, Math.floor((Date.parse(until) - now) / 60_000))
  const days = Math.floor(minutes / 1440)
  const hours = Math.floor((minutes % 1440) / 60)
  if (days) return `${days} วัน ${hours} ชั่วโมง`
  return hours ? `${hours} ชั่วโมง ${minutes % 60} นาที` : `${minutes} นาที`
}
