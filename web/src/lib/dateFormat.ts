/** Shared Thai short date formatter (e.g. "20 ธ.ค. 2569") for consistent dates across Equity pages. */
import { longDay } from './yearlyReport'

const THAI_SHORT_FORMATTER = new Intl.DateTimeFormat('th-TH', {
  day: 'numeric',
  month: 'short',
  year: 'numeric',
})

const RECORDED = /^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}.*)?$/

/**
 * "20 ธ.ค. 2026" for the Portfolio page, where years follow the trade confirmations.
 *
 * Takes a plain day or a moment, shown on the user's clock; anything else comes back as it is.
 */
export function westernDay(value: string): string {
  if (!RECORDED.test(value)) return value
  return longDay(value.length === 10 ? value : localDateKey(new Date(value)))
}

/** As westernDay, with the time when there is one. */
export function westernDayTime(value: string): string {
  if (!RECORDED.test(value) || value.length === 10) return westernDay(value)
  const at = new Date(value)
  const pad = (part: number) => String(part).padStart(2, '0')
  return `${westernDay(value)} ${pad(at.getHours())}:${pad(at.getMinutes())}`
}

/** YYYY-MM-DD of the day on the user's clock; toISOString() gives yesterday before 07:00 in Thailand. */
export function localDateKey(date: Date = new Date()): string {
  const pad = (value: number) => String(value).padStart(2, '0')
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`
}

/** Day and month only (e.g. "25 ธ.ค."), for a date close to today. */
export function thaiDayMonth(value: string): string {
  return new Date(value).toLocaleDateString('th-TH', { day: 'numeric', month: 'short' })
}

export function formatThaiShortDate(value?: string | Date | null): string {
  if (!value) return 'N/A'
  const date = value instanceof Date ? value : new Date(value)
  if (Number.isNaN(date.getTime())) {
    return typeof value === 'string' ? value : 'N/A'
  }
  return THAI_SHORT_FORMATTER.format(date)
}
