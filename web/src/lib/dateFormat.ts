/** Shared Thai short date formatter (e.g. "20 ธ.ค. 2569") for consistent dates across Equity pages. */

const THAI_SHORT_FORMATTER = new Intl.DateTimeFormat('th-TH', {
  day: 'numeric',
  month: 'short',
  year: 'numeric',
})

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
