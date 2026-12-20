/** Shared Thai short date formatter (e.g. "20 ธ.ค. 2569") for consistent dates across Equity pages. */

const THAI_SHORT_FORMATTER = new Intl.DateTimeFormat('th-TH', {
  day: 'numeric',
  month: 'short',
  year: 'numeric',
})

export function formatThaiShortDate(value?: string | Date | null): string {
  if (!value) return 'N/A'
  const date = value instanceof Date ? value : new Date(value)
  if (Number.isNaN(date.getTime())) {
    return typeof value === 'string' ? value : 'N/A'
  }
  return THAI_SHORT_FORMATTER.format(date)
}
