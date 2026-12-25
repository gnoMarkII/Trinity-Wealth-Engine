import { describe, expect, it } from 'vitest'
import { formatThaiShortDate, localDateKey } from './dateFormat'

describe('formatThaiShortDate', () => {
  it('formats valid ISO dates into consistent Thai short format', () => {
    const formatted = formatThaiShortDate('2026-12-20T09:00:00Z')
    expect(formatted).toContain('20')
    expect(formatted).toContain('ธ.ค.')
    expect(formatted).toContain('2569')
  })

  it('handles empty or invalid values safely', () => {
    expect(formatThaiShortDate(null)).toBe('N/A')
    expect(formatThaiShortDate('')).toBe('N/A')
    expect(formatThaiShortDate('not-a-date')).toBe('not-a-date')
  })
})

describe('localDateKey', () => {
  it('keeps the local day from just after midnight to just before the next', () => {
    expect(localDateKey(new Date(2026, 11, 25, 0, 5))).toBe('2026-12-25')
    expect(localDateKey(new Date(2026, 11, 25, 6, 30))).toBe('2026-12-25')
    expect(localDateKey(new Date(2026, 11, 25, 23, 55))).toBe('2026-12-25')
    expect(localDateKey(new Date(2027, 0, 3, 6, 30))).toBe('2027-01-03')
  })
})
