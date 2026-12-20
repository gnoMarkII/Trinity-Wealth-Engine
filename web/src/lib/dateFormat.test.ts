import { describe, expect, it } from 'vitest'
import { formatThaiShortDate } from './dateFormat'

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
