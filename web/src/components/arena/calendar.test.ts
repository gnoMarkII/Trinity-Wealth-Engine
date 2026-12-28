import { describe, expect, it } from 'vitest'
import { moveMonth, timeLeft } from './calendar'

describe('calendar', () => {
  it('goes over the end of a year in both directions', () => {
    expect([moveMonth('2026-12', 1), moveMonth('2027-01', -1), moveMonth('2027-05', 1)]).toEqual(['2027-01', '2026-12', '2027-06'])
  })

  it('tells the time left in the two largest units', () => {
    const now = Date.parse('2027-01-09T12:00:00+07:00')
    expect(timeLeft('2027-01-11T19:00:00+07:00', now)).toBe('2 วัน 7 ชั่วโมง')
    expect(timeLeft('2027-01-09T15:20:00+07:00', now)).toBe('3 ชั่วโมง 20 นาที')
    expect(timeLeft('2027-01-09T12:05:00+07:00', now)).toBe('5 นาที')
    expect(timeLeft('2027-01-09T11:00:00+07:00', now)).toBe('0 นาที')
  })
})
