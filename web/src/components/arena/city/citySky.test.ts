import { describe, expect, it } from 'vitest'
import { twoLines } from './cityGround'
import { lightning } from './citySky'

describe('lightning', () => {
  it('is a single soft flash, never faster than three a second', () => {
    const levels = Array.from({ length: 60 * 60 }, (_, i) => lightning(i / 60))
    const starts = levels.flatMap((level, i) => (i > 0 && level > 0.5 && levels[i - 1]! <= 0.5 ? [i / 60] : []))
    expect(starts.length).toBe(5)
    starts.slice(1).forEach((at, i) => expect(at - starts[i]!).toBeGreaterThan(5))
    expect(lightning(0)).toBe(0)
  })
})

describe('twoLines', () => {
  it('breaks a long headline near its middle and leaves a short one alone', () => {
    expect(twoLines('STOCK ARENA')).toEqual(['STOCK ARENA'])
    expect(twoLines('one two three four five')).toEqual(['one two three', 'four five'])
    expect(twoLines('ประโยคยาวที่ไม่มีช่องว่างเลย')).toHaveLength(1)
  })
})
