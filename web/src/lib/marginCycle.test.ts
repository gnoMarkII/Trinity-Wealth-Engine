import { describe, expect, it, vi } from 'vitest'
import { logTicks, scrollWhenThere, standing, withoutGaps, yearNames } from './marginCycle'

const margin = (end: string, after_gap = false) => ({ end, pct: 10, after_gap })

describe('marginCycle', () => {
  it('breaks the line where a quarter is missing', () => {
    const [a, b, c] = [margin('2020-03-31'), margin('2020-06-30'), margin('2021-03-31', true)]
    expect(withoutGaps([a, b, c])).toEqual([[a, b], [c]])
  })

  it('covers the prices with round steps', () => {
    const round = (prices: number[]) => logTicks(prices).map((tick) => Number((10 ** tick).toPrecision(1)))
    expect(round([5.04, 1154])).toEqual([3, 10, 30, 100, 300, 1000, 3000])
    expect(round([27, 180])).toEqual([20, 50, 100, 200])
    expect(round([0.4, 3])).toEqual([0.2, 0.5, 1, 2, 5])
    expect(round([20, 20])).toEqual([20, 50])
  })

  it('names at most six years', () => {
    const names = yearNames(Date.UTC(2008, 11, 4), Date.UTC(2026, 11, 28))
    expect(names.map((n) => n.text)).toEqual(['2012', '2015', '2018', '2021', '2024'])
  })

  it('never calls the present a peak', () => {
    const margins = [margin('2008-12-04')]
    expect(standing({ beats_pct: 98.6, margins })).toBe('สูงกว่า 98% ของไตรมาสก่อนหน้าตั้งแต่ปี 2008')
    expect(standing({ beats_pct: 100, margins })).toBe('สูงที่สุดตั้งแต่ปี 2008')
    expect(standing({ beats_pct: 0, margins })).toBe('ต่ำที่สุดตั้งแต่ปี 2008')
  })
})

describe('scrollWhenThere', () => {
  it('waits for a part that is still to come', () => {
    vi.useFakeTimers()
    scrollWhenThere('later')
    const part = Object.assign(document.createElement('div'), { id: 'later', scrollIntoView: vi.fn() })
    document.body.append(part)
    vi.advanceTimersByTime(100)
    expect(part.scrollIntoView).toHaveBeenCalledOnce()
    part.remove()
    scrollWhenThere('never')
    vi.runAllTimers() // ends
    vi.useRealTimers()
  })
})
