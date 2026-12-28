import { describe, expect, it } from 'vitest'
import type { ArenaContestantDTO, ArenaOverviewDTO, ArenaStandingDTO } from '../../../api/types'
import { cityModel, floorsOf, heightScale } from './cityData'

const row = (id: string, gain: number, kind: ArenaStandingDTO['kind'] = 'formula'): ArenaStandingDTO => ({
  id, name: id, kind, place: 1, value: 1, gain_pct: gain, excess_pct: 0, round_gain_pct: 0, worst_fall_pct: 0,
  beats_random_pct: 50, costs: 0, cash_pct: 0, rounds_won: 0, behind_monkey: false,
})
const arena = (standings: ArenaStandingDTO[]): ArenaOverviewDTO => ({
  enabled: true, weather: { storm: false, headline: null }, season: null, next_start: { practice: '2026-12-28', season: '2027-01-04' }, rounds: [], standings, chart: null, halted: [], players: [], rivals: [],
})
const book = (holdings: [string, number][], ordered: [string, number][] = []): ArenaContestantDTO => ({
  id: 'monkey', name: 'monkey', kind: 'monkey', value: 1, cash: 0, dividends: 0, costs: 0, stop_level_pct: null, stop_sold_all: false,
  holdings: holdings.map(([symbol, weight_pct]) => ({ symbol, name: symbol, sector: null, shares: 1, price: 1, value: 1, weight_pct, missing_sessions: 0, reason: '', cites: [] })),
  ordered: ordered.map(([symbol, weight_pct]) => ({ symbol, name: symbol, sector: null, weight_pct, reason: '', cites: [] })),
  trades: [],
})

describe('cityModel', () => {
  it('gives players a tower, the index a ring and other benchmarks nothing', () => {
    const model = cityModel(arena([row('monkey', 5, 'monkey'), row('formula-value', -2), row('spy', 1, 'benchmark'), row('equal-weight', 3, 'benchmark')]), {})
    expect(model.towers.map((t) => [t.id, t.gainPct, t.floors])).toEqual([['formula-value', -2, null], ['monkey', 5, null]])
    expect(model.indexGainPct).toBe(1)
  })

  it('shows equal towers without numbers before there is a result', () => {
    const model = cityModel(arena([]), {})
    const height = heightScale(model)
    expect(model.towers).toHaveLength(7)
    expect(new Set(model.towers.map((t) => height(t.gainPct))).size).toBe(1)
    expect(model.indexGainPct).toBeNull()
  })
})

describe('heightScale', () => {
  it.each([[[0.2, -0.1, 0.1]], [[-4.7, -1.5, -2.3]], [[180, -40, 12]], [[-95, -60, 5]]])('keeps order and stays inside the city for %j', ([a, b, index]) => {
    const height = heightScale(cityModel(arena([row('formula-value', a!), row('monkey', b!, 'monkey'), row('spy', index!, 'benchmark')]), {}))
    const sorted = [a!, b!, index!].sort((x, y) => x - y)
    const heights = sorted.map(height)
    expect(heights).toEqual([...heights].sort((x, y) => x - y))
    expect(heights[0]).toBeGreaterThanOrEqual(11.99)
    expect(heights[2]).toBeLessThanOrEqual(72.01)
  })

  it('does not blow up a tiny gap', () => {
    const height = heightScale(cityModel(arena([row('formula-value', 0.1), row('monkey', 0, 'monkey')]), {}))
    expect(height(0.1) - height(0)).toBeLessThan(1)
  })

  it('makes a lead of a few points stand out', () => {
    const height = heightScale(cityModel(arena([row('formula-value', -1.6), row('monkey', 1, 'monkey')]), {}))
    expect(height(1) - height(-1.6)).toBeGreaterThan(20)
  })
})

describe('floorsOf', () => {
  it('has a floor for each stock and one for the cash that is left', () => {
    expect(floorsOf(book([['AA', 50], ['BB', 20]]))).toEqual([
      { label: 'AA', weightPct: 50, share: 0.5 },
      { label: 'BB', weightPct: 20, share: 0.2 },
      { label: 'เงินสด', weightPct: null, share: expect.closeTo(0.3) },
    ])
  })

  it('puts the largest holding at the bottom', () => {
    expect(floorsOf(book([['AA', 10], ['BB', 60], ['CC', 30]]))!.map((f) => f.label)).toEqual(['BB', 'CC', 'AA'])
  })

  it('leaves out the few dollars that rounding left', () => {
    expect(floorsOf(book([['AA', 60], ['BB', 39.9]]))!.map((f) => f.label)).toEqual(['AA', 'BB'])
  })

  it('is one floor of cash after everything was sold, and the order before the first buy', () => {
    expect(floorsOf(book([]))).toEqual([{ label: 'เงินสด', weightPct: null, share: 1 }])
    expect(floorsOf(book([], [['AA', 50], ['BB', 50]]))!.map((f) => f.label)).toEqual(['AA', 'BB'])
  })
})
