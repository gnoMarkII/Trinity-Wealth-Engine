import { describe, expect, it } from 'vitest'
import type { ArenaContestantDTO, ArenaOverviewDTO, ArenaReplayDTO, ArenaStandingDTO } from '../../../api/types'
import { cityModel, floorsOf, heightScale, replayDay } from './cityData'

const row = (id: string, gain: number, kind: ArenaStandingDTO['kind'] = 'formula'): ArenaStandingDTO => ({
  id, name: id, kind, place: 1, value: 1, gain_pct: gain, excess_pct: 0, round_gain_pct: 0, worst_fall_pct: 0,
  beats_random_pct: 50, costs: 0, cash_pct: 0, rounds_won: 0, behind_monkey: false,
})
const arena = (standings: ArenaStandingDTO[]): ArenaOverviewDTO => ({
  enabled: true, weather: { storm: false, headline: null }, season: null, next_start: { practice: '2026-12-28', season: '2027-01-04', press_before: '2026-12-28T19:00:00+07:00' }, rounds: [], standings, chart: null, halted: [], players: [], rivals: [],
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

describe('replayDay', () => {
  const days = ['2026-12-31', '2027-01-04', '2027-01-29', '2027-02-01', '2027-02-02', '2027-02-03', '2027-02-04', '2027-02-05']
  const season: ArenaOverviewDTO = {
    ...arena([row('monkey', -4, 'monkey'), { ...row('formula-value', -9), place: 2 }, row('spy', 1, 'benchmark')]),
    season: { status: 'finished', rounds_finished: 2 } as ArenaOverviewDTO['season'],
    players: [{ id: 'monkey', name: 'm', kind: 'monkey' }, { id: 'formula-value', name: 'v', kind: 'formula' }],
    rounds: [
      { number: 1, month: '2027-01', fill_on: '2027-01-04', list_as_of: '2027-01-04', champion: 'formula-value' },
      { number: 2, month: '2027-02', fill_on: '2027-02-01', list_as_of: '2027-02-01', champion: 'monkey' },
    ],
    chart: {
      days, lines: { monkey: [0, 1, 2, 3, 4, 5, 6, -4], 'formula-value': [0, 9, 8, 7, 6, 5, 4, -9], spy: [0, 0, 0, 0, 0, 0, 0, 1] },
      random: { low: [], middle: [], high: [] },
    },
  }
  const replay: ArenaReplayDTO = {
    books: [
      { fill_on: '2027-01-04', holdings: { monkey: [{ symbol: 'OLD', weight_pct: 100 }] } },
      { fill_on: '2027-02-01', holdings: { monkey: [{ symbol: 'NEW', weight_pct: 100 }] } },
    ],
    events: [{ day: '2027-02-01', headline: 'ตลาดแกว่ง', storm: true }, { day: '2027-02-02', headline: 'ประกาศงบ', storm: false }],
  }
  const on = (index: number) => replayDay(season, replay, index)!
  const monkey = (index: number) => on(index).model.towers.find((t) => t.id === 'monkey')!
  const cups = (index: number) => on(index).model.towers.filter((t) => t.cup).map((t) => [t.id, t.cup])

  it('shows the gains, stocks and cup of that day only', () => {
    expect([monkey(0).floors, monkey(2).floors![0]!.label, monkey(3).floors![0]!.label]).toEqual([null, 'OLD', 'NEW'])
    expect(monkey(3).gainPct).toBe(3)
    expect([cups(0), cups(2), cups(3), cups(7)]).toEqual([[], [], [['formula-value', 'round']], [['monkey', 'season']]])
    expect(replayDay(season, replay, days.length)).toBeNull()
  })

  it('keeps a storm for three sessions and its news before other news', () => {
    expect([2, 3, 6, 7].map((i) => on(i).storm)).toEqual([false, true, true, false])
    expect([on(2).headline, on(4).headline]).toEqual([null, 'ตลาดแกว่ง'])
  })

  it('keeps one scale for the whole season', () => {
    const heights = [0, 1, 7].map((i) => heightScale(on(i).model)(2))
    expect(new Set(heights).size).toBe(1)
  })
})
