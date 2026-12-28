import { describe, expect, it } from 'vitest'
import type { PeriodResultDTO, YearlyProblemDTO, YearlyReportDTO, YearResultDTO } from '../api/types'
import {
  dayChanges,
  lateNavTexts,
  periodsOf,
  problemText,
  signedBaht,
  signedPct,
  verdictOf,
  weekdayOf,
  weekOf,
} from './yearlyReport'

const result = (changes: Partial<PeriodResultDTO> = {}): PeriodResultDTO => ({
  measured_from: '2025-12-31',
  last_day: '2026-12-24',
  start_value: 300_000,
  net_bought: 170_000,
  profit: 60_000,
  end_value: 530_000,
  realized: 90_000,
  unrealized_change: -30_000,
  portfolio_pct: 14.8,
  index_pct: 17.5,
  index_usd_pct: 8.6,
  usd_thb_pct: 8.2,
  trading: { buys: 0, sells: 0, bought: 0, sold: 0, best_buys: [], worst_buys: [], assets: [] },
  money: { dividends: 0, dividends_waiting: 0, dividends_by_symbol: [] },
  held_pct: 6.2,
  index_profit: 86_000,
  assets: [],
  estimated_trades: [],
  points: [],
  months: [],
  ...changes,
})
const year = (changes: Partial<YearResultDTO> = {}): YearResultDTO => ({ ...result(), year: 2026, ...changes })
const firstYear = (changes: Partial<YearResultDTO> = {}) =>
  year({ year: 2025, measured_from: '2025-01-06', last_day: '2025-12-31', held_pct: null, ...changes })

const report = (changes: Partial<YearlyReportDTO> = {}): YearlyReportDTO => ({
  refreshing: false,
  late_navs: [],
  not_counted: [],
  years: [year(), firstYear()],
  recent: result({ measured_from: '2026-11-24' }),
  since_start: result({ measured_from: '2025-01-06', held_pct: null }),
  ...changes,
})
const only = (years: YearResultDTO[]) => periodsOf(report({ years, recent: null, since_start: null }))[0]!

describe('periodsOf', () => {
  it('lists the last 30 days, the years from the latest, and the whole time', () => {
    const periods = periodsOf(report())
    expect(periods.map(({ key, name, covers }) => [key, name, covers])).toEqual([
      ['recent', '30 วันล่าสุด', 'ถึง 24 ธ.ค.'],
      ['2026', 'ปี 2026', 'ถึง 24 ธ.ค.'],
      ['2025', 'ปี 2025', 'เริ่ม 6 ม.ค.'],
      ['start', 'ตั้งแต่เริ่ม', '6 ม.ค. 2025'],
    ])
    expect(periods.map((period) => period.running)).toEqual([false, true, false, false])
  })

  it('leaves out what the report does not have', () => {
    expect(periodsOf(report({ years: [year()], recent: null, since_start: null })).map(({ key }) => key)).toEqual(['2026'])
    expect(periodsOf(report({ years: [], recent: null, since_start: null }))).toEqual([])
  })

  it('says which part of a year is covered', () => {
    expect(only([firstYear({ last_day: '2025-03-01' })]).covers).toBe('เริ่ม 6 ม.ค. ถึง 1 มี.ค.')
    expect(only([year({ last_day: '2026-12-31' })]).covers).toBe('')
  })
})

describe('verdictOf', () => {
  it.each([
    [10, 5, 2, 'ปี 2026 ยังชนะ S&P 500 และดีกว่าถือพอร์ตต้นปีไว้เฉยๆ'],
    [10, 5, 12, 'ปี 2026 ยังชนะ S&P 500 แต่แพ้การถือพอร์ตต้นปีไว้เฉยๆ'],
    [10, 15, 2, 'ปี 2026 ยังแพ้ S&P 500 แต่ดีกว่าถือพอร์ตต้นปีไว้เฉยๆ'],
    [10, 15, 12, 'ปี 2026 ยังแพ้ทั้ง S&P 500 และการถือพอร์ตต้นปีไว้เฉยๆ'],
    [10, 15, 10.3, 'ปี 2026 ยังแพ้ S&P 500 แต่พอๆ กับถือพอร์ตต้นปีไว้เฉยๆ'],
    [10, 10.4, 2, 'ปี 2026 ทำได้พอๆ กับ S&P 500 และดีกว่าถือพอร์ตต้นปีไว้เฉยๆ'],
    [10, 9.6, 12, 'ปี 2026 ทำได้พอๆ กับ S&P 500 แต่แพ้การถือพอร์ตต้นปีไว้เฉยๆ'],
    [-20, -5, -8, 'ปี 2026 ยังแพ้ทั้ง S&P 500 และการถือพอร์ตต้นปีไว้เฉยๆ'],
  ])('portfolio %f, index %f, held %f', (portfolio_pct, index_pct, held_pct, sentence) => {
    expect(verdictOf(only([year({ portfolio_pct, index_pct, held_pct })]))).toBe(sentence)
  })

  it('drops "still" once the year is over, and for the other periods', () => {
    expect(verdictOf(only([year({ last_day: '2026-12-31' })]))).toBe('ปี 2026 แพ้ S&P 500 แต่ดีกว่าถือพอร์ตต้นปีไว้เฉยๆ')
    const [recent, , , start] = periodsOf(report())
    expect(verdictOf(recent!)).toBe('30 วันล่าสุด แพ้ S&P 500 แต่ดีกว่าถือพอร์ตเดิมไว้เฉยๆ')
    expect(verdictOf(start!)).toBe('ตั้งแต่เริ่ม แพ้ S&P 500')
  })

  it('names the asset behind more than half of the first year', () => {
    const won = { portfolio_pct: 36, index_pct: 4.6, profit: 1_000 }
    const from = (symbol: string, profit: number) => only([firstYear({ ...won, assets: [{ symbol, profit }] })])
    expect(verdictOf(from('GOLD-99.99', 800))).toBe('ปี 2025 ชนะ S&P 500 กำไรส่วนใหญ่มาจากทองคำ')
    expect(verdictOf(from('MSFT', 501))).toBe('ปี 2025 ชนะ S&P 500 กำไรส่วนใหญ่มาจาก MSFT')
    expect(verdictOf(from('MSFT', 500))).toBe('ปี 2025 ชนะ S&P 500')
    const lost = only([firstYear({ ...won, profit: -100, assets: [{ symbol: 'MSFT', profit: 800 }] })])
    expect(verdictOf(lost)).toBe('ปี 2025 ชนะ S&P 500')
  })
})

describe('dayChanges', () => {
  const point = (day: string, profit: number, portfolio_pct: number) => ({ day, profit, portfolio_pct, index_pct: 0, value: 0 })

  it('takes the first point whole and the others against the day before', () => {
    const days = dayChanges([point('2026-12-21', 100, 2), point('2026-12-22', 60, -1), point('2026-12-23', 60, -1)])
    expect(days.map(({ day, profit }) => [day, profit])).toEqual([['2026-12-21', 100], ['2026-12-22', -40], ['2026-12-23', 0]])
    expect(days.map(({ pct }) => Number(pct.toFixed(4)))).toEqual([2, -2.9412, 0])
  })

  it('counts a last day on a weekend with the Friday before, so that nothing gets lost', () => {
    const days = dayChanges([point('2026-12-25', 50, 1), point('2026-12-27', 80, 1.5)])
    expect(days.map(({ day, profit }) => [day, profit])).toEqual([['2026-12-25', 80]])
    expect(days[0]!.pct).toBeCloseTo(1.5)
  })

  it('keeps a weekend day that has no day before it', () => {
    expect(dayChanges([point('2026-12-27', 80, 1.5)])).toHaveLength(1)
    expect(dayChanges([])).toEqual([])
  })
})

it('counts weekdays and weeks from Monday', () => {
  expect(['2026-12-21', '2026-12-25', '2026-12-27', '2026-12-28'].map(weekdayOf)).toEqual([0, 4, 6, 0])
  expect(weekOf('2026-12-27')).toBe(weekOf('2026-12-21'))
  expect(weekOf('2026-12-28')).toBe(weekOf('2026-12-27') + 1)
  expect(weekOf('2027-01-01')).toBe(weekOf('2026-12-28'))
})

it('signs what is left after rounding', () => {
  expect([signedPct(14.82), signedPct(-3.66), signedPct(-0.04), signedPct(0)]).toEqual(['+14.8%', '−3.7%', '0.0%', '0.0%'])
  expect([signedBaht(62_497.62), signedBaht(-4_558.4), signedBaht(-0.4)]).toEqual(['+62,498', '−4,558', '0'])
})

it('groups late NAVs by the day they are of, the latest first', () => {
  const late = [['A', '2026-12-22'], ['B', '2026-12-23'], ['C', '2026-12-22']].map(([symbol, day]) => ({ symbol: symbol!, day: day! }))
  expect(lateNavTexts(late)).toEqual([
    'B ยังใช้ NAV ของ 23 ธ.ค. เพราะยังไม่มีของวันหลังจากนั้น',
    'A, C ยังใช้ NAV ของ 22 ธ.ค. เพราะยังไม่มีของวันหลังจากนั้น',
  ])
  expect(lateNavTexts([])).toEqual([])
})

it('tells the reason in words, with the assets it is about', () => {
  const text = (reason: YearlyProblemDTO['reason']) => problemText({ reason, symbols: ['AAPL', 'NOK'] })
  expect(text('split')).toMatch(/^AAPL, NOK แตกพาร์/)
  expect(text('prices')).toContain('AAPL, NOK ไม่ได้ ระบบจะลองใหม่เอง')
  expect(text('holdings')).toContain('AAPL, NOK ตรวจรายการ')
  expect(text('totals')).toContain('AAPL, NOK ไม่ตรงกับราคาซื้อขาย')
  expect(text('statement')).toContain('Statement')
  expect(text('no_trades')).toContain('ยังไม่มีรายการซื้อขาย')
  expect(text('failed')).toContain('ระบบจะลองใหม่เอง')
})
