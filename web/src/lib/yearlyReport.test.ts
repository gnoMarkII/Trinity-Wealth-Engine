import { describe, expect, it } from 'vitest'
import type { YearlyProblemDTO, YearResultDTO } from '../api/types'
import { lateNavTexts, moneyParts, periodOf, problemText, signedBaht, signedPct, verdictOf } from './yearlyReport'

const year = (changes: Partial<YearResultDTO> = {}): YearResultDTO => ({
  year: 2026,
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
  held_pct: 6.2,
  index_profit: 86_000,
  assets: [],
  estimated_trades: [],
  points: [],
  months: [],
  ...changes,
})

const firstYear = (changes: Partial<YearResultDTO> = {}) =>
  year({ year: 2025, measured_from: '2025-01-06', last_day: '2025-12-31', held_pct: null, ...changes })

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
    expect(verdictOf(year({ portfolio_pct, index_pct, held_pct }))).toBe(sentence)
  })

  it('drops "still" once the year is over', () => {
    expect(verdictOf(year({ last_day: '2026-12-31' }))).toBe('ปี 2026 แพ้ S&P 500 แต่ดีกว่าถือพอร์ตต้นปีไว้เฉยๆ')
  })

  it('names the asset behind more than half of the first year', () => {
    const won = { portfolio_pct: 36, index_pct: 4.6, profit: 1_000 }
    const from = (symbol: string, profit: number) => firstYear({ ...won, assets: [{ symbol, profit }] })
    expect(verdictOf(from('GOLD-99.99', 800))).toBe('ปี 2025 ชนะ S&P 500 กำไรส่วนใหญ่มาจากทองคำ')
    expect(verdictOf(from('MSFT', 501))).toBe('ปี 2025 ชนะ S&P 500 กำไรส่วนใหญ่มาจาก MSFT')
    expect(verdictOf(from('MSFT', 500))).toBe('ปี 2025 ชนะ S&P 500')
    expect(verdictOf(firstYear({ ...won, profit: -100, assets: [{ symbol: 'MSFT', profit: 800 }] }))).toBe('ปี 2025 ชนะ S&P 500')
  })
})

describe('periodOf', () => {
  it('says which part of the year is covered', () => {
    expect(periodOf(year())).toBe('ถึง 24 ธ.ค.')
    expect(periodOf(firstYear())).toBe('เริ่ม 6 ม.ค.')
    expect(periodOf(firstYear({ last_day: '2025-03-01' }))).toBe('เริ่ม 6 ม.ค. ถึง 1 มี.ค.')
    expect(periodOf(year({ last_day: '2026-12-31' }))).toBe('')
  })
})

describe('moneyParts', () => {
  const amounts = (result: YearResultDTO) => moneyParts(result).map((part) => [part.label, part.amount])

  it('adds up to the value shown, in whole baht', () => {
    const result = year({ start_value: 304_644.52, net_bought: 174_343.2, profit: 62_497.62, end_value: 541_485.34 })
    expect(moneyParts(result).reduce((sum, part) => sum + part.amount, 0)).toBe(541_485)
  })

  it('names losses and net sales, and leaves out what is zero', () => {
    expect(amounts(firstYear({ start_value: 0, net_bought: 500, profit: -100, end_value: 400 }))).toEqual([
      ['ซื้อเพิ่มสุทธิ', 500],
      ['ขาดทุน', -100],
    ])
    expect(amounts(year({ start_value: 1000, net_bought: -300, profit: 50, end_value: 750 }))).toEqual([
      ['ต้นปี', 1000],
      ['ขายออกสุทธิ', -300],
      ['กำไร', 50],
    ])
  })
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
