import { describe, expect, it } from 'vitest'
import { holdingCurrency, holdingMarket } from './holdingCurrency'

const base = { symbol: 'X', avg_cost_usd: null, avg_cost_thb: null, current_price_usd: 0.55 }

describe('holdingCurrency', () => {
  it('goes by the cost, not by which prices the API sent', () => {
    expect(holdingCurrency({ ...base, avg_cost_thb: 18.3 })).toBe('THB')
    expect(holdingCurrency({ ...base, avg_cost_usd: 100 })).toBe('USD')
  })

  it('names cash by its own currency', () => {
    expect(holdingCurrency({ ...base, symbol: 'CASH_USD', current_price_usd: null })).toBe('USD')
    expect(holdingCurrency({ ...base, symbol: 'CASH_THB', current_price_usd: null })).toBe('THB')
  })

  it('falls back to the exchange, then the price, when there is no cost', () => {
    expect(holdingCurrency({ ...base, market: 'TH' })).toBe('THB')
    expect(holdingCurrency(base)).toBe('USD')
  })
})

describe('holdingMarket', () => {
  it('keeps a Thai stock on the Thai exchange and respects the user setting', () => {
    expect(holdingMarket({ ...base, avg_cost_thb: 35 })).toBe('TH')
    expect(holdingMarket({ ...base, avg_cost_usd: 35 })).toBe('US')
    expect(holdingMarket({ ...base, avg_cost_usd: 35, market: 'TH' })).toBe('TH')
  })
})
