import { describe, expect, it } from 'vitest'
import type { ActualHoldingDTO, DividendRoundDTO } from '../api/types'
import { priceDateLabel } from '../components/portfolio/portfolioSummaryHelpers'
import { assetTypeLabel, bucketsMixedWithCoop, lacksCurrentYear, nextYearEnd } from './coop'
import { hasDividendFeed } from './dividendPayers'

const holding = (asset_type: string, price_as_of: string) =>
  ({ symbol: asset_type, asset_type, price_as_of, units: 1, market_value_thb: 100 }) as ActualHoldingDTO

describe('cooperative shares', () => {
  it('have a Thai name and no dividend feed', () => {
    expect([assetTypeLabel('Coop'), assetTypeLabel('Stock')]).toEqual(['หุ้นสหกรณ์', 'Stock'])
    expect([hasDividendFeed(holding('Coop', '')), hasDividendFeed(holding('Stock', ''))]).toEqual([false, true])
  })

  it('do not make the prices of the portfolio look old', () => {
    const stock = holding('Stock', '2026-12-20')
    expect(priceDateLabel([stock, holding('Coop', '2025-01-01')])).toBe(priceDateLabel([stock]))
    expect(priceDateLabel([holding('Coop', '2025-01-01')])).toBeNull()
  })

  it('are fine in a bucket of their own, or with cash', () => {
    const at = (asset_type: string, bucket_id: string | null) => ({ asset_type, bucket_id, bucket_name: null })
    expect(bucketsMixedWithCoop([at('Coop', 'a'), at('Cash', 'a'), at('Stock', 'b'), at('Stock', null), at('Coop', null)])).toEqual([])
    expect(bucketsMixedWithCoop([at('Coop', 'a'), at('Stock', 'a'), at('Fund', 'a')])).toEqual(['a'])
  })

  it('offer the accounting year after the latest known one, on its last day', () => {
    const year = (year_end: string) => ({ ex_date: year_end, coop_year: { year_end, rate_percent: 5, pay_date: year_end } }) as DividendRoundDTO
    expect(nextYearEnd([], '2026-12-28')).toBe('2026-12-31')
    expect(nextYearEnd([year('2027-02-28')])).toBe('2028-02-29')
    expect(lacksCurrentYear([year('2026-12-31')], '2026-12-31')).toBe(false)
    expect(lacksCurrentYear([year('2026-12-31')], '2027-01-01')).toBe(true)
  })
})
