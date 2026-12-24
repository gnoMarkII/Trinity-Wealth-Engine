import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../api/client'
import { loadWatchlistStocks } from './watchlistStocks'

vi.mock('../api/client', () => ({ api: { listPortfolios: vi.fn(), getActualWatchlist: vi.fn() } }))

const item = (symbol: string, asset_type = 'Stock', notes: string | null = null) => ({
  symbol, asset_type, notes, target_price: null, added_date: '2026-01-01',
})

describe('loadWatchlistStocks', () => {
  beforeEach(() => vi.resetAllMocks())

  it('joins every portfolio once and survives one that fails', async () => {
    vi.mocked(api.listPortfolios).mockResolvedValue(['default', 'broken', 'growth'].map((id) => ({ id, name: id })))
    vi.mocked(api.getActualWatchlist).mockImplementation(async (id) => {
      if (id === 'broken') throw new Error('503')
      return { last_updated: null, items: id === 'default' ? [item('MSFT', 'Stock', 'รอราคา'), item('SCBGOLD', 'Fund')] : [item('msft'), item('BH.BK')] }
    })
    expect(await loadWatchlistStocks()).toEqual([
      { symbol: 'MSFT', market: 'US', label: 'รอราคา', source: 'watchlist' },
      { symbol: 'BH.BK', market: 'TH', label: 'BH.BK', source: 'watchlist' },
    ])
  })

  it('reads the main portfolio when the list of portfolios is not available', async () => {
    vi.mocked(api.listPortfolios).mockRejectedValue(new Error('503'))
    vi.mocked(api.getActualWatchlist).mockResolvedValue({ last_updated: null, items: [item('NVDA')] })
    expect((await loadWatchlistStocks()).map((s) => s.symbol)).toEqual(['NVDA'])
    expect(api.getActualWatchlist).toHaveBeenCalledExactlyOnceWith('default')
  })
})
