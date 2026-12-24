import { api } from '../api/client'

export interface WatchlistStock {
  symbol: string
  market: 'US' | 'TH'
  label: string
  source: 'watchlist'
}

/** Stocks watched in any portfolio, each once; a portfolio that cannot be read does not hide the others. */
export async function loadWatchlistStocks(): Promise<WatchlistStock[]> {
  let ids: string[]
  try {
    ids = (await api.listPortfolios()).map((p) => p.id)
  } catch {
    ids = []
  }
  if (ids.length === 0) ids = ['default']
  const lists = await Promise.allSettled(ids.map((id) => api.getActualWatchlist(id)))
  const stocks = new Map<string, WatchlistStock>()
  for (const list of lists) {
    if (list.status !== 'fulfilled') continue
    for (const item of list.value?.items ?? []) {
      const key = item.symbol.trim().toUpperCase()
      if (item.asset_type?.toLowerCase() !== 'stock' || stocks.has(key)) continue
      stocks.set(key, {
        symbol: item.symbol,
        market: key.endsWith('.BK') || key.endsWith('.TH') ? 'TH' : 'US',
        label: item.notes || item.symbol,
        source: 'watchlist',
      })
    }
  }
  return [...stocks.values()]
}
