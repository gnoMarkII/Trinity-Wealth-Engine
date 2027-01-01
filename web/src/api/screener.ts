// Stock screener.
import { request } from './request'

export const screenerApi = {
  getScreenerRanking: (recipe: import('./types').ScreenerRecipe, sector?: string) => {
    const params = new URLSearchParams({ recipe })
    if (sector) params.set('sector', sector)
    return request<import('./types').ScreenerRankingDTO>(`/api/screener/us?${params.toString()}`)
  },

  getFundHeldRanking: (recipe: import('./types').ScreenerRecipe, sector: string | undefined, portfolioId: string) => {
    const params = new URLSearchParams({ recipe, portfolio_id: portfolioId })
    if (sector) params.set('sector', sector)
    return request<import('./types').FundHeldRankingDTO>(`/api/screener/us/fund-held?${params.toString()}`)
  },

  getStockBuzz: () => request<import('./types').StockBuzzDTO>('/api/screener/us/buzz'),

  refreshScreener: () => request<{ started: boolean }>('/api/screener/us/refresh', { method: 'POST' }),

  getScreenerPortfolioFit: (symbols: string[], portfolioId: string) => {
    const params = new URLSearchParams({ symbols: symbols.join(','), portfolio_id: portfolioId })
    return request<import('./types').PortfolioFitDTO>(`/api/screener/us/portfolio-fit?${params.toString()}`)
  },

  getScreenerWatchlistChanges: (portfolioId: string) =>
    request<import('./types').WatchlistChangesDTO>(`/api/screener/us/watchlist-changes?portfolio_id=${encodeURIComponent(portfolioId)}`),

  checkScreenerAccounts: (symbol: string) =>
    request<import('./types').AccountsCheckDTO>(`/api/screener/us/${encodeURIComponent(symbol)}/verify`),
}
