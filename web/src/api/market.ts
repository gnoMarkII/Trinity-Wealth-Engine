// Market terminal: rates, options, commodities and Thai market data.
import { cachedGet, request } from './request'
import type {
  FinancialStressResponseDTO,
  GlobalPolicyRatesResponseDTO,
  MetalsCotResponseDTO,
  NasdaqConsensusResponseDTO,
  ThaiPublicDebtResponseDTO,
  ThaiYieldCurveResponseDTO,
} from './types'

export const marketApi = {
  getFinancialStress: () =>
    cachedGet<FinancialStressResponseDTO>('/api/v2/market/macro/financial-stress', 60_000),

  getMetalsCot: (commodity: string = 'gold') =>
    cachedGet<MetalsCotResponseDTO>(`/api/v2/market/commodities/metals/cot?commodity=${encodeURIComponent(commodity)}`, 60_000),

  getGlobalPolicyRates: () =>
    cachedGet<GlobalPolicyRatesResponseDTO>('/api/v2/market/macro/global-policy-rates', 60_000),

  getNasdaqConsensus: (symbol: string) =>
    cachedGet<NasdaqConsensusResponseDTO>(`/api/v2/market/equity/consensus/${encodeURIComponent(symbol)}`, 60_000),

  getOptionsChain: (symbol: string, expiry?: string) => {
    const params = expiry ? `?expiry=${encodeURIComponent(expiry)}` : ''
    return cachedGet<import('./types').OptionsChainResponseDTO>(
      `/api/v2/market/equity/options/${encodeURIComponent(symbol)}${params}`,
      60_000
    )
  },

  getOptionsMaxPain: (symbol: string, expiry?: string) => {
    const params = expiry ? `?expiry=${encodeURIComponent(expiry)}` : ''
    return cachedGet<import('./types').OptionsMaxPainResponseDTO>(
      `/api/v2/market/equity/max-pain/${encodeURIComponent(symbol)}${params}`,
      60_000
    )
  },

  getCommodityVolatility: (symbol?: string) => {
    const params = symbol ? `?symbol=${encodeURIComponent(symbol)}` : ''
    return cachedGet<import('./types').CommodityVolSnapshotDTO[]>(
      `/api/v2/market/commodities/volatility${params}`,
      60_000
    )
  },

  getTreasuryAuctionDemand: (securityType: string, securityTerm: string) =>
    cachedGet<import('./types').AuctionDemandSnapshotDTO>(
      `/api/v2/market/macro/treasury/auction-demand?security_type=${encodeURIComponent(securityType)}&security_term=${encodeURIComponent(securityTerm)}`,
      60_000
    ),

  getEquityNewsDiscovery: (symbol: string, limit: number = 15, signal?: AbortSignal) =>
    cachedGet<import('./types').NewsDiscoverySnapshotDTO>(
      `/api/v2/market/equity/news/${encodeURIComponent(symbol)}?limit=${limit}`,
      60_000,
      { signal }
    ),

  getNationalDebt: (limit: number = 30) =>
    cachedGet<import('./types').UsNationalDebtDTO[]>(
      `/api/v2/market/macro/treasury/debt?limit=${limit}`,
      60_000
    ),

  getThaiInvestorFlow: (market: string = 'SET') =>
    cachedGet<import('./types').ThaiFundFlowDTO>(
      `/api/v2/market/thailand/flow?market=${encodeURIComponent(market)}`,
      60_000
    ),

  getThaiRetailGold: () =>
    cachedGet<import('./types').ThaiRetailGoldDTO>('/api/v2/market/thailand/gold', 60_000),

  getThaiMarketValuation: (market: string = 'SET') =>
    cachedGet<import('./types').MarketValuationDTO>(
      `/api/v2/market/thailand/valuation?market=${encodeURIComponent(market)}`,
      60_000
    ),

  getThaiMarketBreadth: (market: string = 'SET') =>
    cachedGet<import('./types').MarketBreadthDTO>(
      `/api/v2/market/thailand/breadth?market=${encodeURIComponent(market)}`,
      60_000
    ),

  getTreasuryYieldCurve: (month?: string) => {
    const params = month ? `?month=${encodeURIComponent(month)}` : ''
    return cachedGet<import('./types').TreasuryYieldCurveDTO>(
      `/api/v2/market/macro/treasury/yield-curve${params}`,
      60_000
    )
  },

  getCryptoMacroLiquidity: () =>
    cachedGet<import('./types').CryptoMacroLiquidityDTO>(
      '/api/v2/market/macro/crypto-liquidity',
      60_000
    ),

  getThaiYieldCurve: () =>
    request<ThaiYieldCurveResponseDTO>('/api/v2/market/thailand/yield-curve', { cache: 'no-store' }),

  getThaiPublicDebt: () =>
    request<ThaiPublicDebtResponseDTO>('/api/v2/market/thailand/public-debt', { cache: 'no-store' }),
}
