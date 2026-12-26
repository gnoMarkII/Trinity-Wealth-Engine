import type { ActualHoldingDTO } from '../api/types'

type HoldingMoney = Pick<ActualHoldingDTO, 'symbol' | 'avg_cost_usd' | 'avg_cost_thb' | 'current_price_usd'> &
  Partial<Pick<ActualHoldingDTO, 'market'>>

/**
 * The currency a holding trades in. The API sends every price in both THB and USD, so having a
 * USD price says nothing; what the holding was paid for in does.
 */
export function holdingCurrency(h: HoldingMoney): 'USD' | 'THB' {
  if (h.symbol === 'CASH_USD') return 'USD'
  if (h.avg_cost_usd != null) return 'USD'
  if (h.avg_cost_thb != null) return 'THB'
  if (h.market) return h.market === 'US' ? 'USD' : 'THB'
  return h.current_price_usd != null ? 'USD' : 'THB'
}

/** The exchange a stock is listed on: the user's own setting first, else its currency. */
export function holdingMarket(h: HoldingMoney): 'US' | 'TH' {
  return h.market ?? (holdingCurrency(h) === 'USD' ? 'US' : 'TH')
}
