import type { ActualHoldingDTO } from '../api/types'

/** Whether the asset has company figures at all: funds, gold and cash do not. */
export function hasFacts(h: ActualHoldingDTO): boolean {
  return [h.pe_ratio, h.eps, h.dividend_yield, h.yield_on_cost, h.market_cap_value].some((v) => v != null)
}
