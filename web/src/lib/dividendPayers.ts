import type { ActualHoldingDTO } from '../api/types'
import { isPvdHolding } from './pvdPresentation'

/** Holdings a dividend can come from: not cash, and not a provident fund (its statement holds the gain). */
export function dividendPayers(holdings: ActualHoldingDTO[]): string[] {
  return holdings.filter((h) => h.asset_type !== 'Cash' && !isPvdHolding(h)).map((h) => h.symbol)
}

/** Only exchange-listed assets have a dividend feed, so only they can be waiting for a sync. */
export function hasDividendFeed(h: ActualHoldingDTO): boolean {
  return !isPvdHolding(h) && !['Cash', 'Fund', 'Gold', 'Bond', 'Coop'].includes(h.asset_type)
}
