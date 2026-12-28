import type { ActualPortfolioStateDTO, DividendRoundDTO } from '../api/types'
import { isEstimate } from './coop'
import { dividendPayers } from './dividendPayers'

/** Whole days from today to a YYYY-MM-DD date, by the calendar where the user is. */
export function daysUntil(date: string): number {
  const [year, month, day] = date.slice(0, 10).split('-').map(Number)
  const now = new Date()
  return Math.round((Date.UTC(year!, month! - 1, day!) - Date.UTC(now.getFullYear(), now.getMonth(), now.getDate())) / 86_400_000)
}

/** Dividends the user has not confirmed yet, those of shares since sold included. */
export function waitingDividends(state: ActualPortfolioStateDTO | null): DividendRoundDTO[] {
  return [...(state?.holdings ?? []).flatMap((h) => h.dividend_rounds ?? []), ...(state?.closed_dividend_rounds ?? [])]
    .filter((r) => r.status === 'upcoming' && !(isEstimate(r) && r.net_thb <= 0)) // no share held a full month: nothing to wait for
}

/** Its pay date has come, so the user can say whether the money arrived. */
export const isDue = (r: DividendRoundDTO) => !!r.pay_date && daysUntil(r.pay_date) <= 0

/** Nothing here can pay income and none was ever recorded, as in a portfolio of provident funds only. */
export function hasNoIncome(state: ActualPortfolioStateDTO | null): boolean {
  return state !== null
    && state.holdings.some((h) => h.asset_type !== 'Cash')
    && dividendPayers(state.holdings).length === 0
    && !state.income_records?.length
    && !state.closed_dividend_rounds?.length
    && !state.summary.passive_income_ytd
    && !state.summary.total_accumulated_dividend
}
