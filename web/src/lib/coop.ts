import type { ActualHoldingDTO, DividendRoundDTO, HoldingAdvisoryDTO } from '../api/types'
import { todayLocalDateString } from '../utils/formatters'

/** Shares of a savings cooperative: in baht, worth what was paid for them, with no market price. */
export const COOP = 'Coop'
export const COOP_NAME = 'หุ้นสหกรณ์'

export const isCoop = (assetType: string | null | undefined): boolean =>
  (assetType ?? '').trim().toUpperCase() === COOP.toUpperCase()

export const assetTypeLabel = (assetType: string): string => (isCoop(assetType) ? COOP_NAME : assetType)

/** The accounting years whose dividend rate is known, latest first. */
export const coopYears = (h: Pick<ActualHoldingDTO, 'dividend_rounds'>): DividendRoundDTO[] =>
  (h.dividend_rounds ?? []).filter((r) => r.coop_year).sort((a, b) => b.ex_date.localeCompare(a.ex_date))

/** Its amount is worked out from a rate the user entered; the cooperative has not paid it yet. */
export const isEstimate = (r: DividendRoundDTO): boolean => !!r.coop_year && r.status === 'upcoming'

/** Last day of a YYYY-MM month. */
export function lastDayOfMonth(month: string): string {
  const [year, m] = month.split('-').map(Number)
  return `${month}-${new Date(Date.UTC(year!, m!, 0)).getUTCDate()}`
}

/** The accounting year to offer next: the one after the latest known, or else the calendar year. */
export function nextYearEnd(years: DividendRoundDTO[], today = todayLocalDateString()): string {
  const latest = years[0]?.coop_year?.year_end
  return lastDayOfMonth(latest ? `${Number(latest.slice(0, 4)) + 1}${latest.slice(4, 7)}` : `${today.slice(0, 4)}-12`)
}

export const lacksCurrentYear = (years: DividendRoundDTO[], today = todayLocalDateString()): boolean =>
  !years.some((r) => r.coop_year!.year_end >= today)

/** Buckets where cooperative shares, which are never to be sold for balance, sit beside assets that can be. */
export function bucketsMixedWithCoop(holdings: Pick<HoldingAdvisoryDTO, 'asset_type' | 'bucket_id' | 'bucket_name'>[]): string[] {
  const invested = holdings.filter((h) => h.bucket_id && !h.asset_type.toLowerCase().startsWith('cash'))
  const withCoop = new Set(invested.filter((h) => isCoop(h.asset_type)).map((h) => h.bucket_id))
  const mixed = invested.filter((h) => !isCoop(h.asset_type) && withCoop.has(h.bucket_id))
  return [...new Set(mixed.map((h) => h.bucket_name || h.bucket_id!))]
}
