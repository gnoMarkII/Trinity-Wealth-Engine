import type { HoldingAdvisoryDTO } from '../api/types'

/** Shares of a savings cooperative: in baht, worth what was paid for them, with no market price. */
export const COOP = 'Coop'
export const COOP_NAME = 'หุ้นสหกรณ์'

export const isCoop = (assetType: string | null | undefined): boolean =>
  (assetType ?? '').trim().toUpperCase() === COOP.toUpperCase()

export const assetTypeLabel = (assetType: string): string => (isCoop(assetType) ? COOP_NAME : assetType)

/** Buckets where cooperative shares, which are never to be sold for balance, sit beside assets that can be. */
export function bucketsMixedWithCoop(holdings: Pick<HoldingAdvisoryDTO, 'asset_type' | 'bucket_id' | 'bucket_name'>[]): string[] {
  const invested = holdings.filter((h) => h.bucket_id && !h.asset_type.toLowerCase().startsWith('cash'))
  const withCoop = new Set(invested.filter((h) => isCoop(h.asset_type)).map((h) => h.bucket_id))
  const mixed = invested.filter((h) => !isCoop(h.asset_type) && withCoop.has(h.bucket_id))
  return [...new Set(mixed.map((h) => h.bucket_name || h.bucket_id!))]
}
