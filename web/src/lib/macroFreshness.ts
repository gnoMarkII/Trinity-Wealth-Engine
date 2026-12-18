/**
 * One freshness rule for every macro widget: an item is stale when the backend
 * marked it invalid or gave it any status other than "verified".
 */
export interface FreshnessFields {
  is_valid?: unknown
  status?: unknown
  stale_reason?: unknown
}

export const DEFAULT_STALE_REASON = 'ข้อมูลขาดการอัปเดตเกินรอบ'

export function isIndicatorStale(item: FreshnessFields | null | undefined): boolean {
  if (!item) return false
  if (item.is_valid === false) return true
  const status = typeof item.status === 'string' ? item.status.trim().toLowerCase() : ''
  return status !== '' && status !== 'verified'
}

export function staleReasonOf(item: FreshnessFields | null | undefined): string {
  const reason = typeof item?.stale_reason === 'string' ? item.stale_reason.trim() : ''
  return reason || DEFAULT_STALE_REASON
}

/** Count stale entries in an observable registry (for the page-level summary chip). */
export function countStaleObservables(
  registry: Record<string, FreshnessFields | null | undefined> | null | undefined
): number {
  if (!registry) return 0
  return Object.values(registry).filter((item) => isIndicatorStale(item)).length
}

/** True when the data behind a report was refreshed after the report was evaluated. */
export function isSyncedAfterEvaluation(
  syncedAt: string | null | undefined,
  evaluatedAt: string | null | undefined
): boolean {
  if (!syncedAt || !evaluatedAt) return false
  const synced = new Date(syncedAt).getTime()
  const evaluated = new Date(evaluatedAt).getTime()
  if (Number.isNaN(synced) || Number.isNaN(evaluated)) return false
  return synced > evaluated
}
