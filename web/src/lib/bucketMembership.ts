import type { AllocationTargetDTO, ActualHoldingDTO } from '../api/types'

/** Whether a holding sits in no bucket of the plan: none given, or one that is no longer in it. */
export function isUnassigned(holding: Pick<ActualHoldingDTO, 'bucket_id'>, targets: AllocationTargetDTO[]): boolean {
  const id = holding.bucket_id?.trim()
  if (!id || id.toLowerCase() === 'unassigned') return true
  return targets.length > 0 && !targets.some((t) => t.bucket_id === id)
}
