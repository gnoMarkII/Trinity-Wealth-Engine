import { useEffect, useState } from 'react'
import { api } from '../api/client'
import type { PerformanceSnapshotDTO } from '../api/types'
import { latestSnapshotPerDay } from '../lib/performanceHistory'

interface RecordedDays {
  /** The whole recorded history, a row per day, oldest first; nothing until it is there. */
  rows: PerformanceSnapshotDTO[] | null
  failed: boolean
}

/** Reads what was recorded each day once it is wanted, and again whenever `portfolio` changes. */
export function useRecordedDays(portfolioId: string, wanted: boolean, portfolio: unknown): RecordedDays {
  const [answer, setAnswer] = useState<RecordedDays & { of: string }>({ of: portfolioId, rows: null, failed: false })

  useEffect(() => {
    if (!wanted) return
    let current = true
    api.getActualPerformance(undefined, portfolioId).then(
      (rows) => current && setAnswer({ of: portfolioId, rows: latestSnapshotPerDay(rows), failed: false }),
      () => current && setAnswer((old) => ({ of: portfolioId, rows: old.of === portfolioId ? old.rows : null, failed: true })),
    )
    return () => {
      current = false
    }
  }, [portfolioId, wanted, portfolio])

  return answer.of === portfolioId ? answer : { rows: null, failed: false }
}
