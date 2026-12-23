import { describe, expect, it } from 'vitest'
import type { PerformanceSnapshotDTO } from '../api/types'
import { latestSnapshotPerDay } from './performanceHistory'

const row = (Date: string, Total_NAV: number): PerformanceSnapshotDTO => ({
  Date, Total_NAV, Total_Cost: 100, Unrealized_PnL: Total_NAV - 100, Cash_Balance: 0,
})

describe('latestSnapshotPerDay', () => {
  it('keeps the last snapshot of each day, oldest day first', () => {
    const rows = [row('2026-12-22', 101), row('2026-12-23', 105), row('2026-12-23', 104), row('2026-12-21', 99)]
    expect(latestSnapshotPerDay(rows).map((r) => [r.Date, r.Total_NAV])).toEqual([
      ['2026-12-21', 99], ['2026-12-22', 101], ['2026-12-23', 104],
    ])
  })

  it('returns nothing for no history', () => {
    expect(latestSnapshotPerDay([])).toEqual([])
  })
})
