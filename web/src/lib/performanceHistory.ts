import type { PerformanceSnapshotDTO } from '../api/types'

/** One row per date, oldest first. The API lists a day's snapshots in the order they were taken, so the last one wins. */
export function latestSnapshotPerDay(rows: PerformanceSnapshotDTO[]): PerformanceSnapshotDTO[] {
  const byDate = new Map(rows.map((row) => [row.Date, row]))
  return [...byDate.values()].sort((a, b) => a.Date.localeCompare(b.Date))
}
