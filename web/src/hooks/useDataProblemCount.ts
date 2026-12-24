import { useEffect, useState } from 'react'
import { api } from '../api/client'
import { usePageVisibility } from './usePageVisibility'

const POLL_MS = 5 * 60_000

/** How many data sources need attention; asks again every few minutes while the page is in view. */
export function useDataProblemCount(): number {
  const [count, setCount] = useState(0)
  const isVisible = usePageVisibility()

  useEffect(() => {
    if (!isVisible) return
    let cancelled = false
    const load = () =>
      api
        .getDataProblemCount()
        .then((result) => !cancelled && setCount(result.problem_count))
        .catch(() => {}) // the number is a hint; the page itself reports a failed load
    void load()
    const timer = window.setInterval(load, POLL_MS)
    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [isVisible])

  return count
}
