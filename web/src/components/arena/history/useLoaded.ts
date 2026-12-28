import { useCallback, useEffect, useState } from 'react'
import { ApiError } from '../../../api/client'

/** `missing` is the server's own words for something that does not exist. */
export interface Loaded<T> {
  found: T | null
  failed: boolean
  missing: string | null
  retry: () => void
}

/** Loads again whenever the loader changes, and forgets an answer that comes too late. */
export function useLoaded<T>(load: (() => Promise<T>) | null): Loaded<T> {
  const [state, setState] = useState<{ load: unknown; found: T | null; missing: string | null } | null>(null)
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    if (!load) return
    let cancelled = false
    load()
      .then((found) => !cancelled && setState({ load, found, missing: null }))
      .catch((exc: unknown) => !cancelled && setState({ load, found: null, missing: exc instanceof ApiError && exc.status === 404 ? exc.message : null }))
    return () => {
      cancelled = true
    }
  }, [load, attempt])
  const retry = useCallback(() => {
    setState(null)
    setAttempt((n) => n + 1)
  }, [])
  const mine = state && state.load === load ? state : null
  return { found: mine?.found ?? null, failed: mine != null && mine.found == null, missing: mine?.missing ?? null, retry }
}
