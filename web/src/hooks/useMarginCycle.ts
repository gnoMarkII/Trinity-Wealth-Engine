import { useEffect, useState } from 'react'
import { api } from '../api/client'
import type { MarginCycleDTO } from '../api/types'

/** Undefined while it is read, null when it cannot be. Only US stocks have one. */
export function useMarginCycle(ticker: string, isAsked = true): MarginCycleDTO | null | undefined {
  const [answer, setAnswer] = useState<{ ticker: string; found: MarginCycleDTO | null } | null>(null)
  useEffect(() => {
    if (!isAsked) return
    const controller = new AbortController()
    api.getMarginCycle(ticker, controller.signal)
      .then((found) => { if (!controller.signal.aborted) setAnswer({ ticker, found }) })
      .catch(() => { if (!controller.signal.aborted) setAnswer({ ticker, found: null }) })
    return () => controller.abort()
  }, [ticker, isAsked])
  return isAsked && answer?.ticker === ticker ? answer.found : undefined
}
