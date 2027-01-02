import { useEffect, useState } from 'react'
import { api } from '../api/client'
import type { MarginCycleDTO } from '../api/types'

export type CyclicalHoldings = {
  /** What is known of each stock whose margin comes and goes */
  found: Record<string, MarginCycleDTO>
  /** Stocks whose accounts could not be read */
  unread: string[]
}

const AT_ONCE = 2 // the first look at a stock on a day reads its reports at the SEC

/** Null until every stock has been looked at, so that the share does not grow while it is read. */
export function useCyclicalHoldings(symbols: string[]): CyclicalHoldings | null {
  const asked = symbols.join()
  const [answer, setAnswer] = useState<{ asked: string; result: CyclicalHoldings } | null>(null)
  useEffect(() => {
    if (!asked) return
    const controller = new AbortController()
    const left = asked.split(',')
    const result: CyclicalHoldings = { found: {}, unread: [] }
    const readOn = async () => {
      for (let symbol = left.shift(); symbol && !controller.signal.aborted; symbol = left.shift()) {
        try {
          const one = await api.getMarginCycle(symbol, controller.signal)
          if (one.is_cyclical) result.found[symbol] = one
        } catch {
          result.unread.push(symbol)
        }
      }
    }
    void Promise.all(Array.from({ length: AT_ONCE }, readOn)).then(() => {
      if (!controller.signal.aborted) setAnswer({ asked, result })
    })
    return () => controller.abort()
  }, [asked])
  return answer?.asked === asked ? answer.result : null
}
