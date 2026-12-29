import { useEffect, useState } from 'react'
import { api } from '../api/client'
import type { AiBudgetDTO } from '../api/types'
import { usePageVisibility } from './usePageVisibility'

const POLL_MS = 5 * 60_000
const CHANGED = 'ai-budget-changed'

/** Lets the menu show a new budget at once instead of at its next look. */
export function announceAiBudget(budget: AiBudgetDTO) {
  window.dispatchEvent(new CustomEvent<AiBudgetDTO>(CHANGED, { detail: budget }))
}

/** This month's AI budget, once most of it is gone; null while there is nothing to warn about. */
export function useAiBudgetWarning(): AiBudgetDTO | null {
  const [budget, setBudget] = useState<AiBudgetDTO | null>(null)
  const isVisible = usePageVisibility()

  useEffect(() => {
    if (!isVisible) return
    let cancelled = false
    const load = () =>
      api
        .getAiBudget()
        .then((result) => !cancelled && setBudget(result))
        .catch(() => {}) // only a hint; the page itself reports a failed load
    const changed = (event: Event) => setBudget((event as CustomEvent<AiBudgetDTO>).detail)
    void load()
    const timer = window.setInterval(load, POLL_MS)
    window.addEventListener(CHANGED, changed)
    return () => {
      cancelled = true
      window.clearInterval(timer)
      window.removeEventListener(CHANGED, changed)
    }
  }, [isVisible])

  return budget && (budget.level === 'near' || budget.level === 'over') ? budget : null
}
