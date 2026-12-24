import { useEffect, useRef, useState } from 'react'

interface Answer<T> {
  key: string
  result: T | null
}

/**
 * Asks once the key has stood still for a moment, as while a slider is dragged, and ignores answers to older keys.
 * The last result stays available while a newer one is on its way (`pending`). A null key asks nothing.
 */
export function useDebouncedRequest<T>(key: string | null, load: () => Promise<T>, delayMs = 200) {
  const [answer, setAnswer] = useState<Answer<T> | null>(null)
  const loadRef = useRef(load)
  useEffect(() => {
    loadRef.current = load
  })

  useEffect(() => {
    if (key === null) return
    let cancelled = false
    const timer = window.setTimeout(() => {
      loadRef
        .current()
        .then((result) => !cancelled && setAnswer({ key, result }))
        .catch(() => !cancelled && setAnswer({ key, result: null }))
    }, delayMs)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [key, delayMs])

  const current = key !== null && answer?.key === key
  return {
    result: key === null ? null : (answer?.result ?? null),
    pending: key !== null && !current,
    failed: current && answer.result === null,
  }
}
