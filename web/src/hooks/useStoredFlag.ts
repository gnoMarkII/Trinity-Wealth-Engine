import { useCallback, useState } from 'react'

/** An on/off choice this browser remembers; off until someone turns it on */
export function useStoredFlag(key: string): [boolean, (on: boolean) => void] {
  const [on, setOn] = useState(() => {
    try {
      return window.localStorage.getItem(key) === '1'
    } catch {
      return false
    }
  })
  const change = useCallback(
    (next: boolean) => {
      setOn(next)
      try {
        window.localStorage.setItem(key, next ? '1' : '0')
      } catch {
        // Private browsing: the choice just lasts for this visit
      }
    },
    [key],
  )
  return [on, change]
}
