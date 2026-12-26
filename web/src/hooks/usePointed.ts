import { useCallback, useState } from 'react'

/** The place pointed at in a chart. It belongs to the figures shown: in others the same place may not exist. */
export function usePointed(figures: object): [number | null, (at: number | null) => void] {
  const [pointed, setPointed] = useState<{ figures: object; at: number } | null>(null)
  const point = useCallback(
    (at: number | null) =>
      setPointed((old) => {
        if (at === null) return null
        return old?.figures === figures && old.at === at ? old : { figures, at }
      }),
    [figures],
  )
  return [pointed?.figures === figures ? pointed.at : null, point]
}
