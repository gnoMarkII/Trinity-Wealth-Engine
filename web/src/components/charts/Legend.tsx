import type { ReactNode } from 'react'
import type { Dash } from '../../lib/plotScale'

/** One row above a chart that names its colours and reads out the figures of the place pointed at. */
export function Legend({ children }: { children: ReactNode }) {
  return (
    // Two rows of room on a phone, so that longer figures do not push the chart away under the finger
    <ul className="flex min-h-9 flex-wrap content-start items-center gap-x-4 gap-y-1 text-xs tabular-nums text-slate-600 dark:text-slate-300 sm:min-h-4">
      {children}
    </ul>
  )
}

export function LineKey({ color, dash = 'solid', children }: { color: string; dash?: Dash | undefined; children: ReactNode }) {
  return (
    <li className="flex items-center gap-1.5 whitespace-nowrap">
      <span aria-hidden="true" className="w-4" style={{ borderTop: `2.5px ${dash} ${color}` }} />
      <span>{children}</span>
    </li>
  )
}

export function BoxKey({ color, children }: { color: string; children: ReactNode }) {
  return (
    <li className="flex items-center gap-1.5 whitespace-nowrap">
      <span aria-hidden="true" className="h-2.5 w-2.5 rounded-sm" style={{ background: color }} />
      <span>{children}</span>
    </li>
  )
}
