import type { MarginCycleDTO } from '../api/types'
import type { AxisLabel } from './plotScale'

type Margin = MarginCycleDTO['margins'][number]

/** Quarters that follow each other; a missing one breaks the line. */
export function withoutGaps(margins: Margin[]): Margin[][] {
  return margins.reduce<Margin[][]>((lines, margin) => {
    if (margin.after_gap || lines.length === 0) lines.push([margin])
    else lines[lines.length - 1]!.push(margin)
    return lines
  }, [])
}

/** Round prices that cover all of them, as powers of ten: each step up is then as high as the same gain in percent. */
export function logTicks(prices: number[]): number[] {
  const low = Math.log10(Math.min(...prices))
  const high = Math.log10(Math.max(...prices))
  const steps = high - low > 1.5 ? [1, 3] : [1, 2, 5]
  const all: number[] = []
  for (let power = Math.floor(low) - 1; power <= Math.ceil(high) + 1; power++) for (const step of steps) all.push(power + Math.log10(step))
  const first = all.findLastIndex((tick) => tick <= low + 1e-9)
  const last = all.findIndex((tick, i) => i > first && tick >= high - 1e-9)
  return all.slice(first, last + 1)
}

/** January of some years, as many as a phone has room for. */
export function yearNames(from: number, to: number): AxisLabel[] {
  const years = []
  for (let year = new Date(from).getUTCFullYear() + 1; Date.UTC(year, 0) <= to; year++) years.push(year)
  const every = Math.ceil(years.length / 6)
  return years
    .filter((_, i) => i % every === 0)
    .map((year) => ({ at: (Date.UTC(year, 0) - from) / (to - from), text: String(year), centered: true, optional: false }))
    .filter(({ at }) => at > 0.03 && at < 0.97)
}

/** What the newest margin is against the earlier ones. Never called a peak: that shows only later. */
export function standing({ beats_pct, margins }: Pick<MarginCycleDTO, 'beats_pct' | 'margins'>): string {
  const since = `ตั้งแต่ปี ${margins[0]!.end.slice(0, 4)}`
  if (beats_pct == null) return ''
  if (beats_pct >= 100) return `สูงที่สุด${since}`
  if (beats_pct <= 0) return `ต่ำที่สุด${since}`
  return `สูงกว่า ${Math.floor(beats_pct)}% ของไตรมาสก่อนหน้า${since}`
}

export const MARGIN_CYCLE_ID = 'margin-cycle'

export const times = (value: number) => value.toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 })

/** The P/E on a usual profit, as the range that two ways of working it out give. */
export function usualPe({ pe_at_average_profit, pe_at_usual_margin }: NonNullable<MarginCycleDTO['earnings']>): string | null {
  const found = [pe_at_average_profit, pe_at_usual_margin].filter((value) => value != null).sort((a, b) => a - b)
  return found.length ? `${[...new Set(found.map(times))].join('–')} เท่า` : null
}

/** Scrolls to a part of the page that is still to be loaded, and gives up after five seconds. */
export function scrollWhenThere(id: string, triesLeft = 50): void {
  const part = document.getElementById(id)
  if (part) part.scrollIntoView?.({ block: 'start' })
  else if (triesLeft > 0) setTimeout(() => scrollWhenThere(id, triesLeft - 1), 100)
}
