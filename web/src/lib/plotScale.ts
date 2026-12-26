import { longDay, monthName, shortDay } from './yearlyReport'

export const CHART_COLORS = { ours: '#257de0', index: '#f47230', held: '#00b894', loss: '#ec4647', money: '#64748b' }

/** The dash tells lines apart without colour. */
export const DASHES = { solid: undefined, dashed: '12 6', dotted: '2 4' }
export type Dash = keyof typeof DASHES

/** Width of a drawing in its own units; it is stretched to the room there is. */
export const PLOT_WIDTH = 1000
export const PLOT_HEIGHT = 218

export interface PlotScale {
  /** Place of a day, by its position in the list. */
  x: (at: number) => number
  y: (value: number) => number
}

/** Evenly spaced round numbers that cover the values, and zero where the chart starts from it. */
export function ticksFor(values: number[], fromZero = false): number[] {
  const range: [number, number] = fromZero ? [0, 0] : [Infinity, -Infinity]
  let [low, high] = values.reduce(([min, max], v): [number, number] => [Math.min(min, v), Math.max(max, v)], range)
  if (low === high) {
    // A flat line runs through the middle
    const room = Math.abs(low) / 100 || 1
    low -= room
    high += room
  }
  const rough = (high - low) / 5
  const power = 10 ** Math.floor(Math.log10(rough))
  const step = ([1, 2, 5].find((n) => n * power >= rough) ?? 10) * power
  const first = Math.floor(low / step)
  return Array.from({ length: Math.ceil(high / step) - first + 1 }, (_, i) => (first + i) * step)
}

/** How many decimals tell the ticks apart. */
export function digitsFor(ticks: number[]): number {
  const step = ticks[1]! - ticks[0]!
  return step >= 1 ? 0 : step >= 0.1 ? 1 : 2
}

export function bahtTick(tick: number, ticks: number[]): string {
  const inThousands = ticks[1]! - ticks[0]! >= 1000
  const text = inThousands ? `${Math.abs(tick / 1000).toLocaleString('en-US')}k` : Math.abs(tick).toLocaleString('en-US')
  return tick < 0 ? `−${text}` : text
}

/** Height of a value in a drawing that reaches from the first tick to the last. */
export function heightOf(ticks: number[]): PlotScale['y'] {
  const [low, high] = [ticks[0]!, ticks[ticks.length - 1]!]
  return (value) => ((high - value) / (high - low)) * PLOT_HEIGHT
}

/** Path through one value per day. */
export function linePath(values: number[], { x, y }: PlotScale): string {
  return values.map((value, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(value).toFixed(1)}`).join('')
}

/** Path around the area between two values per day. */
export function areaPath(upper: number[], lower: number[], { x, y }: PlotScale): string {
  const back = lower.map((value, i) => `L${x(i).toFixed(1)} ${y(value).toFixed(1)}`).reverse()
  return `${linePath(upper, { x, y })}${back.join('')}Z`
}

const DAY = 86_400_000
const SHORT_SPAN = 45 * DAY

/** Too short for months; days can be told one by one. */
export const isShort = (days: string[]): boolean =>
  days.length === 0 || Date.parse(days[days.length - 1]!) - Date.parse(days[0]!) <= SHORT_SPAN

/** For days or months, the first and last of which may be of different years. */
export const severalYears = (dates: string[]): boolean =>
  dates[0]?.slice(0, 4) !== dates[dates.length - 1]?.slice(0, 4)

/** How to write one of these days. */
export const dayNamer = (days: string[]): ((iso: string) => string) => (severalYears(days) ? longDay : shortDay)

export interface AxisLabel {
  /** From 0 at the left to 1 at the right. */
  at: number
  text: string
  /** Stands under the middle of what it names, not where it starts. */
  centered: boolean
  /** Left out where there is little room. */
  optional: boolean
}

const MONTH_STEPS = [1, 3, 6, 12]
const MOST_MONTHS = 13
/** Names closer than this to each other, or to the end, would run over. */
const ROOM = 0.06

/** The months that fit, with the year in January when there are several. */
function nameMonths(dates: string[], at: (date: string) => number, centered: boolean): AxisLabel[] {
  const every = MONTH_STEPS.find((step) => dates.length / step <= MOST_MONTHS) ?? 12
  const end = centered ? 1 : 1 - ROOM
  const named = dates.filter((date) => (Number(date.slice(5, 7)) - 1) % every === 0 && at(date) <= end)
  if (named[1] && at(named[1]) - at(named[0]!) < ROOM) named.shift()
  const withYear = severalYears(dates)
  return named.map((date, i) => ({
    at: at(date),
    text: withYear && date.slice(5, 7) === '01' ? `${monthName(date)} ${date.slice(0, 4)}` : monthName(date),
    centered,
    optional: i % 2 === 1 && named.length > 6,
  }))
}

/** For months of equal width, side by side. */
export const monthLabels = (months: string[]): AxisLabel[] =>
  nameMonths(months, (month) => (months.indexOf(month) + 0.5) / months.length, true)

/** For days at their place in time: some of the days in a short span, the months in a longer one. */
export function timeLabels(days: string[]): AxisLabel[] {
  const places = dayPlaces(days)
  if (isShort(days)) {
    const every = Math.ceil(days.length / 5)
    return days.flatMap((day, i) =>
      i % every === Math.floor(every / 2) ? [{ at: places[i]!, text: shortDay(day), centered: true, optional: false }] : [],
    )
  }
  const starts = days.filter((day, i) => day.slice(0, 7) !== days[i - 1]?.slice(0, 7))
  return nameMonths(starts, (day) => places[days.indexOf(day)]!, false)
}

/** Place of each day from 0 to 1; a single day stands at the end. */
export function dayPlaces(days: string[]): number[] {
  const from = Date.parse(days[0] ?? '')
  const span = Date.parse(days[days.length - 1] ?? '') - from
  return days.map((day) => (span ? (Date.parse(day) - from) / span : 1))
}
