import { describe, expect, it } from 'vitest'
import {
  areaPath,
  bahtTick,
  dayPlaces,
  digitsFor,
  heightOf,
  isShort,
  linePath,
  monthLabels,
  PLOT_HEIGHT,
  ticksFor,
  timeLabels,
} from './plotScale'

const DAY = 86_400_000
/** Every weekday from one day to another. */
function weekdays(from: string, to: string): string[] {
  const days: string[] = []
  for (let t = Date.parse(from); t <= Date.parse(to); t += DAY) {
    if (new Date(t).getUTCDay() % 6) days.push(new Date(t).toISOString().slice(0, 10))
  }
  return days
}
const months = (from: string, count: number) =>
  Array.from({ length: count }, (_, i) => new Date(Date.UTC(Number(from.slice(0, 4)), Number(from.slice(5)) - 1 + i)).toISOString().slice(0, 7))

describe('ticksFor', () => {
  it('covers the values with round steps, from zero where asked', () => {
    expect(ticksFor([3, 14.8], true)).toEqual([0, 5, 10, 15])
    expect(ticksFor([-2.7, 25], true)).toEqual([-10, 0, 10, 20, 30])
    expect(ticksFor([546_544, 576_679])).toEqual([540_000, 550_000, 560_000, 570_000, 580_000])
  })

  it('leaves room around a flat line, also one at zero', () => {
    const flat = ticksFor([100_000, 100_000])
    expect(flat).toContain(100_000)
    expect([flat[0]! < 100_000, flat[flat.length - 1]! > 100_000]).toEqual([true, true])
    expect(ticksFor([0, 0], true)).toContain(0)
    expect(ticksFor([0], true).length).toBeGreaterThan(1)
  })

  it('spans the whole drawing', () => {
    const y = heightOf([0, 5, 10])
    expect([y(10), y(5), y(0)]).toEqual([0, PLOT_HEIGHT / 2, PLOT_HEIGHT])
  })
})

it('writes ticks no longer than they need to be', () => {
  expect([digitsFor([0, 5]), digitsFor([0, 0.5]), digitsFor([0, 0.05])]).toEqual([0, 1, 2])
  expect(bahtTick(550_000, [540_000, 550_000])).toBe('550k')
  expect(bahtTick(99_500, [99_000, 99_500])).toBe('99,500')
  expect([bahtTick(-20_000, [-20_000, 0]), bahtTick(0, [-20_000, 0])]).toEqual(['−20k', '0k'])
})

it('puts days at their place in time, a single one at the end', () => {
  expect(dayPlaces(['2026-12-21', '2026-12-22', '2026-12-25'])).toEqual([0, 0.25, 1])
  expect(dayPlaces(['2026-12-21'])).toEqual([1])
  expect(dayPlaces([])).toEqual([])
})

it('draws lines, and areas there and back', () => {
  const scale = { x: (at: number) => at * 10, y: (value: number) => value }
  expect(linePath([1, 2], scale)).toBe('M0.0 1.0L10.0 2.0')
  expect(areaPath([1, 2], [3, 4], scale)).toBe('M0.0 1.0L10.0 2.0L10.0 4.0L0.0 3.0Z')
})

describe('timeLabels', () => {
  const texts = (days: string[]) => timeLabels(days).map(({ text }) => text)

  it('names some days of a short span', () => {
    const days = weekdays('2026-11-25', '2026-12-24')
    expect(isShort(days)).toBe(true)
    expect(texts(days)).toEqual(['27 พ.ย.', '4 ธ.ค.', '11 ธ.ค.', '18 ธ.ค.'])
    expect(texts(['2026-12-24'])).toEqual(['24 ธ.ค.'])
    expect(timeLabels([])).toEqual([])
  })

  it('names the months of a year, every other one only where there is room', () => {
    const labels = timeLabels(weekdays('2026-01-01', '2026-12-24'))
    expect(labels.map(({ text }) => text).join(' ')).toBe('ม.ค. ก.พ. มี.ค. เม.ย. พ.ค. มิ.ย. ก.ค. ส.ค. ก.ย. ต.ค. พ.ย. ธ.ค.')
    expect(labels.map(({ optional }) => optional)).toEqual(Array.from({ length: 12 }, (_, i) => i % 2 === 1))
  })

  it('leaves out the name of a first month too short for it, and of a last one that has just begun', () => {
    expect(texts(weekdays('2025-01-30', '2025-12-31'))[0]).toBe('ก.พ.')
    expect(texts(weekdays('2026-01-01', '2026-06-02')).pop()).toBe('พ.ค.')
  })

  it('names fewer months over several years, and the year with January', () => {
    expect(texts(weekdays('2025-01-06', '2026-12-24')).join(' ')).toBe('ม.ค. 2025 เม.ย. ก.ค. ต.ค. ม.ค. 2026 เม.ย. ก.ค. ต.ค.')
    expect(texts(weekdays('2025-01-06', '2030-06-28')).join(' ')).toBe(
      'ม.ค. 2025 ก.ค. ม.ค. 2026 ก.ค. ม.ค. 2027 ก.ค. ม.ค. 2028 ก.ค. ม.ค. 2029 ก.ค. ม.ค. 2030',
    )
  })
})

it('names months side by side under their middle, up to the last one', () => {
  const year = monthLabels(months('2026-01', 12))
  expect(year).toHaveLength(12)
  expect(year[11]).toEqual({ at: 11.5 / 12, text: 'ธ.ค.', centered: true, optional: true })
  expect(monthLabels(months('2025-01', 24)).map(({ text }) => text)).toEqual([
    'ม.ค. 2025', 'เม.ย.', 'ก.ค.', 'ต.ค.', 'ม.ค. 2026', 'เม.ย.', 'ก.ค.', 'ต.ค.',
  ])
})
