import { useMemo, useState, type PointerEvent } from 'react'
import type { YearResultDTO } from '../../api/types'
import { monthName, shortDay, signedPct } from '../../lib/yearlyReport'

type SeriesKey = 'portfolio_pct' | 'index_pct' | 'held_pct'

/** The dash tells the lines apart without colour. */
const SERIES: { key: SeriesKey; name: string; color: string; width: number; dash?: string }[] = [
  { key: 'portfolio_pct', name: 'พอร์ตเรา', color: '#257de0', width: 2.5 },
  { key: 'index_pct', name: 'S&P 500', color: '#f47230', width: 2, dash: '12 6' },
  { key: 'held_pct', name: 'ถือเฉยๆ', color: '#00b894', width: 2, dash: '2 4' },
]

const PLOT_HEIGHT = 218
const LABEL_GAP = 15

/** Round steps around the values and zero, two to seven of them. */
function ticksFor(values: number[]): number[] {
  const low = Math.min(0, ...values)
  const high = Math.max(0, ...values)
  const rough = (high - low || 1) / 5
  const power = 10 ** Math.floor(Math.log10(rough))
  const step = ([1, 2, 5, 10].find((n) => n * power >= rough) ?? 10) * power
  const first = Math.floor(low / step)
  return Array.from({ length: Math.max(2, Math.ceil(high / step) - first + 1) }, (_, i) => (first + i) * step)
}

interface Row {
  title: string
  values: Partial<Record<SeriesKey, number>>
}

function Tooltip({ row, x, series }: { row: Row; x: number; series: typeof SERIES }) {
  return (
    <div
      className="pointer-events-none absolute top-0 z-20 rounded-xl border border-sky-100 bg-white/95 p-2.5 text-xs shadow-lg"
      style={{ left: `${x * 100}%`, transform: x > 0.5 ? 'translateX(calc(-100% - 12px))' : 'translateX(12px)' }}
    >
      <p className="mb-1 whitespace-nowrap font-semibold text-slate-900">{row.title}</p>
      {series.map((s) => (
        <p key={s.key} className="flex items-center justify-between gap-4 whitespace-nowrap text-slate-600">
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-sm" style={{ background: s.color }} />
            {s.name}
          </span>
          <span className="tabular-nums text-slate-900">{signedPct(row.values[s.key] ?? 0)}</span>
        </p>
      ))}
    </div>
  )
}

/** Returns of one year: running total as lines, or each month as bars. */
export default function YearReturnChart({ year }: { year: YearResultDTO }) {
  const [byMonth, setByMonth] = useState(false)
  // Kept with its year: the same place in other figures may not exist
  const [pointed, setPointed] = useState<{ year: YearResultDTO; at: number } | null>(null)
  const hover = pointed?.year === year ? pointed.at : null
  const setHover = (at: number | null) => setPointed(at === null ? null : { year, at })

  const last = year.points[year.points.length - 1]!
  const series = useMemo(
    () => SERIES.filter((s) => s.key !== 'held_pct' || (!byMonth && year.held_pct != null)),
    [year, byMonth],
  )

  const { ticks, y, x } = useMemo(() => {
    const rows: Partial<Record<SeriesKey, number | null>>[] = byMonth ? year.months : year.points
    const steps = ticksFor(rows.flatMap((row) => series.map((s) => row[s.key] ?? 0)))
    const [low, high] = [steps[0]!, steps[steps.length - 1]!]
    const [from, to] = [Date.parse(year.points[0]!.day), Date.parse(year.last_day)]
    return {
      ticks: steps,
      y: (value: number) => ((high - value) / (high - low || 1)) * PLOT_HEIGHT,
      x: (day: string) => (to === from ? 1 : (Date.parse(day) - from) / (to - from)),
    }
  }, [year, byMonth, series])

  const months = useMemo(() => {
    const starts = year.points.filter((point, i) => i === 0 || monthName(point.day) !== monthName(year.points[i - 1]!.day))
    // After a start late in a month the first two names would overlap
    return starts[1] && x(starts[1].day) < 0.07 ? starts.slice(1) : starts
  }, [year, x])

  // Names at the line ends, pushed apart where they would overlap
  const ends = series
    .map((s) => ({ ...s, dot: y(last[s.key] ?? 0), label: y(last[s.key] ?? 0) }))
    .sort((a, b) => a.dot - b.dot)
  ends.forEach((end, i) => {
    if (i > 0) end.label = Math.max(end.label, ends[i - 1]!.label + LABEL_GAP)
  })

  const follow = (event: PointerEvent<HTMLDivElement>) => {
    const box = event.currentTarget.getBoundingClientRect()
    const at = (event.clientX - box.left) / (box.width || 1)
    if (byMonth) {
      setHover(Math.max(0, Math.min(year.months.length - 1, Math.floor(at * year.months.length))))
      return
    }
    let nearest = 0
    year.points.forEach((point, i) => {
      if (Math.abs(x(point.day) - at) < Math.abs(x(year.points[nearest]!.day) - at)) nearest = i
    })
    setHover(nearest)
  }

  const values = (row: Partial<Record<SeriesKey, number | null>>) =>
    Object.fromEntries(series.map((s) => [s.key, row[s.key] ?? 0])) as Row['values']
  const active =
    hover === null
      ? null
      : byMonth
        ? { title: `${monthName(year.months[hover]!.month)} ${year.year}`, values: values(year.months[hover]!), x: (hover + 0.5) / year.months.length }
        : { title: `${shortDay(year.points[hover]!.day)} ${year.year}`, values: values(year.points[hover]!), x: x(year.points[hover]!.day) }

  const step = ticks[1]! - ticks[0]!
  const digits = step >= 1 ? 0 : step >= 0.1 ? 1 : 2

  return (
    <div>
      <div className="mb-2 flex flex-wrap items-center justify-between gap-3">
        <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-600">
          {series.map((s) => (
            <li key={s.key} className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm" style={{ background: s.color }} />
              {s.name}
              {!byMonth && <span className="tabular-nums">{signedPct(last[s.key] ?? 0)}</span>}
            </li>
          ))}
        </ul>
        <div role="group" aria-label="แบบกราฟ" className="flex items-center rounded-xl border border-sky-100 bg-surface p-1">
          {[
            { label: 'สะสมทั้งปี', months: false },
            { label: 'รายเดือน', months: true },
          ].map((option) => (
            <button
              key={option.label}
              type="button"
              aria-pressed={byMonth === option.months}
              onClick={() => {
                setByMonth(option.months)
                setHover(null)
              }}
              className={`rounded-lg px-2.5 py-1 text-xs font-semibold transition-colors ${
                byMonth === option.months ? 'bg-flow-blue text-white shadow-sm' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {option.label}
            </button>
          ))}
        </div>
      </div>

      <div
        role="img"
        aria-label={
          byMonth
            ? `กราฟแท่งผลตอบแทนรายเดือนปี ${year.year}`
            : `กราฟเส้นผลตอบแทนสะสมปี ${year.year} ${series.map((s) => `${s.name} ${signedPct(last[s.key] ?? 0)}`).join(', ')}`
        }
        className={`relative ml-11 mt-3 ${byMonth ? '' : 'mr-16'}`}
        style={{ height: PLOT_HEIGHT + 24 }}
      >
        <div
          data-testid="year-plot"
          className="absolute inset-x-0 top-0 touch-pan-y"
          style={{ height: PLOT_HEIGHT }}
          onPointerMove={follow}
          onPointerDown={follow}
          onPointerCancel={() => setHover(null)}
          onPointerLeave={(event) => {
            // A finger leaves as soon as it lifts; the figures it opened stay readable
            if (event.pointerType !== 'touch') setHover(null)
          }}
        >
          {ticks.map((tick) => (
            <div
              key={tick}
              className={`absolute inset-x-0 border-t ${tick === 0 ? 'border-slate-400' : 'border-slate-200'}`}
              style={{ top: y(tick) }}
            >
              <span className="absolute right-full -translate-y-1/2 pr-2 text-[11px] tabular-nums text-slate-500">
                {signedPct(tick, digits)}
              </span>
            </div>
          ))}

          {byMonth ? (
            <div className="absolute inset-0 flex">
              {year.months.map((month, i) => (
                <div key={month.month} className={`relative flex-1 ${hover === i ? 'bg-sky-50/80' : ''}`}>
                  <div className="absolute inset-y-0 left-1/2 flex w-[72%] max-w-[40px] -translate-x-1/2 gap-0.5">
                    {series.map((s) => {
                      const value = month[s.key as 'portfolio_pct' | 'index_pct']
                      return (
                        <div key={s.key} className="relative flex-1">
                          <div
                            className={`absolute inset-x-0 ${value < 0 ? 'rounded-b' : 'rounded-t'}`}
                            style={{ top: Math.min(y(0), y(value)), height: Math.abs(y(value) - y(0)), background: s.color }}
                          />
                        </div>
                      )
                    })}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <>
              <svg viewBox={`0 0 1000 ${PLOT_HEIGHT}`} preserveAspectRatio="none" className="absolute inset-0 h-full w-full overflow-visible">
                {series.map((s) => (
                  <path
                    key={s.key}
                    d={year.points.map((p, i) => `${i ? 'L' : 'M'}${(x(p.day) * 1000).toFixed(1)} ${y(p[s.key] ?? 0).toFixed(1)}`).join('')}
                    fill="none"
                    stroke={s.color}
                    strokeWidth={s.width}
                    strokeDasharray={s.dash}
                    strokeLinejoin="round"
                    vectorEffect="non-scaling-stroke"
                  />
                ))}
              </svg>
              {active && <div className="absolute inset-y-0 border-l border-slate-400" style={{ left: `${active.x * 100}%` }} />}
              {ends.map((end) => (
                <div key={end.key}>
                  <span
                    className="absolute h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white"
                    style={{ left: `${(active ? active.x : 1) * 100}%`, top: active ? y(active.values[end.key] ?? 0) : end.dot, background: end.color }}
                  />
                  <span className="absolute left-full -translate-y-1/2 whitespace-nowrap pl-2 text-xs text-slate-600" style={{ top: end.label }}>
                    {end.name}
                  </span>
                </div>
              ))}
            </>
          )}
          {active && <Tooltip row={active} x={active.x} series={series} />}
        </div>

        {byMonth
          ? year.months.map((month, i) => (
              <span
                key={month.month}
                className={`absolute bottom-0 -translate-x-1/2 text-[11px] text-slate-500 ${i % 2 && year.months.length > 6 ? 'hidden sm:inline' : ''}`}
                style={{ left: `${((i + 0.5) / year.months.length) * 100}%` }}
              >
                {monthName(month.month)}
              </span>
            ))
          : months.map((point, i) => (
              <span
                key={point.day}
                className={`absolute bottom-0 text-[11px] text-slate-500 ${i % 2 && months.length > 6 ? 'hidden sm:inline' : ''}`}
                style={{ left: `${x(point.day) * 100}%` }}
              >
                {monthName(point.day)}
              </span>
            ))}
      </div>

      <table className="sr-only">
        <caption>ผลตอบแทนรายเดือนปี {year.year}</caption>
        <thead>
          <tr>
            <th scope="col">เดือน</th>
            <th scope="col">พอร์ตเรา</th>
            <th scope="col">S&amp;P 500</th>
          </tr>
        </thead>
        <tbody>
          {year.months.map((month) => (
            <tr key={month.month}>
              <th scope="row">{monthName(month.month)}</th>
              <td>{signedPct(month.portfolio_pct)}</td>
              <td>{signedPct(month.index_pct)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
