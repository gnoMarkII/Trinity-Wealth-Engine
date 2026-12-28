import { useMemo, type PointerEvent, type ReactNode } from 'react'
import {
  DASHES,
  dayPlaces,
  heightOf,
  linePath,
  PLOT_HEIGHT,
  PLOT_WIDTH,
  timeLabels,
  type AxisLabel,
  type Dash,
  type PlotScale,
} from '../../lib/plotScale'

interface FrameProps {
  /** What a screen reader says instead of the drawing. */
  label: string
  ticks: number[]
  tickText: (tick: number) => string
  /** The names under the drawing. */
  names: AxisLabel[]
  /** From 0 at the left to 1 at the right, or nothing once the pointer has left. */
  onPoint: (at: number | null) => void
  children: ReactNode
}

/** Grid, axes and pointer handling of a chart. */
export function PlotFrame({ label, ticks, tickText, names, onPoint, children }: FrameProps) {
  const y = heightOf(ticks)
  const follow = (event: PointerEvent<HTMLDivElement>) => {
    const box = event.currentTarget.getBoundingClientRect()
    onPoint(Math.max(0, Math.min(1, (event.clientX - box.left) / (box.width || 1))))
  }

  return (
    <div role="img" aria-label={label} className="relative ml-11 mt-3" style={{ height: PLOT_HEIGHT + 24 }}>
      <div
        data-testid="plot"
        className="absolute inset-x-0 top-0 touch-pan-y"
        style={{ height: PLOT_HEIGHT }}
        onPointerMove={follow}
        onPointerDown={follow}
        onPointerCancel={() => onPoint(null)}
        onPointerLeave={(event) => {
          // A finger leaves as soon as it lifts; the figures it opened stay readable
          if (event.pointerType !== 'touch') onPoint(null)
        }}
      >
        {ticks.map((tick) => (
          <div
            key={tick}
            className={`absolute inset-x-0 border-t ${tick === 0 ? 'border-slate-400 dark:border-slate-500' : 'border-slate-200 dark:border-white/10'}`}
            style={{ top: y(tick) }}
          >
            <span className="absolute right-full -translate-y-1/2 whitespace-nowrap pr-2 text-[11px] tabular-nums text-slate-500 dark:text-slate-400">
              {tickText(tick)}
            </span>
          </div>
        ))}
        {children}
      </div>
      {names.map(({ at, text, centered, optional }) => (
        <span
          key={at}
          className={`absolute bottom-0 whitespace-nowrap text-[11px] text-slate-500 dark:text-slate-400 ${centered ? '-translate-x-1/2' : ''} ${
            optional ? 'hidden sm:inline' : ''
          }`}
          style={{ left: `${at * 100}%` }}
        >
          {text}
        </span>
      ))}
    </div>
  )
}

interface PlotLineProps {
  values: number[]
  scale: PlotScale
  color: string
  width?: number | undefined
  dash?: Dash | undefined
}

export function PlotLine({ values, scale, color, width = 2, dash = 'solid' }: PlotLineProps) {
  return (
    <path
      d={linePath(values, scale)}
      fill="none"
      stroke={color}
      strokeWidth={width}
      strokeDasharray={DASHES[dash]}
      strokeLinejoin="round"
      vectorEffect="non-scaling-stroke"
    />
  )
}

interface TimePlotProps {
  label: string
  days: string[]
  ticks: number[]
  tickText: (tick: number) => string
  /** Position in `days` of the one pointed at. */
  pointed: number | null
  onPoint: (at: number | null) => void
  /** Marks on the day pointed at, or on the last one. */
  dots?: { color: string; value: number }[]
  /** The shapes to draw, as SVG. */
  children: (scale: PlotScale) => ReactNode
}

/** A chart over days, each at its place in time. */
export default function TimePlot({ label, days, ticks, tickText, pointed, onPoint, dots = [], children }: TimePlotProps) {
  const places = useMemo(() => dayPlaces(days), [days])
  const names = useMemo(() => timeLabels(days), [days])
  const scale: PlotScale = { x: (at) => places[at]! * PLOT_WIDTH, y: heightOf(ticks) }
  const left = `${places[pointed ?? days.length - 1]! * 100}%`

  const nearest = (at: number) =>
    places.reduce((best, place, i) => (Math.abs(place - at) < Math.abs(places[best]! - at) ? i : best), 0)

  return (
    <PlotFrame
      label={label}
      ticks={ticks}
      tickText={tickText}
      names={names}
      onPoint={(at) => onPoint(at === null ? null : nearest(at))}
    >
      <svg
        viewBox={`0 0 ${PLOT_WIDTH} ${PLOT_HEIGHT}`}
        preserveAspectRatio="none"
        className="absolute inset-0 h-full w-full overflow-visible"
      >
        {children(scale)}
      </svg>
      {pointed !== null && <div className="absolute inset-y-0 border-l border-slate-400" style={{ left }} />}
      {dots.map(({ color, value }) => (
        <span
          key={color}
          className="absolute h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white dark:border-slate-900"
          style={{ left, top: scale.y(value), background: color }}
        />
      ))}
    </PlotFrame>
  )
}
